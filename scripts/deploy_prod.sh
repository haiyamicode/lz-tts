#!/usr/bin/env bash
# Deploy lz-tts main to every prod worker, from any machine, and check that each one took it.
#
#   scripts/deploy_prod.sh [--skip-data] [--restart]      (arguments go to deploy_home.sh)
#
# 1. On PROD_HOME (default `home`: xubuntupc, pm2 lzai-gpu0 and lzai-gpu1) runs origin/main's
#    scripts/deploy_home.sh in PROD_HOME_DIR: each worker restarted only once it holds no lease, rolling restart, the image build and push, and the re-pin of every rented
#    manifest (lzai-priority, lzai-flex, lzai-tts-backup). super is a dev box and is never deployed here.
# 2. Reads every prod worker back from the API (pipeline-stats on API_HOST; the admin key is read
#    there and never printed). Each lz-tts worker reports the commit it runs on its heartbeat. Waits
#    up to VERIFY_TIMEOUT (1800 s) for rented rollouts until every online or draining worker that can
#    take lipsync reports the deployed commit.
# 3. Prints every prod worker's commit. Fails if a lipsync-capable worker is not on the deployed sha,
#    or if none is online. (T-154: a deploy reached the dev box and missed the rented worker, so a
#    customer's avatar job ran the old code.)
set -euo pipefail

cd "$(dirname "$0")/.."
PROD_HOME=${PROD_HOME:-home}
PROD_HOME_DIR=${PROD_HOME_DIR:-Projects/lz-tts}
API_HOST=${API_HOST:-ubuntu@api.lazybird.app}
API_ENV=${API_ENV:-deploy/lzb/lazybird/shared/cli.env}
# The key that reaches API_HOST from here: lent to PROD_HOME for the deploy through a throwaway
# agent (deploy_home.sh reads leases and re-pins over ssh to API_HOST, which home has no key for).
DEPLOY_SSH_KEY=${DEPLOY_SSH_KEY:-$HOME/.ssh/id_rsa}
VERIFY_TIMEOUT=${VERIFY_TIMEOUT:-1800}
VERIFY_INTERVAL=${VERIFY_INTERVAL:-30}
for tool in ssh ssh-agent ssh-add python3; do
    command -v "$tool" >/dev/null || { echo "deploy: $tool not on PATH" >&2; exit 1; }
done
step() { echo; echo "== $*"; }
fail() { echo "deploy: FAILED: $*" >&2; exit 1; }
# Each argument shell-quoted for the remote command line; nothing at all for no arguments
# (printf '%q' with none prints '', which deploy_home.sh would take as an argument).
quote() { [ $# = 0 ] || printf '%q ' "$@"; }

step "deploy on $PROD_HOME ($PROD_HOME_DIR)"
[ -f "$DEPLOY_SSH_KEY" ] || fail "no $DEPLOY_SSH_KEY (DEPLOY_SSH_KEY: the key that reaches $API_HOST)"
eval "$(ssh-agent -s)" >/dev/null
trap 'ssh-agent -k >/dev/null 2>&1 || true' EXIT
ssh-add -q "$DEPLOY_SSH_KEY" </dev/null || fail "could not add $DEPLOY_SSH_KEY to the deploy's agent"
ssh -A -o BatchMode=yes "$PROD_HOME" "ssh -o BatchMode=yes $API_HOST true" \
    || fail "$PROD_HOME cannot reach $API_HOST with the forwarded key"
# The deploy_home.sh origin/main has, not the checkout's older copy: the commit being deployed
# decides how it is deployed (idle waits, guards).
ssh -A -o BatchMode=yes "$PROD_HOME" "set -e; cd \$HOME/$PROD_HOME_DIR; git fetch -q origin main; \
    tmp=\$(mktemp); trap 'rm -f \$tmp' EXIT; git show origin/main:scripts/deploy_home.sh > \$tmp; \
    DEPLOY_DIR=\$PWD REPIN_HOST=$API_HOST API_ENV=$API_ENV IDLE_TIMEOUT=${IDLE_TIMEOUT:-1800} bash \$tmp $(quote "$@")" \
    || fail "deploy_home.sh on $PROD_HOME failed (its output above says which step and how to resume)"
NEW=$(ssh -o BatchMode=yes "$PROD_HOME" "git -C \$HOME/$PROD_HOME_DIR rev-parse HEAD")
MAIN=$(ssh -o BatchMode=yes "$PROD_HOME" "git -C \$HOME/$PROD_HOME_DIR rev-parse origin/main")
[ "$NEW" = "$MAIN" ] || fail "$PROD_HOME is on ${NEW:0:7}, not origin/main ${MAIN:0:7}"

step "prod workers on ${NEW:0:7}?"
stats() {
    ssh -o BatchMode=yes "$API_HOST" \
        "set -a; . \$HOME/$API_ENV; set +a; curl -sf -m 30 -H \"x-admin-key: \$ADMIN_KEY\" https://api.lazybird.app/admin/pipeline-stats"
}
# The check, on pipeline-stats JSON on stdin: 0 when every lipsync-capable worker is on the commit,
# 1 to keep waiting, 2 when the time is up and one is not (or none is online).
CHECK=$(cat <<'PY'
import json, sys

new, final = sys.argv[1], sys.argv[2] == "1"
workers = [w for w in json.load(sys.stdin)["workers"]["list"] if w["status"] in ("online", "draining")]
lazy = [w for w in workers if w["id"].startswith("lzai-")]
lipsync = [w for w in lazy if "lipsync" in w.get("taskTypes", [])]
commit = lambda w: ((w.get("reportedState") or {}).get("state") or {}).get("commit")
stale = [w for w in lipsync if commit(w) != new]
done = bool(lipsync) and not stale
if done or final:
    for w in sorted(workers, key=lambda w: w["id"]):
        c = commit(w)
        mark = "(not lz-tts)" if not w["id"].startswith("lzai-") else ("ok" if c == new else "STALE")
        print(f"  {w['id']:<48} {w['status']:<9} {w.get('pool') or '-':<6} "
              f"{'lipsync' if w in lipsync else '-':<8} {c[:7] if c else ('-' if mark.startswith('(') else 'unknown'):<8} {mark}")
    other = [w["id"] for w in lazy if w not in lipsync and commit(w) != new]
    if other:
        print(f"  warning: lz-tts workers without lipsync not on {new[:7]}: {', '.join(other)}")
else:
    print(f"  waiting: {len(lipsync)} lipsync workers, not yet on {new[:7]}: "
          + ", ".join(f"{w['id']} ({(commit(w) or 'unknown')[:7]})" for w in stale or lipsync))
if done:
    sys.exit(0)
if final:
    print("  no lipsync-capable worker is online" if not lipsync else
          f"  lipsync-capable workers not on {new[:7]}: {', '.join(w['id'] for w in stale)}")
    sys.exit(2)
sys.exit(1)
PY
)
started=$(date +%s)
while :; do
    json=$(stats) || fail "could not read pipeline-stats from $API_HOST"
    final=0
    [ $(( $(date +%s) - started )) -ge "$VERIFY_TIMEOUT" ] && final=1
    rc=0
    python3 -c "$CHECK" "$NEW" "$final" <<<"$json" || rc=$?
    [ "$rc" = 0 ] && break
    [ "$rc" = 1 ] || fail "not every lipsync-capable prod worker runs ${NEW:0:7} after ${VERIFY_TIMEOUT}s"
    sleep "$VERIFY_INTERVAL"
done
echo "every lipsync-capable prod worker runs ${NEW:0:7}"
