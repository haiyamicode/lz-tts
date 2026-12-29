#!/usr/bin/env bash
# Build the worker image from one commit and push it as docker.lazybird.app/lzai:<short sha> and :latest.
#
#   scripts/build_image.sh [commit]      (default HEAD; deploy_home.sh runs it with the commit it deployed)
#
# :latest is always the commit the home workers run: rented workers (maydeploy) pull it. The build
# context is a clean `git archive` of the commit, never the working tree, so uncommitted edits and
# untracked files never ship. The image's default config (local/server.yml) is the tracked base alone:
# a rented worker sets LZAI_SERVER_CONFIG / LZAI_SERVER_CONFIG_YAML in its manifest, and a machine's own
# local/server.yml (GPU pins) must never be baked in.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO=${LZAI_IMAGE_REPO:-docker.lazybird.app/lzai}
COMMIT=$(git rev-parse --verify "${1:-HEAD}^{commit}")
TAG=$(git rev-parse --short=7 "$COMMIT")

CONTEXT=$(mktemp -d)
trap 'rm -rf "$CONTEXT"' EXIT
git archive "$COMMIT" | tar -x -C "$CONTEXT"
mkdir -p "$CONTEXT/local"
cat > "$CONTEXT/local/server.yml" <<'EOF'
# Image default: the tracked base only. Deployments add their settings via LZAI_SERVER_CONFIG(_YAML).
extends: ../configs/server/base.yml
EOF

echo "== build $REPO:$TAG ($COMMIT)"
docker build -q --build-arg "LZAI_COMMIT=$COMMIT" -t "$REPO:$TAG" -t "$REPO:latest" "$CONTEXT"
docker push -q "$REPO:$TAG"
docker push -q "$REPO:latest"
echo "pushed $REPO:$TAG and $REPO:latest"
