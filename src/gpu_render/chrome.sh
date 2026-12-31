#!/bin/bash
# Starts Chrome for a gpu-render job, shut in: a scene's script is whatever a customer wrote.
#
# With bubblewrap (GPU_RENDER_SANDBOX=bwrap) Chrome gets namespaces of its own: no network, no other
# process, no file but the system's libraries, Chrome itself and its empty profile, an empty
# environment, and one graphics card. Everything a page asks for goes through the DevTools pipe
# (fds 3 and 4) to render.mjs, which answers from a fixed list.
# Without it (GPU_RENDER_SANDBOX=user: a container that allows no namespaces) Chrome runs as
# "nobody": it cannot read the worker's memory, environment or files closed to others.
set -eu
profile=""
for arg in "$@"; do
    case "$arg" in --user-data-dir=*) profile=${arg#--user-data-dir=} ;; esac
done
[ -n "$profile" ] || { echo "chrome.sh: no profile directory" >&2; exit 2; }
chrome_dir=$(dirname "$GPU_RENDER_CHROME")

environment=(HOME="$profile" TMPDIR="$profile" PATH=/usr/bin:/bin)
for name in __EGL_VENDOR_LIBRARY_FILENAMES VK_ICD_FILENAMES GALLIUM_DRIVER MESA_D3D12_DEFAULT_ADAPTER_NAME LD_LIBRARY_PATH; do
    if [ -n "${!name:-}" ]; then environment+=("$name=${!name}"); fi
done

if [ "$GPU_RENDER_SANDBOX" = user ]; then
    chown -R nobody "$profile"
    exec setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs --pdeathsig KILL \
        env -i "${environment[@]}" "$GPU_RENDER_CHROME" "$@"
fi

args=(--unshare-all --die-with-parent --new-session --clearenv --proc /proc --dev /dev --tmpfs /dev/shm --tmpfs /tmp)
for pair in "${environment[@]}"; do args+=(--setenv "${pair%%=*}" "${pair#*=}"); done
args+=(--ro-bind /usr /usr --ro-bind /sys /sys)
for dir in /bin /lib /lib64; do
    if [ -L "$dir" ]; then args+=(--symlink "$(readlink "$dir")" "$dir"); else args+=(--ro-bind-try "$dir" "$dir"); fi
done
for file in /etc/fonts /etc/ld.so.cache /etc/glvnd /etc/vulkan /etc/OpenCL; do args+=(--ro-bind-try "$file" "$file"); done
for device in $GPU_RENDER_DEVICES; do args+=(--dev-bind-try "$device" "$device"); done
args+=(--ro-bind "$chrome_dir" "$chrome_dir" --bind "$profile" "$profile" --chdir "$profile")
exec bwrap "${args[@]}" "$GPU_RENDER_CHROME" "$@"
