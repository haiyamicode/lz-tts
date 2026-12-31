#!/bin/bash
# Starts Chrome for a gpu-render job, shut in: a scene's script is whatever a customer wrote.
#
# In bubblewrap Chrome gets namespaces of its own: no network, no other
# process, no file but the system's libraries, Chrome itself and its empty profile, an empty
# environment, and one graphics card. Everything a page asks for goes through the DevTools pipe
# (fds 3 and 4) to render.mjs, which answers from a fixed list.
set -eu
profile=""
for arg in "$@"; do
    case "$arg" in --user-data-dir=*) profile=${arg#--user-data-dir=} ;; esac
done
[ -n "$profile" ] || { echo "chrome.sh: no profile directory" >&2; exit 2; }
chrome_dir=$(dirname "$GPU_RENDER_CHROME")

environment=(HOME="$profile" TMPDIR="$profile" PATH=/usr/bin:/bin)
for name in __EGL_VENDOR_LIBRARY_FILENAMES VK_ICD_FILENAMES; do
    if [ -n "${!name:-}" ]; then environment+=("$name=${!name}"); fi
done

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
