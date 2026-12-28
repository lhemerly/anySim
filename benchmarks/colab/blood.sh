#!/usr/bin/env bash
# The release executable was built against a newer glibc than Colab's base image.
# Use its original dynamic loader, while resolving the runtime's Vulkan and GPU libraries.
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
base=$(dirname "$dir")
if [[ -f "$base/vulkan.env" ]]; then
    # shellcheck disable=SC1091
    source "$base/vulkan.env"
fi
exec "$base/compat/ld-linux-x86-64.so.2" --library-path "$base/compat${VK_LIBDIR:+:$VK_LIBDIR}:/usr/lib/x86_64-linux-gnu" "$dir/${0##*/}.bin" "$@"
