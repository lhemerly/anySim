#!/usr/bin/env bash
# Create a private transfer to an ephemeral x86-64 runtime, never the release archive.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/compat" build/comparison
for name in ld-linux-x86-64.so.2 libc.so.6 libm.so.6; do
    library=$(ldconfig -p | awk -v name="$name" '$1==name && /x86-64/ && !lib {lib=$NF} END {print lib}')
    cp -L "${library:-/usr/lib/$name}" "$stage/compat/$name"
done
files=(build/{matchbench,anysim,*.spv} benchmarks/adapters/*.{c,py} benchmarks/fixtures/*.{xml,json} benchmarks/colab/*.{py,sh})
sha256sum "${files[@]}" > "$stage/PAYLOAD"
(cd "$stage" && sha256sum compat/* >> PAYLOAD)
tar -czf build/comparison/payload.tar.gz "${files[@]}" -C "$stage" compat PAYLOAD
sha256sum build/comparison/payload.tar.gz
