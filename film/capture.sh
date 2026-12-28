#!/usr/bin/env bash
# Build against the native simulator without changing its pinned workspace.
set -euo pipefail
cd "$(dirname "$0")/.."
make shaders
mkdir -p build/film
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch/film"
cp -r main.blood src package.blood "$scratch/"
cp film/{package,capture}.blood "$scratch/film/"
printf 'Workspace { toolchain: "0.0.25", members: [".", "film"] }\n' > "$scratch/workspace.blood"
(cd "$scratch" && blood build capture.main --release -o recorder)
"$scratch/recorder"
# Identical camera and world for each of the three sensor passes.
make build/anysim
for channel in rgb depth labels; do
    samples=1
    if [[ $channel == rgb ]]; then samples=24; fi
    build/anysim render push --worlds 1 --width 1200 --height 800 --steps 24 \
        --spp "$samples" --channel "$channel" --save "build/film/$channel.png" >/dev/null
done
