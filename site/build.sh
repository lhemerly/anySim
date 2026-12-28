#!/usr/bin/env bash
# Build a static Pages tree from the two checked-in reports. No simulator runs.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
out="$root/build/pages"
cache="${XDG_CACHE_HOME:-$HOME/.cache}/anysim"
src="${BLOOD_SOURCE:-$cache/blood-0.0.25}"
rev=427981f4d5a53da52eaa1f70b75170bd23c2de46
if [[ ! -d "$src" ]]; then
    mkdir -p "$(dirname "$src")"
    git clone --filter=blob:none --depth=1 --branch v0.0.25 https://github.com/anomalyco/blood.git "$src"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo 'Expected Blood v0.0.25 source' >&2; exit 1; }
"${BLOOD:-blood}" --version | grep -q 'blood 0\.0\.25 ' || { echo 'Install Blood 0.0.25' >&2; exit 1; }
[[ ! -L "$out" ]] || exit 1
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
bash "$src/tools/ui-preview/build.sh" "$root/site/bench.blood" "$stage/host"
mkdir -p "$out"/{host,data,fonts,media}
cp "$stage/host/"{abi.js,window.js,trap.js,render.js,surface.wasm} "$out/host/"
cp "$src/"{LICENSE,THIRD-PARTY-NOTICES.md,UNICODE-LICENSE.txt} "$out/host/"
cp site/fonts/* "$out/fonts/"
cp site/media/{anysim.mp4,anysim.en.vtt,poster.jpg} "$out/media/"
cp site/{index.html,style.css,logo.svg,app.mjs,player.mjs,controls.mjs,film.mjs} "$out/"
touch "$out/.nojekyll"
node site/pack.mjs
node site/test.mjs
printf 'Ready at %s\n' "$out"
