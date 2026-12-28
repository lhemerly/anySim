#!/usr/bin/env bash
# Stage the film in a dedicated Bloodshot checkout. This is separate from anySim's workspace.
set -euo pipefail
cd "$(dirname "$0")/.."
bash film/evidence.sh
bs=${BLOODSHOT_ROOT:?Set BLOODSHOT_ROOT to your Bloodshot checkout}
[[ "$(git -C "$bs" rev-parse HEAD)" == db07b3c6c721644742b607ff9e438999d1574cc8 ]] || {
    echo 'Use the Bloodshot revision in film/README.md' >&2; exit 1
}
media="$bs/target/anysim"
dst="$bs/src/examples/flagship/anysim_intro"
mkdir -p "$media" "$dst"
if [[ -e "$dst/main.blood" && ! -e "$media/.owned" ]]; then
    echo 'Use a separate checkout with no existing anysim_intro film.' >&2; exit 1
fi
touch "$media/.owned"
cp film/shot/*.blood "$dst/"
if [[ ${1:-} == --source-only ]]; then exit 0; fi
cp build/film/{rack,walker,pole,push}.f32 "$media/"
cp build/film/{rgb,labels,depth}.png "$media/"
for task in gait stabilize; do
    jq -er ".runs.anysim" "build/pages/data/t4-$task.json" | base64 -d > "$media/$task.f32"
done
for n in {1..13}; do
    ffmpeg -y -v error -i "film/voice/$n.flac" -ac 2 -ar 48000 -c:a pcm_s16le "$media/$n.wav"
done
rm -f -- "$media/voiceover.wav"
