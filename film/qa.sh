#!/usr/bin/env bash
# Check the actual delivery, including decoded AAC. The scanner streams every frame.
set -euo pipefail
cd "$(dirname "$0")/.."
bs=${BLOODSHOT_ROOT:?Set BLOODSHOT_ROOT to your Bloodshot checkout}
movie="$PWD/site/media/anysim.mp4"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p build/film
out="$PWD/build/film/delivery.json"
ffmpeg -nostdin -loglevel error -xerror -i "$movie" -map 0:a:0 -c:a pcm_s16le "$work/decoded.wav"
(
    cd "$bs"
    ./scripts/bloodshot qa --video "$movie" --audio "$work/decoded.wav" --strict-small-patch --json
) >"$out"
jq -e '
    .passed and .audio.passed and .picture.passed and
    .picture.frames == 6120 and .picture.fps == 60 and
    .picture.width == 1920 and .picture.height == 1080 and
    .picture.flash_violations == 0 and .audio.clipped_samples == 0 and
    ((.audio.duration_ms - 102000) | fabs) <= 22
' "$out"
jq '{frames:.picture.frames, fps:.picture.fps, flash_violations:.picture.flash_violations,
     duration_ms:.audio.duration_ms, lufs:.audio.integrated_lufs,
     true_peak_db:.audio.true_peak_dbtp, clipped_samples:.audio.clipped_samples}' "$out"
