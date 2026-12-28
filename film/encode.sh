#!/usr/bin/env bash
# Keep Bloodshot's original H.264 and AAC streams. Add captions and chapter markers.
set -euo pipefail
cd "$(dirname "$0")/.."
bash film/evidence.sh
media="${BLOODSHOT_ROOT:?Set BLOODSHOT_ROOT to the dedicated Bloodshot checkout}/target/anysim"
picture="${1:-$media/master.mp4}"
out="${2:-site/media}"
mkdir -p "$out"
tmp=$(mktemp -d "$out/.encode.XXXXXXXX")
trap 'if [[ $? == 0 ]]; then rmdir "$tmp"; else echo "Inspect staged export in $tmp" >&2; fi' EXIT
ffmpeg -nostdin -hide_banner -loglevel error -i "$picture" \
    -i site/media/anysim.en.vtt -i film/chapters.ffmeta \
    -map 0:v:0 -map 0:a:0 -map 1:s:0 -map_metadata 2 -map_chapters 2 \
    -c:v copy -c:a copy -metadata:s:a:0 language=eng \
    -c:s mov_text -disposition:s:0 0 -metadata:s:s:0 language=eng \
    -movflags +faststart "$tmp/anysim.mp4"
ffmpeg -nostdin -loglevel error -i "$media/poster.png" -q:v 2 -pix_fmt yuvj444p "$tmp/poster.jpg"
ffprobe -loglevel error -show_streams -show_chapters -of json "$tmp/anysim.mp4" | jq -e '
    (.streams[0] | .codec_name == "h264" and .width == 1920 and .height == 1080
        and .avg_frame_rate == "60/1" and .nb_frames == "6120") and
    (.streams[1] | .codec_name == "aac" and .sample_rate == "48000"
        and (.duration | tonumber) == 102) and
    .streams[2].codec_name == "mov_text" and (.chapters | length) == 9'
ffmpeg -xerror -nostdin -loglevel error -threads 4 -i "$tmp/anysim.mp4" -map 0:v:0 -map 0:a:0 -f null -
mv "$tmp/anysim.mp4" "$tmp/poster.jpg" "$out/"
