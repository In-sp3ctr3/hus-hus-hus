#!/usr/bin/env bash
# Downloads the "huss huss huss" clip and cuts it into one file per HUS.
# The audio isn't ours to redistribute, so it's fetched locally instead of
# living in the repo. Needs yt-dlp and ffmpeg.
set -euo pipefail

SOURCE="https://www.youtube.com/watch?v=Bg49BgrMPpc"
# Where each HUS starts in that clip, in seconds.
ONSETS=(0.38 0.61 0.80 1.35 1.58 1.77)
LENGTH=0.22
FADE_FROM=0.17

cd "$(dirname "$0")/.."
mkdir -p sounds
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

yt-dlp --quiet --extract-audio --audio-format wav --output "$work/source.%(ext)s" "$SOURCE"

for i in "${!ONSETS[@]}"; do
    ffmpeg -loglevel error -y -ss "${ONSETS[$i]}" -t "$LENGTH" -i "$work/source.wav" \
        -af "afade=t=out:st=$FADE_FROM:d=0.05" "sounds/hus$((i + 1)).wav"
done

echo "Saved ${#ONSETS[@]} clips to sounds/"
