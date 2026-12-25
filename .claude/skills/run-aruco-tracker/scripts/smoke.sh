#!/usr/bin/env bash
# Drive the built apps end to end without a camera: print a marker, track it from an image
# folder, check the pose row, and save an annotated frame to look at; then the same for a grid
# of markers tracked as one body.
#   bash smoke.sh [build-dir] [out-dir]   defaults: <repo>/build, <build-dir>/smoke
set -euo pipefail

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
build=${1:-$repo/build}
out=${2:-$build/smoke}

bin=$build/apps/Release           # Visual Studio (multi-config) build
[ -d "$bin" ] || bin=$build/apps  # Ninja build
if [ ! -e "$bin/track_demo" ] && [ ! -e "$bin/track_demo.exe" ]; then
  echo "error: no track_demo in $bin; run build.sh first" >&2
  exit 1
fi

rm -rf "$out"
mkdir -p "$out/frames" "$out/annotated"

"$bin/make_target" --id=7 --size-mm=50 --out="$out/frames/marker.png"
"$bin/calibrate" --help > /dev/null
# No --calib: track_demo warns on stderr and guesses a 60 degree field of view.
"$bin/track_demo" --images="$out/frames" --size-mm=50 --headless --save="$out/annotated" \
  | tr -d '\r' | tee "$out/poses.csv"

if ! grep -q '^0,0.0000,7,' "$out/poses.csv"; then
  echo "FAIL: marker 7 was not found in frame 0" >&2
  exit 1
fi
echo "PASS: marker 7 tracked"
echo "annotated frame: $out/annotated/frame_000000.png"

# A 3x2 grid of markers 10 to 15 and its body file, tracked as body 4.
mkdir -p "$out/grid" "$out/grid-annotated"
"$bin/make_target" --grid=3x2 --id=10 --body-id=4 --size-mm=40 --out="$out/grid/grid.png" \
  --body="$out/grid.yml"
"$bin/track_demo" --images="$out/grid" --bodies="$out/grid.yml" --size-mm=40 --headless \
  --save="$out/grid-annotated" 2> /dev/null | tr -d '\r' | tee "$out/grid.csv"
if ! grep -q '^0,0.0000,4,.*,body$' "$out/grid.csv" || [ "$(grep -c ',marker$' "$out/grid.csv")" != 6 ]; then
  echo "FAIL: the grid was not tracked as body 4 with 6 markers" >&2
  exit 1
fi
echo "PASS: grid tracked as body 4"
echo "annotated grid: $out/grid-annotated/frame_000000.png"
