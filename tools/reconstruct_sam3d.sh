#!/bin/sh
# Run from any directory with the mlx-spatial-sam3d CLI on PATH.
set -eu
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 tray|slab WEIGHTS_DIR OUTPUT_DIR" >&2
    exit 2
fi
object=$1
weights=$(CDPATH= cd -- "$2" && pwd)
output=$3
case "$object" in
    tray) frame=027 ;;
    slab) frame=000 ;;
    *) echo "Expected tray or slab" >&2; exit 2 ;;
esac
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "$output/outputs"
cd -- "$output"
exec mlx-spatial-sam3d reconstruct "$weights" \
    "$repo/assets/captures/frames/open/21.31.07-$frame.jpg" \
    --mask "$repo/assets/sam3d/masks/$object.png" \
    --moge-root "$weights/moge" --memory-profile large --seed 42 \
    --glb-target-faces 20000 --glb-texel-chunk-size 16384 \
    --output "outputs/$object.ply" --glb-output "outputs/$object.glb" \
    --trace-output "outputs/$object.json"
