#!/bin/bash
# Bakes worlds' light, in place, for every app that reads a world package. Moves a generated version 1 visual.g1h aside as visual_raw.g1h, and writes the baked one as visual.g1h: a generator that
# writes visual.g1h again is simply baked again. Worlds that come from company plans stay on this machine (avp/worlds/FORMAT.md).
#   avp/house_app/bake/bake_worlds.sh [world ...]     default: all of ~/.cache/r1ai/avp_worlds
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORLDS="$HOME/.cache/r1ai/avp_worlds"
BAKE="$HOME/.cache/g1house-swiftpm/house-bake"
[ -x "$BAKE" ] || "$HERE/build.sh" >/dev/null
SPP="${BAKE_SPP:-4096}"
LIST=("$@")
if [ ${#LIST[@]} -eq 0 ]; then
  for d in "$WORLDS"/*/; do n="$(basename "$d")"; case "$n" in _*) ;; *) [ -f "$d/visual.g1h" ] && LIST+=("$n");; esac; done
fi
version() { /usr/bin/python3 -c "import struct,sys; print(struct.unpack('<I', open(sys.argv[1],'rb').read(8)[4:8])[0])" "$1"; }
for w in "${LIST[@]}"; do
  dir="$WORLDS/$w"
  if [ "$(version "$dir/visual.g1h")" = "1" ]; then mv "$dir/visual.g1h" "$dir/visual_raw.g1h"; fi
  [ -f "$dir/visual_raw.g1h" ] || { echo "$w: already baked, and no visual_raw.g1h to bake again"; continue; }
  "$BAKE" "$dir/visual_raw.g1h" "$dir/visual.g1h.part" --spp "$SPP" --drop robot,prop | tail -2 | head -1
  mv "$dir/visual.g1h.part" "$dir/visual.g1h"
done
