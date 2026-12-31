#!/bin/bash
# 800 made-up stop-and-go trips in a few seconds: ./sims.sh [../way.mjs]   (normal errors twice, about double errors twice). ../goto.mjs is the first version, without a map
cd "$(dirname "$0")"; W=${1:-../way.mjs}
for a in "0 7" "0 8" "1 9" "1 10"; do set -- $a; echo "errors x$(($1 + 1)), seed $2: $(WORSE=${1#0} node goto.sim.mjs "$2" "$W" 200 2>&1 | tr '\n' ' ' | cut -c1-"${WIDE:-230}")"; done
