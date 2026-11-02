#!/usr/bin/env bash
# The household simulation (sim/household, docs/household-sim.md) in one command.
#
#   scripts/household.sh setup              download the robot models and Unitree's policies, make the venv (once)
#   scripts/household.sh drive              drive the G1 around the apartment yourself (arrow keys) in a 3D window
#   scripts/household.sh watch strip_bed    watch a task live in a 3D window (as fast as the Mac can; add --realtime)
#   scripts/household.sh run strip_bed      run a task without a window, record out/strip_bed.mp4
#   scripts/household.sh all                run every task at once (one per core), then open the gallery
#   scripts/household.sh show               open the gallery of recorded runs (videos + measured outcomes)
#
# Tasks: strip_bed, wipe_counter. Videos play 2x faster than real time (--speed N changes it).
set -euo pipefail
cd "$(dirname "$0")/../sim/household"
PY=.venv/bin/python
# mjpython (MuJoCo's macOS window runner) needs libpython next to it; uv's Python keeps it in its own lib folder
LIBPY="$(dirname "$(dirname "$(readlink -f "$PY" 2>/dev/null || echo "$PY")")")/lib"
MJPY() { DYLD_FALLBACK_LIBRARY_PATH="$LIBPY" .venv/bin/mjpython "$@"; }
TASKS=(strip_bed wipe_counter)

need_setup() { [ -x "$PY" ] || { echo "first: scripts/household.sh setup"; exit 1; }; }

case "${1:-help}" in
  setup) ./fetch.sh ;;
  drive) need_setup; MJPY drive.py ;;
  watch) need_setup; t="${2:?task name: ${TASKS[*]}}"; shift 2; MJPY "$t.py" --live "$@" ;;
  run)   need_setup; t="${2:?task name: ${TASKS[*]}}"; shift 2; "$PY" "$t.py" "$@" ;;
  all)
    need_setup
    mkdir -p out
    for t in "${TASKS[@]}"; do
      ("$PY" "$t.py" "${@:2}" > "out/$t.log" 2>&1; echo "$t: exit $?") &
    done
    wait
    "$PY" gallery.py --open ;;
  show) need_setup; "$PY" gallery.py --open ;;
  *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
