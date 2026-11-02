#!/usr/bin/env bash
# The household simulation (sim/household, docs/household-sim.md) in one command.
#
#   scripts/household.sh setup     once: download the robot models and Unitree's policies, make the venv
#   scripts/household.sh           start the web app and open it: pick task, robot and settings, press Run, watch the
#                                  robots in 3D in the browser, replay any earlier run (http://127.0.0.1:8790)
#   scripts/household.sh drive     drive the G1 yourself in a MuJoCo window (arrow keys)
#
# Runs are worker processes started by the web app's backend (server.py); each is recorded as movements in
# sim/household/out/runs/ and replayed in the browser, no video needed.
set -euo pipefail
cd "$(dirname "$0")/../sim/household"
PY=.venv/bin/python
PORT="${R1AI_HOUSEHOLD_PORT:-8790}"
# mjpython (MuJoCo's macOS window runner) needs libpython next to it; uv's Python keeps it in its own lib folder
LIBPY="$(dirname "$(dirname "$(readlink -f "$PY" 2>/dev/null || echo "$PY")")")/lib"
MJPY() { DYLD_FALLBACK_LIBRARY_PATH="$LIBPY" .venv/bin/mjpython "$@"; }
need_setup() { [ -x "$PY" ] || { echo "first: scripts/household.sh setup"; exit 1; }; }

case "${1:-web}" in
  setup) ./fetch.sh ;;
  web)
    need_setup
    if curl -s -o /dev/null "http://127.0.0.1:$PORT/api/config"; then
      echo "already running: http://127.0.0.1:$PORT/"; open "http://127.0.0.1:$PORT/" 2>/dev/null || true
    else
      "$PY" server.py --port "$PORT" --open
    fi ;;
  drive) need_setup; MJPY drive.py ;;
  *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
