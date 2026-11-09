#!/bin/bash
# The Vision Pro demo in one command. avp/demo.sh = the house, avp/demo.sh <world id> = a world package, avp/demo.sh --no-walk = the house without walking, avp/demo.sh plain = the robot on an empty floor. Steps: avp/DEMO.md.
cd "$(dirname "$0")/.." || exit 1
python=sim/household/.venv/bin/python
[ -x "$python" ] || { echo "No simulator install: scripts/household.sh setup"; exit 1; }
if lsof -nP -iTCP:5450 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Already running (port 5450): stop it with Ctrl-C in its terminal, or just use it."
    exit 1
fi
args=(--house)
[ "$1" = plain ] && args=()
[ "$1" = --no-walk ] && args+=(--no-walk)      # the robot stays at its station when you walk
case "$1" in plain|--no-walk|"") ;; *) args=(--world "$1") ;; esac     # a world package: avp/demo.sh <id>. One from a real plan stays on the local network; see DEMO.md
(sleep 5; open http://localhost:5451/) &       # the operator's view, with the room buttons
exec caffeinate -dims "$python" avp/mac/xr_server.py "${args[@]}"
