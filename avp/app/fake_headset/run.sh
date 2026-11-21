#!/bin/bash
# Compile the app's network code for the Mac and run it against avp/mac/receiver.py. No headset, no simulator.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${TMPDIR:-/tmp}/avp-fake-headset"
A="$HERE/../AVPCapture"
swiftc -swift-version 5 -o "$OUT" "$HERE/main.swift" "$A/Wire.swift" "$A/MacLink.swift" "$A/TakeRecorder.swift" "$A/Stats.swift" "$A/SceneRecorder.swift"
exec "$OUT" "$@"
