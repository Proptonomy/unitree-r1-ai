#!/bin/bash
# The app's depth code (R1Depth/DepthCore.swift) on the Mac against Python's (prepare.py's check/ reference): same frame,
# same Core ML model, so any difference is the Swift port (rectification, padding, metres, floor scaling).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/.build"
swiftc -O -o "$HERE/.build/r1depth-check" "$HERE/R1Depth/DepthCore.swift" "$HERE/mac_check/main.swift" 2>&1 | grep -v "^$" || true
"$HERE/.build/r1depth-check" "$HERE"
cd "$HERE/.." && .venv/bin/python avp_depth/mac_check/compare.py
