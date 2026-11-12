#!/bin/bash
# Native parser/network/cache checks, with optional read-only public API smoke test.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${ONLINE_SKILLS_CHECK_OUT:-$HOME/.cache/r1ai/avp_native/online_skill_check}"
mkdir -p "$OUT"
xcrun -sdk macosx swiftc -O -swift-version 5 -parse-as-library \
  "$HERE/../G1Sim/Core/SkillPlayback.swift" "$HERE/../G1Sim/Core/OnlineSkills.swift" "$HERE/OnlineSkillsCheck.swift" \
  -o "$OUT/online-skills-check"
"$OUT/online-skills-check" "$@"
