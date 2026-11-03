#!/usr/bin/env bash
# Run a gpu_cloth script on the GPU PC (ssh gpu4070) from the Mac: copies sim/household's Python files (gpu_cloth/ and
# the scene modules next to it) and any exported models, runs it in C:\r1ai\gpucloth\.venv-mjw, prints its output.
#
#   sim/household/gpu_cloth/run_pc.sh --setup                                   # (re)create the venv, apply the patch
#   sim/household/gpu_cloth/run_pc.sh [--cap 400] [--model out/gpu/pillow_on] batch_bench.py --worlds 1024 ...
#
# --model STEM uploads STEM.mjb/.npz/.json (skipped when the PC already has the same file: MD5) to C:\r1ai\gpucloth\models;
# scripts take it as models/<name>. --cap sets MJW_FLEX_CAP (default 50 = stock MuJoCo Warp).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HH="$(dirname "$HERE")"
PC=${R1AI_GPU_HOST:-gpu4070}
ROOT='C:/r1ai/gpucloth'
CAP=50; SETUP=0; MODELS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup) SETUP=1; shift ;;
    --cap) CAP="$2"; shift 2 ;;
    --model) MODELS+=("$2"); shift 2 ;;
    *) break ;;
  esac
done
ssh "$PC" "New-Item -ItemType Directory -Force $ROOT/run/gpu_cloth, $ROOT/models | Out-Null" >/dev/null
timeout 300 scp -q "$HERE"/*.py "$HERE"/*.ps1 "$PC:$ROOT/run/gpu_cloth/"
timeout 300 scp -q "$HH"/bags.py "$HH"/linen.py "$HH"/gpu_bench.py "$PC:$ROOT/run/"
for stem in ${MODELS[@]+"${MODELS[@]}"}; do
  for ext in mjb npz json; do
    f="$stem.$ext"; [[ -f "$f" ]] || continue
    remote=$(ssh "$PC" "if (Test-Path $ROOT/models/$(basename "$f")) { (Get-FileHash -Algorithm MD5 $ROOT/models/$(basename "$f")).Hash } else { 0 }" | tr -d '\r' | tr 'A-F' 'a-f')
    [[ "$remote" == "$(md5 -q "$f" 2>/dev/null || md5sum "$f" | cut -d' ' -f1)" ]] || timeout 900 scp -q "$f" "$PC:$ROOT/models/"
  done
done
if [[ $SETUP == 1 ]]; then
  exec ssh "$PC" "powershell -NoProfile -ExecutionPolicy Bypass -File $ROOT/run/gpu_cloth/setup_pc.ps1"
fi
[[ $# -ge 1 ]] || { echo "usage: run_pc.sh [--cap N] [--model STEM] script.py [args]" >&2; exit 2; }
SCRIPT="$1"; shift
PS=$(mktemp -t run_pc).ps1
{
  echo "\$env:MJW_FLEX_CAP = '$CAP'"
  echo "\$env:PYTHONUNBUFFERED = '1'"
  echo "Set-Location $ROOT"
  printf '& %s/.venv-mjw/Scripts/python.exe %s/run/gpu_cloth/%s' "$ROOT" "$ROOT" "$SCRIPT"
  for a in "$@"; do printf " '%s'" "$a"; done
  echo " 2>&1 | ForEach-Object { \"\$_\" }"
} > "$PS"
timeout 60 scp -q "$PS" "$PC:$ROOT/run/last_run.ps1"
rm -f "$PS"
ssh "$PC" "powershell -NoProfile -ExecutionPolicy Bypass -File $ROOT/run/last_run.ps1"
