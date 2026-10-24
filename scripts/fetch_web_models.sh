#!/usr/bin/env bash
# Cache the viewer's object-detection files locally, for events with bad internet.
# The bridge serves them under /vendor/ and the viewer tries those first, then the CDN.
#
#   scripts/fetch_web_models.sh            # into ~/.cache/r1ai/web (or $R1AI_WEB_CACHE)
#
# MediaPipe Tasks Vision and the models are Apache-2.0 (Google). Keep TASKS_VISION in step with
# TASKS_VISION in src/r1ai/bridge/static/vision-overlay.js.
set -euo pipefail

TASKS_VISION=0.10.35
DEST="${R1AI_WEB_CACHE:-$HOME/.cache/r1ai/web}"
NPM="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@$TASKS_VISION"
MODELS="https://storage.googleapis.com/mediapipe-models"

get() {  # url, path under $DEST; skips files that are already there
  local out="$DEST/$2"
  if [[ -s "$out" ]]; then echo "have  $2"; return; fi
  mkdir -p "$(dirname "$out")"
  curl -fsSL --retry 2 -o "$out.part" "$1"
  mv "$out.part" "$out"
  echo "got   $2 ($(du -h "$out" | cut -f1))"
}

get "$NPM/vision_bundle.mjs" "tasks-vision/$TASKS_VISION/vision_bundle.mjs"
# the detector runs in a module worker, which loads the ES-module build of the wasm
get "$NPM/wasm/vision_wasm_module_internal.js" "tasks-vision/$TASKS_VISION/wasm/vision_wasm_module_internal.js"
get "$NPM/wasm/vision_wasm_module_internal.wasm" "tasks-vision/$TASKS_VISION/wasm/vision_wasm_module_internal.wasm"
get "$MODELS/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite" "models/efficientdet_lite2.tflite"
get "$MODELS/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite" "models/efficientdet_lite0.tflite"
get "$MODELS/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite" "models/magic_touch.tflite"
get "$MODELS/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" "models/pose_landmarker_lite.task"
echo "cached in $DEST; the bridge serves it at /vendor/"
