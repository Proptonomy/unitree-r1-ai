#!/bin/bash
# MapAnything on a fresh RunPod pod (image runpod/pytorch:1.1.0-cu1281-torch291-ubuntu2404).
# From the team's setup_geo.sh: install map-anything without letting pip move torch/numpy, then pin them back.
set -uo pipefail
export HF_HOME=/workspace/hf DEBIAN_FRONTEND=noninteractive
mkdir -p /workspace/hf
P="pip install -q --break-system-packages --root-user-action=ignore"
command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git >/dev/null 2>&1; }
cd /workspace && { [ -d map-anything ] || git clone -q --depth 1 https://github.com/facebookresearch/map-anything.git; }
cd /workspace/map-anything && git log -1 --format="map-anything %h %cs"
$P torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128 2>&1 | grep -v WARNING | tail -1
$P -e . 2>&1 | grep -v WARNING | tail -1
$P torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128 2>&1 | grep -v WARNING | tail -1
$P "numpy>=1.26,<2" pillow 2>&1 | grep -v WARNING | tail -1
python - <<'PY' 2>&1 | grep -v Warning | tail -2
import torch, numpy
from mapanything.models import MapAnything
MapAnything.from_pretrained("facebook/map-anything-apache")
print("torch", torch.__version__, "numpy", numpy.__version__, torch.cuda.get_device_name(0), "SETUP_OK")
PY
echo "SETUP_DONE"
