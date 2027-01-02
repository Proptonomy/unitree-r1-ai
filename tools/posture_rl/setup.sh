#!/bin/bash
# GPU pod: one venv outside the synced folder
set -e
command -v uv >/dev/null || pip install -q uv
[ -x /srv/venv/bin/python ] || uv venv -q --python 3.12 /srv/venv
uv pip install -q --python /srv/venv/bin/python -r requirements-gpu.txt
/srv/venv/bin/python -c "import jax; print(jax.devices())"
nvidia-smi --query-gpu=name,memory.total --format=csv
