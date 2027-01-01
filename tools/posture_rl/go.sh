#!/bin/bash
# setup if needed, then train; args go to train.py. A machine whose card does not work, or that is too slow to set up, is given back at once.
[ -x /srv/venv/bin/python ] && /srv/venv/bin/python -c "import brax" 2>/dev/null || timeout 480 bash setup.sh || { echo "BAD MACHINE: setup failed or took over 8 minutes"; exit 7; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=.75
timeout 120 /srv/venv/bin/python -c "import jax; assert jax.devices()[0].platform == 'gpu'; print('card works')" || { echo "BAD MACHINE: the card does not work"; exit 7; }
/srv/venv/bin/python -u train.py "$@" 2>&1 | grep -v "load on device"
