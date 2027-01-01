#!/bin/bash
# setup if needed, then train; args go to train.py
[ -x /srv/venv/bin/python ] && /srv/venv/bin/python -c "import brax" 2>/dev/null || bash setup.sh || exit 1
export XLA_PYTHON_CLIENT_MEM_FRACTION=.75
/srv/venv/bin/python -u train.py "$@" 2>&1 | grep -v "load on device"
