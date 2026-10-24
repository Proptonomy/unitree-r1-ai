#!/usr/bin/env bash
# Run this ON THE ROBOT'S JETSON (ssh unitree@192.168.123.164) before the first real test.
# Read-only: it only prints what is there. Paste the output back to whoever is setting this up.
set -u

section() { printf '\n== %s ==\n' "$1"; }

section "OS / Python"
cat /etc/os-release 2>/dev/null | grep -E '^(NAME|VERSION)=' || true
cat /etc/nv_tegra_release 2>/dev/null | head -1 || true
python3 --version
python3 -c 'import unitree_sdk2py, os; print("unitree_sdk2py at", os.path.dirname(unitree_sdk2py.__file__))' 2>/dev/null \
  || echo "unitree_sdk2py: NOT installed"
python3 -c 'import unitree_sdk2py.r1.loco.r1_loco_client; print("R1 loco client: OK")' 2>/dev/null \
  || echo "R1 loco client: missing (install unitree_sdk2_python from git master)"
python3 -c 'import cyclonedds; print("cyclonedds", cyclonedds.__version__)' 2>/dev/null || echo "cyclonedds python: NOT installed"

section "Network interfaces (the one on 192.168.123.x goes to --iface)"
ip -br addr 2>/dev/null || ifconfig

section "Cameras"
ls -l /dev/video* 2>/dev/null || echo "no /dev/video* devices"
command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices 2>/dev/null || echo "(install v4l-utils for v4l2-ctl)"
for d in /dev/video*; do
  [ -e "$d" ] || continue
  command -v v4l2-ctl >/dev/null && { echo "-- $d"; v4l2-ctl -d "$d" --list-formats-ext 2>/dev/null | grep -E 'Pixel Format|Size' | head -8; }
done

section "Robot DDS traffic (needs unitree_sdk2py)"
IFACE=$(ip -br addr 2>/dev/null | awk '/192\.168\.123\./{print $1; exit}')
if [ -n "${IFACE:-}" ]; then
  echo "interface on robot network: $IFACE"
  timeout 5 python3 - "$IFACE" <<'EOF' || echo "could not read rt/lowstate"
import sys, time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
ChannelFactoryInitialize(0, sys.argv[1])
got = []
sub = ChannelSubscriber("rt/lowstate", LowState_)
sub.Init(lambda m: got.append(m), 10)
time.sleep(2)
if got:
    m = got[-1]
    print("rt/lowstate OK: %d msgs in 2 s, imu rpy=%s" % (len(got), [round(v, 3) for v in m.imu_state.rpy]))
else:
    print("no rt/lowstate messages on", sys.argv[1])
EOF
else
  echo "no interface on 192.168.123.x found"
fi
