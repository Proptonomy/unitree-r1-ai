#!/usr/bin/env bash
# Install Unitree's Python SDK (and the CycloneDDS it needs) into this project's .venv,
# so the bridge can run on the laptop and talk to the robot over the Ethernet cable.
# Works on macOS and Linux. Builds into .deps/ inside the repo; delete that folder to undo.
#
#   bash scripts/setup_sdk_laptop.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEPS="$ROOT/.deps"
PY="$ROOT/.venv/bin/python"
mkdir -p "$DEPS"

[ -x "$PY" ] || { echo "No .venv yet: run 'uv sync --all-extras' in $ROOT first"; exit 1; }
command -v cmake >/dev/null || { echo "cmake is missing (macOS: brew install cmake)"; exit 1; }

# 1. CycloneDDS C library, 0.10.x (the version unitree_sdk2_python pins)
if [ ! -f "$DEPS/cyclonedds/install/lib/cmake/CycloneDDS/CycloneDDSConfig.cmake" ]; then
  [ -d "$DEPS/cyclonedds" ] || git clone --depth 1 -b releases/0.10.x https://github.com/eclipse-cyclonedds/cyclonedds "$DEPS/cyclonedds"
  mkdir -p "$DEPS/cyclonedds/build"
  (cd "$DEPS/cyclonedds/build" &&
    cmake .. -DCMAKE_INSTALL_PREFIX="$DEPS/cyclonedds/install" -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
      -DENABLE_SSL=OFF -DENABLE_SECURITY=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5 >/dev/null &&
    cmake --build . --target install -j 8 >/dev/null)
fi
export CYCLONEDDS_HOME="$DEPS/cyclonedds/install"

# 2. Unitree's Python SDK (from master: R1 support is recent), with the CycloneDDS Python binding
[ -d "$DEPS/unitree_sdk2_python" ] || git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python "$DEPS/unitree_sdk2_python"
CMAKE_POLICY_VERSION_MINIMUM=3.5 uv pip install --python "$PY" -e "$DEPS/unitree_sdk2_python"

# 3. smoke test: import the R1 client and open a DDS participant on the loopback interface
LO=lo0; [ "$(uname)" = "Linux" ] && LO=lo
"$PY" - "$LO" <<'EOF'
import sys
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.r1.loco.r1_loco_client import LocoClient  # noqa: F401
ChannelFactoryInitialize(0, sys.argv[1])
print("unitree_sdk2py with R1 support: OK (DDS on %s)" % sys.argv[1])
EOF

cat <<EOF

Done. Plug in the robot's Ethernet cable, give that port 192.168.123.222/24, then:
  .venv/bin/r1ai bridge --backend unitree --iface <ethernet interface> --camera none
(The Ethernet interface is the one that gets 192.168.123.222: see 'ifconfig'. On a Mac it's usually en5-en8.)
If the bridge says it gets no rt/lowstate, set CYCLONEDDS_HOME before starting it:
  export CYCLONEDDS_HOME="$DEPS/cyclonedds/install"
EOF
