#!/bin/bash
# One command for when the headset's back: wait for it to connect, build and sign, install, open G1 House.
#   avp/house_app/install.sh            NO_LAUNCH=1 to leave it closed: opening an app takes the immersive space from whoever's in another one.
# It only installs G1 House. Robot World is avp/native/build.sh.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export TEAM="${TEAM:-T47M9TK97G}"
DEVICE="${DEVICE:-00008142-001029D12240C01C}"
"$HERE/build.sh" signed
echo "Built. Waiting for the headset: put it on, or wake it."
for _ in $(seq 1 360); do
  xcrun devicectl list devices 2>/dev/null | grep -i vision | grep -q " connected" && break
  sleep 10
done
xcrun devicectl list devices 2>/dev/null | grep -i vision | grep -q " connected" || { echo "It never connected in an hour."; exit 1; }
xcrun devicectl device install app --device "$DEVICE" "$HOME/.cache/g1house-build/Build/Products/Release-xros/G1House.app"
if [ "${NO_LAUNCH:-0}" != 1 ]; then xcrun devicectl device process launch --device "$DEVICE" ai.proptonomy.g1house; fi
echo "Log, afterwards: xcrun devicectl device copy from --device $DEVICE --domain-type appDataContainer --domain-identifier ai.proptonomy.g1house --source Documents/g1house.log --destination /tmp/g1house.log"
