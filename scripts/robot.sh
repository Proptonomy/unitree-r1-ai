#!/usr/bin/env bash
# Our R1 over Wi-Fi, from this laptop. The AES key lives in the macOS Keychain, never in the repo.
#
#   scripts/robot.sh save-key <32-hex-key>   store the key (once)
#   scripts/robot.sh check                   is the robot reachable, is the key there, is the app free?
#   scripts/robot.sh start [robot-ip] [bridge options]   start the bridge and open the viewer,
#                                            e.g. start 172.20.10.4 --pilot-max-step 1.5
#   scripts/robot.sh walk-check              guided first walk, turn, STOP and video-delay check (bridge running)
#   scripts/robot.sh sim [bridge options]    the simulator instead of the robot, in the background + the viewer
#   scripts/robot.sh sim-stop                stop the simulator and its viewer (never touches a real-robot bridge)
#   scripts/robot.sh viewer                  (re)start just the viewer against the bridge on :8765
#   scripts/robot.sh physics                 (re)start the physics sim (MuJoCo + Unitree's policies) on :5196,
#                                            following the bridge on :$R1AI_PORT (packs: ~/.cache/r1ai/policy-packs)
#
# Robot IP: argument, else $UNITREE_ROBOT_IP, else the last one that worked (~/.r1ai/robot_ip), else 172.20.10.4 (hotspot).
# Without an IP argument, check/start look for the robot on this Mac's /24 when that IP doesn't answer (DHCP on the
# office Wi-Fi hands out a new address now and then: 10.68.10.69, then .70).
# The viewer is the Vite app in web/ (npm run dev, hot reload) on :5190, proxying the bridge's API, so a UI
# change never needs a bridge restart. Its log: ~/.r1ai/viewer.log.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SERVICE="unitree-r1-aes-key"
SERIAL="E39N1000Q5UB1F0D"
IP_FILE="$HOME/.r1ai/robot_ip"
IP_GIVEN="${2:-}"
IP="${2:-${UNITREE_ROBOT_IP:-$(cat "$IP_FILE" 2>/dev/null || echo 172.20.10.4)}}"
PORT="${R1AI_PORT:-8765}"  # the bridge's port (R1AI_PORT=8766 for a second simulator)
VIEWER_PORT=5190
VIEWER="http://127.0.0.1:$VIEWER_PORT/"
PHYSICS_PORT=5196

key() { security find-generic-password -a "$SERIAL" -s "$SERVICE" -w 2>/dev/null || true; }

reachable() {
  curl -s -m 3 "http://$IP:9991/con_notify" | base64 -d 2>/dev/null | grep -q '"data2"'
}

# the robot on this Mac's subnet: the first address whose WebRTC port answers like the robot (all 254 in parallel)
find_robot() {
  local me net tmp
  me="$(ipconfig getifaddr en0 2>/dev/null || true)"; [ -n "$me" ] || return 1
  net="${me%.*}"; tmp="$(mktemp -d)"
  for i in $(seq 1 254); do
    (curl -s -m 3 "http://$net.$i:9991/con_notify" | base64 -d 2>/dev/null | grep -q '"data2"' && touch "$tmp/$net.$i") &
  done
  wait
  local found; found="$(ls "$tmp" | head -1)"; rm -rf "$tmp"
  [ -n "$found" ] || return 1
  IP="$found"
}

# reachable at $IP, else (no IP argument) found on the subnet; remembers the address that worked
locate() {
  if ! reachable; then
    [ -z "$IP_GIVEN" ] || return 1
    echo "robot not at $IP; looking on this Mac's subnet..."
    find_robot && reachable || return 1
  fi
  mkdir -p "$HOME/.r1ai"; echo "$IP" > "$IP_FILE"
}

# Jev (fast pilot decisions) needs an OpenRouter key: env, else the Keychain, else the Proptonomy
# dev settings this laptop already has (read into this process only, never written anywhere).
openrouter_key() {
  if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    OPENROUTER_API_KEY="$(security find-generic-password -s openrouter-api-key -w 2>/dev/null || true)"
    PSET="$HOME/Documents/GitHub/Proptonomy/Proptonomy.Backend/src/appsettings.Development.json"
    if [ -z "$OPENROUTER_API_KEY" ] && [ -f "$PSET" ]; then
      OPENROUTER_API_KEY="$(python3 -c "import re,sys;m=re.search(r'\"OpenRouter\"\s*:\s*\{[^}]*?\"ApiKey\"\s*:\s*\"([^\"]+)',open(sys.argv[1]).read(),re.S);print(m.group(1) if m else '')" "$PSET")"
    fi
    export OPENROUTER_API_KEY
  fi
}

# what listens on $PORT: "sim", "webrtc", "unitree", "other" or "" (nothing)
on_port() {
  lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1 || { echo ""; return; }
  curl -s -m 2 "http://127.0.0.1:$PORT/api/state" | python3 -c "import json,sys
try: print(json.load(sys.stdin)['robot']['backend'])
except Exception: print('other')" 2>/dev/null || echo other
}

# the Vite viewer in the background, proxying the bridge on $PORT (once: a running one is kept)
viewer() {
  lsof -nP -iTCP:$VIEWER_PORT -sTCP:LISTEN >/dev/null 2>&1 && return 0
  command -v npm >/dev/null || { echo "no npm: install Node to run the viewer (brew install node)"; return 1; }
  mkdir -p "$HOME/.r1ai"
  [ -d "$ROOT/web/node_modules" ] || (cd "$ROOT/web" && npm install --no-audit --no-fund >"$HOME/.r1ai/viewer.log" 2>&1)
  (cd "$ROOT/web" && R1AI_BRIDGE_URL="http://127.0.0.1:$PORT" nohup npm run dev >"$HOME/.r1ai/viewer.log" 2>&1 &)
  for _ in $(seq 1 40); do lsof -nP -iTCP:$VIEWER_PORT -sTCP:LISTEN >/dev/null 2>&1 && return 0; sleep 0.25; done
  echo "the viewer didn't start; see ~/.r1ai/viewer.log"; return 1
}

# the physics sim (sim/mujoco-web, Vite) in the background, following the bridge on $PORT; it only reads /api/state
physics() {
  command -v npm >/dev/null || { echo "no npm: install Node to run the physics sim (brew install node)"; return 1; }
  mkdir -p "$HOME/.r1ai"
  [ -d "$ROOT/sim/mujoco-web/node_modules" ] || (cd "$ROOT/sim/mujoco-web" && npm install --no-audit --no-fund >"$HOME/.r1ai/physics.log" 2>&1)
  (cd "$ROOT/sim/mujoco-web" && R1AI_BRIDGE_URL="http://127.0.0.1:$PORT" nohup npm run dev >"$HOME/.r1ai/physics.log" 2>&1 &)
  for _ in $(seq 1 40); do lsof -nP -iTCP:$PHYSICS_PORT -sTCP:LISTEN >/dev/null 2>&1 && return 0; sleep 0.25; done
  echo "the physics sim didn't start; see ~/.r1ai/physics.log"; return 1
}

case "${1:-}" in
  save-key)
    k="${2:-}"
    [[ "$k" =~ ^[0-9a-fA-F]{32}$ ]] || { echo "the key is 32 hex characters, e.g. 6c5123…"; exit 1; }
    security add-generic-password -U -a "$SERIAL" -s "$SERVICE" -w "$k"
    echo "saved to the Keychain (service $SERVICE, account $SERIAL)"
    ;;
  check)
    if locate; then echo "robot:  reachable at $IP (WebRTC port 9991)"; else echo "robot:  NOT reachable at $IP: same Wi-Fi/hotspot? robot powered on?"; fi
    if [ -n "$(key)" ]; then echo "key:    in the Keychain"; else echo "key:    missing: scripts/robot.sh save-key <key>"; fi
    if lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then echo "bridge: something already listens on :$PORT (an old bridge? stop it first)"; else echo "bridge: port $PORT free"; fi
    echo "app:    close the Unitree app on every phone: the robot takes one Wi-Fi client at a time"
    ;;
  start)
    k="$(key)"; k="${k:-${UNITREE_AES_128_KEY:-}}"
    [ -n "$k" ] || { echo "no key yet: scripts/robot.sh save-key <key>"; exit 1; }
    locate || { echo "robot not reachable at $IP or on this subnet (pass the IP: scripts/robot.sh start <ip>)"; exit 1; }
    openrouter_key
    [ -n "${OPENROUTER_API_KEY:-}" ] || echo "note: no OpenRouter key, so the AI pilot uses Gemini (slower)"
    viewer && echo "viewer: $VIEWER"
    (sleep 6 && open "$VIEWER") &
    cd "$ROOT"
    UNITREE_AES_128_KEY="$k" exec .venv/bin/r1ai bridge --backend webrtc --robot-ip "$IP" --port "$PORT" "${@:3}"
    ;;
  sim)
    case "$(on_port)" in
      sim) viewer; echo "the simulator already runs: $VIEWER"; open "$VIEWER"; exit 0 ;;
      "") ;;
      *) echo "port $PORT is taken by something else (the real robot's bridge?); stop that first"; exit 1 ;;
    esac
    openrouter_key
    mkdir -p "$HOME/.r1ai"
    cd "$ROOT"
    # routines and mode buttons are on: harmless in the simulator, and that's where to try them
    nohup .venv/bin/r1ai bridge --backend sim --port "$PORT" --sim-battery 100 --allow-performances --allow-modes "${@:2}" \
      > "$HOME/.r1ai/sim.log" 2>&1 &
    for _ in $(seq 1 40); do [ "$(on_port)" = sim ] && break; sleep 0.5; done
    if [ "$(on_port)" = sim ]; then
      viewer || exit 1
      echo "simulator running: $VIEWER  (logs: ~/.r1ai/sim.log, ~/.r1ai/viewer.log; stop: scripts/robot.sh sim-stop)"
      open "$VIEWER"
    else
      echo "the simulator didn't start; see ~/.r1ai/sim.log"; exit 1
    fi
    ;;
  sim-stop)
    case "$(on_port)" in
      sim) kill $(lsof -nP -tiTCP:$PORT -sTCP:LISTEN) && echo "simulator stopped"
           pids="$(lsof -nP -tiTCP:$VIEWER_PORT -sTCP:LISTEN || true)"; [ -z "$pids" ] || { kill $pids; echo "viewer stopped"; } ;;
      "") echo "no simulator running" ;;
      *) echo "port $PORT is not the simulator (the real robot's bridge?); not touching it"; exit 1 ;;
    esac
    ;;
  viewer)
    pids="$(lsof -nP -tiTCP:$VIEWER_PORT -sTCP:LISTEN || true)"; [ -z "$pids" ] || kill $pids
    sleep 0.5; viewer && echo "viewer: $VIEWER (bridge :$PORT)" && open "$VIEWER"
    ;;
  physics)
    pids="$(lsof -nP -tiTCP:$PHYSICS_PORT -sTCP:LISTEN || true)"; [ -z "$pids" ] || kill $pids
    sleep 0.5
    physics && echo "physics sim: http://127.0.0.1:$PHYSICS_PORT/ (follows the bridge on :$PORT; log ~/.r1ai/physics.log)" \
      && open "http://127.0.0.1:$PHYSICS_PORT/"
    ;;
  walk-check)
    cd "$ROOT"
    exec .venv/bin/python scripts/wifi_walk_check.py
    ;;
  wifi)
    # Put the robot on a Wi-Fi network over Bluetooth LE, like the app:
    #   scripts/robot.sh wifi scan                     find the robot over BLE (no key needed)
    #   scripts/robot.sh wifi status                   handshake + read time/serial/MAC (read-only)
    #   scripts/robot.sh wifi connect <ssid> <pass>    provision a Wi-Fi (STA) network
    # The AES key comes from the Keychain (same key as the WebRTC backend). macOS asks the
    # terminal for Bluetooth access on first use (System Settings > Privacy & Security > Bluetooth).
    cd "$ROOT"
    sub="${2:-}"
    if [ "$sub" = "scan" ]; then
      exec .venv/bin/r1ai wifi scan "${@:3}"   # scan needs no key
    fi
    k="$(key)"; k="${k:-${UNITREE_AES_128_KEY:-}}"
    [ -n "$k" ] || { echo "no key yet: scripts/robot.sh save-key <key>"; exit 1; }
    UNITREE_AES_128_KEY="$k" exec .venv/bin/r1ai wifi "${@:2}"
    ;;
  *)
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
