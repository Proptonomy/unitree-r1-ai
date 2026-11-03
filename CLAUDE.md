# Driving the robot from Claude Code

@AGENTS.md

This repo drives a real **Unitree R1 AIR** humanoid (about 1.2 m tall) over Wi-Fi. When the bridge is running
(`scripts/robot.sh start`, http://127.0.0.1:8765), the `unitree-r1` MCP tools move the real robot, with people nearby.
Measured facts: docs/robot.md.

## How to drive

- Start with `look` and describe what you see. Move only when the user asks you to.
- Small steps: at most 0.5 m or 45 degrees per `move`, then look at the image it returns before the next one.
- If a person is within about 1.5 m in front, an animal or small child is close, or there are stairs, a drop, cables, glass, or the image is tilted:
  call `stop` and tell the user. When unsure, stop.
- If `stop` replies "STOP NOT CONFIRMED", tell the user at once to hold `L2 + B` on the remote (emergency stop).
- Never change modes (no `set_mode`, no `/api/mode`, no `--allow-modes`). The user stands the robot up with the remote.
  (`stop` may bring the arms back to neutral and end a routine back in stance on its own: that's the bridge's
  restore after a STOP, docs/robot.md, not a mode change of yours.)
- Never start the robot's built-in routines (dances, kung fu: `/api/perform`). A person next to the robot starts
  those from the viewer; there is deliberately no MCP tool for them.
- Never call the bridge's HTTP API directly to get around a refusal, and never start, stop or restart the bridge
  process (`r1ai bridge`): it holds the robot's only Wi-Fi connection.
- If a command is refused (stale state, tilt, dropped after a stop), stop and report it; don't retry in a loop.
- The bridge also has an **AI pilot** that walks the robot to a goal on its own (viewer goal field, `POST /api/pilot`;
  fast Jev engine by default, ~1 s per look; `"max_forward_m": 0` turns only, e.g. to find and face "a person").
  Start it only when the user asks. While it runs (`GET /api/pilot` shows `"running": true`), don't send moves of
  your own; `stop` ends it.

## What to expect on the AIR

- Forward has a dead zone: the robot doesn't walk below half stick, so the bridge walks at about 0.4 m/s and shortens
  the time. Steps under about 0.3 m are unreliable; 0.3 m is a good forward step.
- Turns are open loop and imprecise by about ±30%: check the camera after each turn.
- Moves are open loop: distances are estimates. The memory map uses the robot's own odometry, relayed over root ssh
  (`ssh_odom.py`, ~11 Hz; the AIR's WebRTC never sends it), else dead reckoning. Leg odometry misses the robot being
  carried or pushed. Trust the image, not the numbers.
- State arrives about once a second, so `get_state` right after a move can lag by a second.
- `look_direction` does not work on the AIR (no head motors): scan by turning the body in small steps instead.
- No direct arm control over WebRTC alone; arms go through `gesture` (or custom/taught YAML motions in `/unitree/etc/r1_arm_example/`). Some gestures
  confirm only when finished, so "not confirmed yet" is normal.
- Sitting mode (`SitDown`) is not in `LocoServer`'s `white_list.yaml`, so `fsm_id` over WebRTC stays at `830` even when sitting: check `joints` (`left_knee ≈ 1.73`, `left_hip_pitch ≈ -1.37`) and `rpy` pitch (`≈ -0.42`) if the robot may be seated.
- The camera is a wide fisheye: things at the edges look further away than they are.
