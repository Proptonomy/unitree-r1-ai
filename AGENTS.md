# Notes for coding agents

- For PR creation, readiness, or screenshot repairs, use [the Unitree PR skill](.claude/skills/unitree-pr/SKILL.md).
  Upload review screenshots as GitHub attachments; private-repository raw image URLs do not work reliably in PRs.
- Python package in `src/r1ai`. Tests: `uv run pytest` (simulator and stubbed robot libraries; no robot needed).
- Python 3.11+ (`requires-python` in pyproject.toml; CI runs 3.11 and 3.12 on the exact versions in `uv.lock`).
  Everything runs on the laptop; nothing is installed on the robot. After changing dependencies: `uv lock` and commit `uv.lock`.
- Our robot is an R1 AIR driven over Wi-Fi (`--backend webrtc`); see docs/robot.md for what was measured.
  The cable/SDK backend (`--backend unitree`) and the arm/head paths only work on an R1 EDU.
- `tools/onrobot_moves` and `tools/autonomy` move the real robot over root SSH, around the bridge. Never start them from a session unless the user asks for that run, and never add them to the bridge or the MCP tools.
- `CLAUDE.md` is for sessions that drive the real robot through the MCP tools; keep it in line with docs/robot.md.
- Safety invariants (keep them):
  - every command goes through the bridge; limits are enforced there, not in prompts;
  - walk commands always carry a capped duration; never `continous_move=True`, never `zero_torque`;
  - over Wi-Fi the bridge streams joystick messages only for that duration, then centres the sticks;
    a new command or stop replaces the stream at once;
  - mode changes only with `--allow-modes`; never exposed to the MCP server unless `R1AI_ALLOW_MODES=1`;
  - the one exception, after a STOP the bridge handled (`/api/stop`, `r1ai.stop_restore`, off with `--no-restore-on-stop`):
    the arm service's `Release` if a gesture/taught motion/arm action it sent may still be playing, and the FSM a routine
    it started from (Lock or a walking FSM, recorded at the start; on the AIR the stop's own Lock is that request); only
    from locomotion, stance or that routine, never from seated, lying, damped, zero torque, tilted or an unknown FSM, and
    never from the MCP mode tools; STOP itself never waits for it;
  - built-in routines (`/api/perform`: dances, kung fu) only with `--allow-performances`, only from stance, and
    never in the MCP server; their FSM ids must match unitree_webrtc_connect's table (never guessed);
  - the R1 arm_sdk weight is `LowCmd.mode_pr` (0..100). Slot 29 is head pitch on the R1, unlike the G1;
  - never call MotionSwitcher ReleaseMode in the arm path;
  - every numeric input is checked with math.isfinite (JSON allows NaN, which slips past min/max);
  - motion commands go through the bridge's cmd_lock and the stop counter, so a stop beats queued walks;
  - gestures are sent outside cmd_lock (some are acknowledged only when finished), so a STOP never waits behind one;
  - the arm controller's self-collision filter (kinematics.clearance) runs on every step; don't bypass it;
  - streaming IK stays on its current branch (solve_arm with q_init never jumps configuration).
- The viewer is a plain Vite + React app in `web/`: `npm run dev` (or `scripts/robot.sh viewer`) serves it on :5190
  with hot reload and proxies the bridge (`R1AI_BRIDGE_URL`, default :8765), so UI changes never restart the bridge.
  No build output is committed; `npm run build` writes `web/dist` (gitignored), which the bridge serves at `/` if present.
  Its element ids (`#cam`, `#videoOverlay`, `#popupLayer`, `#overlayTools`, `#pilotGoal`/`#pilotGo`, `#stop`, `#pad`, ...),
  `body.clean` and `window.r1` are a contract with `static/vision-overlay.js`/`vision-me.js`, which it loads:
  keep them, and keep those elements always mounted (Follow's stop conditions listen on them).
  Driving keys and STOP live in `web/src/lib/drive.ts`, ported from the earlier plain-HTML viewer (one addition: a hidden tab stops a walk).
  Before committing a viewer change that touches behaviour, run `web/e2e/parity.mjs` on a spare sim bridge (never 8765,
  never the real robot) before and after the change and compare the reports; `web/e2e/contrast.mjs` checks text over real frames.
- Joint signs: elbow 0 = 90 degree bend (forearm forward); check new kinematics against `kinematics.frames()` in tests.
