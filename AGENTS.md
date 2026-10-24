# Notes for coding agents

- Python package in `src/r1ai`. Tests: `uv run pytest` (all run against the simulator; no robot needed).
- Everything that runs on the robot (`joints`, `kinematics`, `safety`, `arm_control`, `backends`, `camera`, `bridge`)
  must stay Python 3.8 compatible: `from __future__ import annotations`, `typing.Dict/List/Optional` in pydantic models,
  no `match`, no `X | Y` at runtime. CI runs the suite on 3.8. `mcp_server.py` and `mimic/` run on the laptop (3.10+).
- Safety invariants (keep them):
  - every command goes through the bridge; limits are enforced there, not in prompts;
  - walk commands always carry a capped duration; never `continous_move=True`, never `zero_torque`;
  - mode changes only with `--allow-modes`; never exposed to the MCP server unless `R1AI_ALLOW_MODES=1`;
  - the R1 arm_sdk weight is `LowCmd.mode_pr` (0..100). Slot 29 is head pitch on the R1, unlike the G1;
  - never call MotionSwitcher ReleaseMode in the arm path;
  - every numeric input is checked with math.isfinite (JSON allows NaN, which slips past min/max);
  - motion commands go through the bridge's cmd_lock and the stop counter, so a stop beats queued walks;
  - the arm controller's self-collision filter (kinematics.clearance) runs on every step; don't bypass it;
  - streaming IK stays on its current branch (solve_arm with q_init never jumps configuration).
- Joint signs: elbow 0 = 90 degree bend (forearm forward); check new kinematics against `kinematics.frames()` in tests.
