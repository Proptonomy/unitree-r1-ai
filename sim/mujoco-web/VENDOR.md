# Vendored: unitree-mujoco-web

- Upstream: <https://github.com/legion1581/unitree-mujoco-web> (MIT, Konstantin Severov; `LICENSE` here)
- Commit: `319941c` (2026-09-29, "README: add G1 dance, Go2 back stand and R1 dance demo GIFs")
- Copied without `.git`; Unitree's policy weights were never in upstream and are not here either
  (they live in `~/.cache/r1ai/policy-packs/`, see README-r1ai.md).

## Left out of the copy

- `public/assets/models/g1/` and `public/assets/models/go2/` (133 MB): we only run the R1. The code paths for those
  robots stay; without a bundle the worker shows its "no robot models" notice instead of compiling.
- `docs/media/` (15 MB of demo GIFs); the upstream README still links them.

## Our changes on top

Everything of ours is marked `r1ai` in the code; `git log -- sim/mujoco-web` after the vendoring commit has the diffs.

- `vite.config.ts`: port 5196 (strict), 127.0.0.1 only, `/api` proxied to our bridge (`R1AI_BRIDGE_URL`), and a
  read-only route for the policy-pack folder (`/r1ai/packs/…`, `R1AI_POLICY_PACKS`, default
  `~/.cache/r1ai/policy-packs/`): bundles, pack zips, extracted pack folders.
- `src/worker/sim.worker.ts`: first-load import from that route when IndexedDB has no R1 packs; the R1 AIR model when
  there is no policy; messages `sticks` (hold the remote sticks), `armSdk` (emulated rt/arm_sdk client between the
  policy and the motors) and `handover` (switch policy keeping the robot's state, quietly); joint angles in the
  inspect snapshot.
- `src/sim/protocol.ts`: those messages and fields.
- `src/main.ts`: Follow mode wired in (keys and pad sticks ignored while following), 830 as the default policy, the
  empty-folder notice, `window.r1sim` for tests.
- `src/ui/panel.ts`: `el` / `button` / `block` exported.
- `src/core/drivers/index.ts`: packs with an `r1wbc:` block (family `r1ai_wbc`, made by `tools/wbc/make_pack.py`) run
  with our driver, `src/r1ai/wbc.ts`; `src/main.ts` adds `window.r1sim.remote(combo)` for tests.
- New: `src/r1ai/` (Follow mode, arm-SDK joint table, our leg policy's driver), `e2e/wbc.mjs`, `e2e/follow.mjs`, `README-r1ai.md`, this file.
