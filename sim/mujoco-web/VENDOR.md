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

See `git log -- sim/mujoco-web` after the vendoring commit, and the list below.
