# Household simulation (MuJoCo, Unitree's G1 and R1)

A humanoid in a small apartment doing housework in MuJoCo: stripping a bed (cloth), wiping a kitchen counter.
Plan, results and limits: [docs/household-sim.md](../../docs/household-sim.md).

```bash
cd sim/household
./fetch.sh                                   # models + Unitree's policies into ~/.cache/r1ai/household, venv
.venv/bin/python strip_bed.py    --video out/strip_bed.mp4    --summary out/strip_bed.json
.venv/bin/python wipe_counter.py --video out/wipe_counter.mp4 --summary out/wipe_counter.json
```

| File | What |
|---|---|
| `apartment.py` | the scene: bedroom with a double bed and a cloth sheet, doorway, kitchen counter with sink, sponge, crumbs, floor dirt |
| `g1.py` | Unitree G1 (29 joints, three-finger hands) with Unitree's `unitree_rl_lab` velocity policy, run as Unitree's C++ deploy code runs it |
| `manip.py` | arm IK, the cloth pinch, tool grip (weld) |
| `sim.py` | the harness: walk to a point, reach (closed loop), grab, video, fall detection, event log |
| `strip_bed.py`, `wipe_counter.py` | the tasks; each prints events and a JSON summary with measured outcomes |

Nothing from Unitree or DeepMind is committed: `fetch.sh` downloads it. `out/` and `.venv/` are gitignored.
