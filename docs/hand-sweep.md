# Which hand is strong enough: grip and hand-mass sweep (2026-11-12)

Question: which third-party hands (BrainCo Revo 2, Inspire RH56, Unitree Dex3-1 / Dex1-1, AgiBot OmniHand) are strong
enough for the cleaning tasks we simulate, on a G1 (target) and, as a plus, on our R1 AIR.

**What the sim can and can't say.** Every grip is a weld that a hand near enough turns on (avp/training/scene.py).
So the sweep varies only what a weld can model: how much load a hand holds before the thing slips (`R1AI_GRIP_N`,
the cloth pinch and fist limits scale with it) and how heavy the hand is (`R1AI_HAND_KG`). Finger count, pinch
geometry, touch sensing and two-jaw vs five-finger grasps are not in it. A vendor's "grip force" is a squeeze; the
sim's limit is a holding load. Treat the mapping of hands onto this curve as approximate.

## G1: scripted player, 7 tasks x 60 seeds (9000-9059), realism spring_off + grip_limits + dyn_rand

Run on the 4070 PC with `avp/training/sweep_collect.py` (collect.py plus a stall timeout). `soft` was left out: on
the Windows PC it fails to build the pillow and laundry models (MemoryError in `spec.delete`), and on the Mac it
changed nothing measurable (avp/training/README.md). Passes per 60, Dex5 hands (about 1 kg) unless the column says:

| Task | 10 N | 20 N | **35 N (baseline)** | 50 N | 80 N | 35 N, 0.4 kg hand | 35 N, 0.7 kg hand |
|---|---:|---:|---:|---:|---:|---:|---:|
| laundry_to_basket | 20 | 39 | 47 | 49 | 49 | 48 | 45 |
| pillow_on_bed | 23 | 47 | 45 | 45 | 45 | 41 | 38 |
| rubbish_to_bin | 51 | 51 | 51 | 51 | 51 | 55 | 52 |
| strip_sheet | 33 | 36 | 36 | 36 | 36 | 39 | 39 |
| sweep_crumbs | 38 | 39 | 36 | 38 | 36 | 41 | 36 |
| tidy_to_shelf | 29 | 29 | 29 | 29 | 29 | 24 | 26 |
| wipe_counter | 20 | 23 | 24 | 22 | 22 | 26 | 23 |
| **total / 420** | **214** | **264** | **268** | **270** | **268** | **274** | **259** |
| slips / lost grips | 912 / 100 | 486 / 38 | 394 / 36 | 445 / 28 | 354 / 29 | 571 / 34 | 451 / 32 |

Same seeds in every column, so changes can be paired against the baseline: 10 N loses 61 attempts and gains 7;
20 N loses 11, gains 7; 50 N and 80 N change 8-10 attempts each way. A hand's mass reshuffles about 55 attempts each
way (0.4 kg: +59 / -53; 0.7 kg: +48 / -57): the scripted player is chaotic under randomised dynamics, and that is
the noise floor for a single setting.

What it says:
- **Holding load matters up to about 35 N, not beyond.** Below 20 N the laundry and the pillow slip out (10 N:
  laundry 47 -> 20, pillow 45 -> 23). 20 N costs a little on laundry (47 -> 39). From 35 N to 80 N nothing changes.
- **Hand mass from 0.4 to 1.0 kg makes no measurable difference on the G1.** Lighter is not worse.
- Peak load at the hand in passing 80 N runs (median / p90): laundry 39 / 77 N, pillow 25 / 41 N, rubbish 3 / 10 N,
  tidy 6 / 16 N; wipe and sweep 45-50 / 70-110 N, mostly the palm pressing down, which the limit does not count.

## Hands placed on the curve (published figures, approximate)

| Hand | Published | Where it lands |
|---|---|---|
| BrainCo Revo 2 | grip >= 50 N, pinch >= 15 N, payload >= 20 kg, 383 g | above the knee: as good as any setting here |
| Unitree Dex1-1 (2 jaws) | 5-120 N, 5 kg by friction, 550 g | above the knee for holding; cannot take one cloth layer (not modelled) |
| Inspire RH56DFTP / E2 | about 30 N per fingertip (resellers), 790 g | near the knee: probably a little loss on laundry |
| Unitree Dex5-1 | the 35 N baseline, about 1 kg | the knee |
| Unitree Dex3-1 | Unitree: holds a 500 g ball (about 5 N); one reseller: >= 38 N | Unitree's own rating is below 10 N: large losses on laundry and pillow |
| AgiBot OmniHand | not published | unknown |

## R1 AIR with a bolted-on hand (sim/household, `r1air.py`, `r1air_bench.py`)

The R1 EDU model with the wrist locked, the waist out of the IK, the hand fixed at a pitch angle and weighing
0.383 kg (Revo 2), against the EDU with Dex3 hands. One run each (the household tasks are deterministic).

| | Counter wiped | Crumbs off the counter | Bed strip |
|---|---:|---:|---|
| R1 EDU, Dex3 | 55 % | 4 of 12 | did not finish ("nothing within reach to pinch"), no fall |
| AIR, hand at +30 deg | **60 %** | 5 | fell |
| AIR, 0 deg | 57 % | 3 | fell |
| AIR, -30 deg | 36 % | 1 | did not finish, no fall |
| AIR, -60 deg | 37 % | 0 | fell |
| AIR, +60 deg | 14 % | 1 | fell |

A hand bolted on at about +30 deg wipes as well as the EDU with its wrist. Bed stripping does not work for either
R1 here (the EDU did not finish it either), and the AIR variant fell in 4 of 5 runs. The AIR is approximated: the
EDU's body and its 816 walking net (which balances with a waist the AIR does not have).

## Reproduce

```bash
# G1 sweep, one cell (on the PC, under a held ssh session: launched detached there, workers hang)
R1AI_REALISM=spring_off,grip_limits,dyn_rand R1AI_GRIP_N=20 R1AI_HAND_KG=0.4 \
  python avp/training/sweep_collect.py --tasks all --seeds 9000:9060 --workers 12 --out <dir>
# R1 AIR
cd sim/household && .venv/bin/python r1air_bench.py --tasks wipe_counter,strip_bed --pitches=-60,-30,0,30,60
```
