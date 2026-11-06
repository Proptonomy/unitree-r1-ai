# Teleop trial batches

Every bot batch run by sim/teleop/trials.py, newest last. Each report says what happened, why it failed, what went well and what to change next.

| batch | task | episodes | success | best | settings | tries |
|---|---|---|---|---|---|---|
| [20261103-1753](20261103-1753-cover_on.md) | cover_on | 1 | 0/1 | 0.576 | – | cover_on as cloth_bench.honest (timed straight moves), 20 iterations, NORDIC fit |
| [20261103-1801](20261103-1801-case_on.md) | case_on | 4 | 0/4 | 0.25 | – | stuffing with a top-layer-only opening grip (mode top) |
| [20261103-1807](20261103-1807-case_off.md) | case_off | 4 | 4/4 | 0.0 | – | the honest winning recipe: closed-end seam + 45 deg pitched pillow grip, hands apart 0.45 m in 3 s, case friction 0.5 |
| [20261103-1939](20261103-1939-case_on_started.md) | case_on_started | 4 | 1/4 | 1.0 | – | stuffing with a re-grip (teleop's winning stroke on the started case) |
| [20261103-1950](20261103-1950-case_on_started.md) | case_on_started | 4 | 3/4 (scoring artefact: area coverage 0.18-0.72, see report) | 1.0 | – | v2: lay the opening down (0.14 m over the mattress) before letting go; stop once >= 0.9 |
| [20261104-0124](20261104-0124-case_off.md) | case_off | 2 | 0/2 | 0.5 | – | FOAM: the demonstrations' memory-foam pillow (rounded, 32x50x11 cm, squashy for hands) in a fine self-colliding 40x60 case; the old recipe unchanged |
| [20261104-0137](20261104-0137-case_off.md) | case_off | 4 | 4/4 | 0.0 | – | seam_out 0.08: the left hand takes the closed end 8 cm past the seam (only seam points, no stack) |
| [20261104-0143](20261104-0143-case_off.md) | case_off | 4 | 0/4 | 0.5 | – | VERSION 9: hands held to a standing G1's reach (long side, 45 deg bend), pillow 2 cm from that edge, area score in success |
| [20261104-0152](20261104-0152-case_off_lift.md) | case_off (case_off_lift) | 4 | 4/4 | 0.0 | – | the user's gravity take-off: the closed end lifted in 10 cm steps (grip-checked), the pillow slides out; shake; drop the case beside the robot |
| [20261104-0220](20261104-0220-case_swap.md) | case_swap | 1 | 0/1 | 0.083 | strokes=6 | first full swap: lift the old case off, drop it beside the robot, place the pillow at the new opening, 6 stuffing strokes (v3) |
| [20261104-0255](20261104-0255-case_on_strokes.md) | case_on (case_on_strokes) | 2 | 0/2 | 0.917 | strokes=12 carry=1 carry_h=0.05 mouth0=0.10 | v4: the pillow carried level 5 cm clear of the bed (held near its far end), mouth 10 cm from the start |
| [20261104-0319](20261104-0319-case_on_strokes.md) | case_on (case_on_strokes) | 4 | 1/4 | 1.0 | – | v5 defaults: pillow carried level 5 cm, mouth 10 cm, no draw, depth-driven (local: 9 strokes, inside/area 0.92) |
| [20261104-0332](20261104-0332-sweep-case_on_strokes.md) | case_on (case_on_strokes) sweep | 4 variants × 2 | see report | – | strokes=12 carry_h=0.05 carry_tilt=4 / strokes=12 carry_h=0.06 carry_tilt=3 mouth=0.12 mouth0=0.12 / strokes=12 carry_h=0.06 carry_tilt=0 mouth=0.12 mouth0=0.12 / strokes=12 carry_h=0.08 carry_tilt=4 mouth=0.14 mouth0=0.14 | carry height / tilt / mouth across start seeds (1 thread per server) |
| [20261104-0454](20261104-0454-case_swap.md) | case_swap | 3 | 0/3 | 0.167 | – | the whole swap: lift the old case off, drop it beside the robot, side-step, measured put-on (adapt + unslide) |
| [20261104-0519](20261104-0519-sweep-case_on_strokes.md) | case_on (case_on_strokes) sweep | 4 variants × 6 | see report | – | strokes=14 carry_tilt=4 step_on_reach=0 / strokes=14 carry_tilt=8 step_on_reach=0 / strokes=14 carry_tilt=8 step_on_reach=0.08 / strokes=14 carry_tilt=6 step_on_reach=0.08 | measured put-on: start tilt 4/8/8/6, step after the work off/off/on/on; 6 start seeds each |
| [20261104-1105](20261104-1105-eval-case_swap.md) | case_swap (case_swap) eval | 9 | 7/9 | – | – | the whole swap, latest bot, 9 start positions, in-process on the PC |
| [20261104-1130](20261104-1130-case_swap.md) | case_swap | 4 | 4/4 | 1.0 | – | the whole swap, latest bot (hold+shake on the lift, case-only drag-off, pillow re-placed, lockstep), start positions by seed |
| [20261104-1132](20261104-1132-eval-case_swap.md) | case_swap (case_swap) eval | 9 | 8/9 | – | – | with the colliding arms and torso and the height limit (scene VERSION 11) |
| [20261104-1218](20261104-1218-eval-case_swap.md) | case_swap (case_swap) eval | 12 | 3/12 | – | – | randomised rooms (scene.WORLD: stance, pillow+case moved/turned, spare case on its own, mass, friction) + arm-overlap fallback |
| [20261104-1320](20261104-1320-eval-case_swap.md) | case_swap (case_swap) eval | 12 | 9/12 | – | – | same 12 rooms as 20261104-1218, after the frozen-hand fix + keep_in + step_on_reach 0.10 |
| [20261104-1353](20261104-1353-eval-case_swap.md) | case_swap (case_swap) eval | 12 | 7/12 | – | – | 12 fresh random rooms (never tuned on) after the step-toward-bed + keep_in fixes |
| [20261104-1432](20261104-1432-eval-case_swap.md) | case_swap (case_swap) eval | 24 | 14/24 | – | – | 13-24 again after the drop fix (was 7/12), 25-36 fresh |
| [20261104-1527](20261104-1527-eval-case_swap.md) | case_swap (case_swap) eval | 24 | 15/24 | – | – | same 24 rooms as 20261104-1432 (14/24), after the mid-lift second grip and the new case laid on the bed (VERSION 13) |
| [20261104-1609](20261104-1609-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 5/12 | – | – | put-on in random rooms: defaults |
| [20261104-1626](20261104-1626-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 1/12 | – | stroke=0.06 | put-on in random rooms: stroke=0.06 |
| [20261104-1926](20261104-1926-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 2/12 | – | mouth=0.14 | put-on in random rooms: mouth=0.14 |
| [20261104-1938](20261104-1938-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 9/12 | – | carry_tilt=8 | put-on in random rooms: carry_tilt=8 |
| [20261104-2105](20261104-2105-eval-cover_off.md) | cover_off (cover_off) eval | 4 | 0/4 | – | – | duvet baseline in random starts: the existing cover_off bot |
| [20261104-2118](20261104-2118-eval-cover_on.md) | cover_on (cover_on) eval | 4 | 0/4 | – | – | duvet baseline in random starts: the existing cover_on bot |
| [20261104-2109](20261104-2109-eval-case_swap.md) | case_swap (case_swap) eval | 24 | 4/24 | – | – | hand collision (two-capsule hands) + mouth fingers into the bed + tilt 8; same 24 rooms as 20261104-1527 (15/24, no hand collision) |
| [20261104-2311](20261104-2311-eval-case_swap.md) | case_swap (case_swap) eval | 24 | 6/24 | – | – | realistic hands, no wrist-gap rule; same 24 rooms (4/24 at 20261104-2226) |
| [20261105-0000](20261105-0000-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 7/12 | – | stroke=0.14 | put-on alone, realistic hands: stroke=0.14 |
| [20261104-2358](20261104-2358-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 6/12 | – | – | put-on alone, realistic hands: defaults |
| [20261104-2359](20261104-2359-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 6/12 | – | draw=0.03 | put-on alone, realistic hands: draw=0.03 |
| [20261105-0019](20261105-0019-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 0/12 | – | – | FLUFFY overstuffed pillow, put-on alone, realistic hands, defaults |
| [20261105-0020](20261105-0020-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 3/12 | – | hang_at=0.12 | put-on alone, realistic hands, with the person's upright step (hang) once 12 cm in |
| [20261105-0340](20261105-0340-eval-case_off.md) | case_off (case_off_lift) eval | 24 | 23/24 | – | – | milestone 1: LEARNED take-off policy (takeoff_v1.pt, behaviour cloning), unseen rooms |
| [20261105-0347](20261105-0347-eval-case_off.md) | case_off (case_off_lift) eval | 24 | 24/24 | – | – | milestone 1: the scripted expert on the same unseen rooms |
| [20261105-1028](20261105-1028-eval-case_on.md) | case_on (case_on_strokes) eval | 24 | 5/24 | – | – | milestone 2: LEARNED put-on policy (puton_v1.pt), unseen rooms |
| [20261105-1049](20261105-1049-eval-case_on.md) | case_on (case_on_strokes) eval | 24 | 8/24 | – | – | milestone 2: the scripted put-on expert on the same unseen rooms |
| [20261106-1354](20261106-1354-eval-case_swap.md) | case_swap (case_swap) eval | 24 | 4/24 | – | – | full swap (scripted) with the real robot body: G1 arms by IK + physical Dex5 hands + real-geometry self-collision |
| [20261106-1443](20261106-1443-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 4/12 | – | – | put-on alone, real robot body (G1 + Dex5): defaults |
| [20261106-1444](20261106-1444-eval-case_on.md) | case_on (case_on_strokes) eval | 12 | 0/12 | – | press=0.03 | put-on alone, real robot body (G1 + Dex5): press=0.03 |
