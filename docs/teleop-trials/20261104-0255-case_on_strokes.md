# Trial batch 20261104-0255: case_on (case_on_strokes)

- code: `87ae939 trials.sync copies only the files changed since the PC's last synced commit; sweep.py: 1 MuJoCo thread per server by default (4 x 4 threads ran each at 0.025x real time)`
- settings: strokes=12 carry=1 carry_h=0.05 mouth0=0.10
- episodes: 2 (asked 2)
- tries: v4: the pillow carried level 5 cm clear of the bed (held near its far end), mouth 10 cm from the start

## Episodes

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-024514-case_on-s0 | case_on | bot | 185.1 | 0.0 → 0.0 (0.917) | 0.0 → 0.0 (0.267) | 53% / 48% | 1.0 | 0.76 | 3 | ✗ |
| 20261104-024957-case_on-s2 | case_on | bot | 188.7 | 0.0 → 0.0 (0.583) | 0.0 → 0.0 (0.3) | 60% / 37% | 1.0 | 0.96 | 3 | ✗ |

## 20261104-024514-case_on-s0

**What happened**

**What went well**
- real progress: the case moved 92% of the way (0.00 → best 0.92)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #2 (+0.25); median per stroke +0.000

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- progress stalled over the last 4 strokes (+0.000 each): change the stroke (side, length, re-grip point) rather than repeat it
- at the robot's full reach for left 53%, right 48% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.27) disagrees with the slice score (0.92): the case is on askew; pull it straight, both sides

- left: 2.1-12.4 s hem (6 pts, release); 15.8-23.6 s hem (6 pts, release); 27.0-35.9 s hem (6 pts, release); 39.3-48.1 s hem (6 pts, release); 51.4-59.2 s hem (6 pts, release); 62.5-71.4 s hem (6 pts, release); 74.6-82.3 s hem (6 pts, release)
- right: 6.4-10.2 s pillow (1 pts, release); 18.6-21.4 s pillow (1 pts, release); 29.9-33.7 s pillow (1 pts, release); 42.1-45.9 s pillow (1 pts, release); 54.2-57.0 s pillow (1 pts, release); 65.4-69.2 s pillow (1 pts, release); 77.4-80.1 s pillow (1 pts, release); 101.4-104.2 s pillow (1 pts, release); 120.2-122.9 s pillow (1 pts, release); 139.0-141.7 s pillow (1 pts, release); 157.8-160.6 s pillow (1 pts, release); 176.4-179.2 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 12.0, 'draw': 0.06, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.05}:
  - 0.0 s: episode 1: case_on (case_on_strokes)
  - 10.17 s: stroke 1: mouth hem 6, push pillow, done, inside 0.17 area 0.1
  - 21.3 s: stroke 2: mouth hem 6, push pillow, done, inside 0.42 area 0.25
  - 33.63 s: stroke 3: mouth hem 6, push pillow, done, inside 0.42 area 0.183
  - 45.83 s: stroke 4: mouth hem 6, push pillow, done, inside 0.50 area 0.15
  - 56.9 s: stroke 5: mouth hem 6, push pillow, done, inside 0.50 area 0.133
  - 69.1 s: stroke 6: mouth hem 6, push pillow, done, inside 0.50 area 0.1
  - 80.03 s: stroke 7: mouth hem 6, push pillow, reach, inside 0.50 area 0.1
  - 93.97 s: left got nothing at [0.166 5.714 0.039], wanted hem: again
  - 96.9 s: left got nothing at [0.149 5.703 0.039], wanted hem: again
  - 97.5 s: could not pinch the opening's top layer
  - 104.1 s: stroke 8: mouth  0, push pillow, reach, inside 0.00 area 0.0
  - 108.1 s: pillow at the edge of reach
  - 113.7 s: left got nothing at [0.166 5.715 0.039], wanted hem: again

## 20261104-024957-case_on-s2

**What happened**

**What went well**
- real progress: the case moved 58% of the way (0.00 → best 0.58)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (71 N of 60): pull slower or with a second hand
- no per-stroke data: record the bot's events (bot.py --save) to see where it stalls
- at the robot's full reach for left 60%, right 37% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.30) disagrees with the slice score (0.58): the case is on askew; pull it straight, both sides

- left: 2.2-12.6 s hem (6 pts, release); 15.8-24.7 s hem (6 pts, release); 28.0-36.8 s hem (6 pts, release); 40.3-48.0 s hem (6 pts, release); 51.3-60.1 s hem (6 pts, release); 63.6-71.3 s hem (6 pts, release)
- right: 6.6-10.4 s pillow (1 pts, release); 18.7-22.5 s pillow (1 pts, release); 30.8-34.6 s pillow (1 pts, release); 43.1-45.8 s pillow (1 pts, release); 54.2-57.9 s pillow (1 pts, release); 66.4-69.1 s pillow (1 pts, release); 86.7-89.5 s pillow (1 pts, release); 105.2-107.9 s pillow (1 pts, release); 123.8-126.5 s pillow (1 pts, release); 142.6-145.4 s pillow (1 pts, release); 161.1-163.8 s pillow (1 pts, release); 180.0-182.8 s pillow (1 pts, release)
- bot strategy None with None:

## Across episodes

- 0/2 succeeded

**Top improvements for the next version**
- 2×: the opening hold took both layers
- 2×: at the robot's full reach for left #%, right #% of the episode
- 2×: the area score
- 1×: progress stalled over the last # strokes
- 1×: a grip pulled near its limit
- 1×: no per-stroke data

**Best episode**: 20261104-024514-case_on-s0 (0.0 → best 0.917)

## Bot log (tail)

```
[ 157.6s inside 0.00 on_bed 1.00] left got nothing at [0.499 5.59  0.052], wanted hem: again
[ 158.2s inside 0.00 on_bed 1.00] could not pinch the opening's top layer
[ 163.8s inside 0.00 on_bed 1.00] stroke 11: mouth  0, push pillow, reach, inside 0.00 area 0.0
[ 167.8s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 173.3s inside 0.00 on_bed 1.00] left got nothing at [0.504 5.609 0.052], wanted hem: again
[ 176.2s inside 0.00 on_bed 1.00] left got nothing at [0.501 5.589 0.052], wanted hem: again
[ 176.8s inside 0.00 on_bed 1.00] could not pinch the opening's top layer
[ 182.7s inside 0.00 on_bed 1.00] stroke 12: mouth  0, push pillow, reach, inside 0.00 area 0.0
[ 186.7s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 188.7s inside 0.00 on_bed 1.00] done: not yet
[ 188.7s inside 0.00 on_bed 1.00] saved 20261104-024957-case_on-s2
BATCH DONE
```
