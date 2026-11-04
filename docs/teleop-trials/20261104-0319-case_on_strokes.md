# Trial batch 20261104-0319: case_on (case_on_strokes)

- code: `eb2ac00 night log: link`
- settings: defaults
- episodes: 4 (asked 4)
- tries: v5 defaults: pillow carried level 5 cm, mouth 10 cm, no draw, depth-driven (local: 9 strokes, inside/area 0.92)

## Episodes

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-025936-case_on-s4 | case_on | bot | 244.9 | 0.0 → 0.0 (0.5) | 0.0 → 0.0 (0.2) | 70% / 60% | 1.0 | 1.03 | 3 | ✗ |
| 20261104-030511-case_on-s6 | case_on | bot | 206.9 | 0.0 → 0.167 (0.417) | 0.0 → 0.1 (0.283) | 60% / 55% | 1.0 | 1.36 | 3 | ✗ |
| 20261104-031029-case_on-s8 | case_on | bot | 59.8 | 0.0 → 1.0 (1.0) | 0.0 → 0.95 (0.967) | 0% / 0% | 1.0 | 1.45 | 4 | ✓ |
| 20261104-031247-case_on-s10 | case_on | bot | 242.6 | 0.0 → 0.0 (0.833) | 0.0 → 0.0 (0.217) | 55% / 56% | 1.0 | 1.46 | 3 | ✗ |

## 20261104-025936-case_on-s4

**What happened**

**What went well**
- real progress: the case moved 50% of the way (0.00 → best 0.50)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (74 N of 60): pull slower or with a second hand
- no per-stroke data: record the bot's events (bot.py --save) to see where it stalls
- at the robot's full reach for left 70%, right 60% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.20) disagrees with the slice score (0.50): the case is on askew; pull it straight, both sides

- left: 2.2-11.6 s hem (6 pts, release); 14.6-23.5 s hem (6 pts, release); 26.5-35.3 s hem (6 pts, release); 38.5-47.3 s hem (6 pts, release); 50.5-58.2 s hem (6 pts, release); 61.6-69.3 s hem (6 pts, release); 72.7-80.5 s hem (6 pts, release); 83.7-91.4 s hem (6 pts, release)
- right: 6.6-9.4 s pillow (1 pts, release); 17.5-21.3 s pillow (1 pts, release); 29.3-33.1 s pillow (1 pts, release); 41.3-45.1 s pillow (1 pts, release); 53.3-56.0 s pillow (1 pts, release); 64.4-67.1 s pillow (1 pts, release); 75.5-78.3 s pillow (1 pts, release); 86.5-89.2 s pillow (1 pts, release); 102.2-105.0 s pillow (1 pts, release); 122.1-124.8 s pillow (1 pts, release); 140.5-143.3 s pillow (1 pts, release); 158.8-161.5 s pillow (1 pts, release); 177.3-180.1 s pillow (1 pts, release); 195.7-198.5 s pillow (1 pts, release); 214.1-216.9 s pillow (1 pts, release)
- bot strategy None with None:

## 20261104-030511-case_on-s6

**What happened**

**What went well**
- real progress: the case moved 42% of the way (0.00 → best 0.42)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (71 N of 60): pull slower or with a second hand
- no per-stroke data: record the bot's events (bot.py --save) to see where it stalls
- at the robot's full reach for left 60%, right 55% of the episode: work nearer the body (bring the pillow or case closer first)

- left: 2.2-11.6 s hem (6 pts, release); 14.6-22.5 s hem (6 pts, release); 25.5-34.3 s hem (6 pts, release); 37.5-45.2 s hem (6 pts, release); 48.4-57.2 s hem (6 pts, release); 60.6-68.4 s hem (6 pts, release); 71.6-79.3 s hem (6 pts, release); 82.6-90.4 s hem (6 pts, release); 93.4-101.1 s hem (6 pts, release); 104.2-112.1 s hem (6 pts, release)
- right: 6.7-9.4 s pillow (1 pts, release); 17.6-20.3 s pillow (1 pts, release); 28.3-32.1 s pillow (1 pts, release); 40.3-43.0 s pillow (1 pts, release); 51.2-55.0 s pillow (1 pts, release); 63.4-66.2 s pillow (1 pts, release); 74.4-77.1 s pillow (1 pts, release); 85.4-88.2 s pillow (1 pts, release); 96.2-98.9 s pillow (1 pts, release); 107.2-109.9 s pillow (1 pts, release); 122.4-125.1 s pillow (1 pts, release); 137.9-140.7 s pillow (1 pts, release); 152.9-155.7 s pillow (1 pts, release); 168.1-170.9 s pillow (1 pts, release); 183.1-185.9 s pillow (1 pts, release); 198.1-200.9 s pillow (1 pts, release)
- bot strategy None with None:

## 20261104-031029-case_on-s8

**What happened**
- success at 52.9 s

**What went well**
- reached the goal at 52.9 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it

- left: 1.8-10.7 s hem (6 pts, release); 13.8-21.5 s hem (6 pts, release); 24.6-33.4 s hem (6 pts, release); 36.4-45.2 s hem (6 pts, release); 48.3-56.0 s hem (6 pts, release)
- right: 5.8-8.5 s pillow (1 pts, release); 16.6-19.3 s pillow (1 pts, release); 27.4-31.2 s pillow (1 pts, release); 39.2-43.0 s pillow (1 pts, release); 51.1-53.8 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 16, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.05, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13}:
  - 0.0 s: episode 3: case_on (case_on_strokes)
  - 8.43 s: stroke 1: mouth hem 6, push pillow, done, depth 0.079 m, inside 0.25 area 0.25
  - 19.23 s: stroke 2: mouth hem 6, push pillow, done, depth 0.155 m, inside 0.42 area 0.417
  - 31.1 s: stroke 3: mouth hem 6, push pillow, done, depth 0.232 m, inside 0.58 area 0.583
  - 42.97 s: stroke 4: mouth hem 6, push pillow, done, depth 0.305 m, inside 0.75 area 0.75
  - 53.77 s: stroke 5: mouth hem 6, push pillow, done, depth 0.397 m, inside 1.00 area 0.95
  - 59.77 s: done: SUCCESS

## 20261104-031247-case_on-s10

**What happened**

**What went well**
- real progress: the case moved 83% of the way (0.00 → best 0.83)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (74 N of 60): pull slower or with a second hand
- no per-stroke data: record the bot's events (bot.py --save) to see where it stalls
- at the robot's full reach for left 55%, right 56% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.22) disagrees with the slice score (0.83): the case is on askew; pull it straight, both sides

- left: 2.4-12.0 s hem (6 pts, release); 15.0-23.0 s hem (6 pts, release); 26.0-33.9 s hem (6 pts, release); 36.9-45.8 s hem (6 pts, release); 48.9-56.6 s hem (6 pts, release); 59.9-67.6 s hem (6 pts, release); 70.7-79.5 s hem (6 pts, release); 82.7-90.4 s hem (6 pts, release)
- right: 7.0-9.8 s pillow (1 pts, release); 18.1-20.8 s pillow (1 pts, release); 29.0-31.7 s pillow (1 pts, release); 39.8-43.6 s pillow (1 pts, release); 51.7-54.4 s pillow (1 pts, release); 62.7-65.4 s pillow (1 pts, release); 73.5-77.3 s pillow (1 pts, release); 85.5-88.2 s pillow (1 pts, release); 100.7-103.5 s pillow (1 pts, release); 123.3-126.1 s pillow (1 pts, release); 141.7-144.5 s pillow (1 pts, release); 160.0-162.8 s pillow (1 pts, release); 178.5-181.3 s pillow (1 pts, release); 196.9-199.6 s pillow (1 pts, release); 215.5-218.3 s pillow (1 pts, release); 233.9-236.7 s pillow (1 pts, release)
- bot strategy None with None:

## Across episodes

- 1/4 succeeded

**Top improvements for the next version**
- 4×: the opening hold took both layers
- 3×: a grip pulled near its limit
- 3×: no per-stroke data
- 3×: at the robot's full reach for left #%, right #% of the episode
- 2×: the area score

**Best episode**: 20261104-031029-case_on-s8 (0.0 → best 1.0)

## Bot log (tail)

```
[ 211.7s inside 0.00 on_bed 1.00] left got nothing at [0.338 5.867 0.059], wanted hem: again
[ 212.3s inside 0.00 on_bed 1.00] could not pinch the opening's top layer
[ 218.2s inside 0.00 on_bed 1.00] stroke 15: mouth  0, push pillow, reach, depth 1.037 m, inside 0.00 area 0.0
[ 222.2s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 227.5s inside 0.00 on_bed 1.00] left got nothing at [0.353 5.88  0.059], wanted hem: again
[ 230.4s inside 0.00 on_bed 1.00] left got nothing at [0.338 5.866 0.059], wanted hem: again
[ 231.0s inside 0.00 on_bed 1.00] could not pinch the opening's top layer
[ 236.6s inside 0.00 on_bed 1.00] stroke 16: mouth  0, push pillow, reach, depth 1.060 m, inside 0.00 area 0.0
[ 240.6s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 242.6s inside 0.00 on_bed 1.00] done: not yet
[ 242.6s inside 0.00 on_bed 1.00] saved 20261104-031247-case_on-s10
BATCH DONE
```
