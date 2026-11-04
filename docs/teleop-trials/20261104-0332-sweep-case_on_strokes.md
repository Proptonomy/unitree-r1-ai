# Sweep 20261104-0332: case_on (case_on_strokes)

- code: `483f3db Pillow scenes: the robot side-steps along the bed; the whole swap succeeds locally in one episode (57 s)`
- episodes per variant: 2
- tries: carry height / tilt / mouth across start seeds (1 thread per server)

| variant | settings | success | inside end (best) per episode | area end (best) | at reach L/R |
|---|---|---|---|---|---|
| v0 | strokes=12 carry_h=0.05 carry_tilt=4 | 1/2 | 0.833 (0.917), 0.917 (1.0) | 0.833 (0.917), 0.917 (0.95) | 0%/5%, 0%/6% |
| v1 | strokes=12 carry_h=0.06 carry_tilt=3 mouth=0.12 mouth0=0.12 | 1/2 | 0.0 (0.917), 1.0 (1.0) | 0.0 (0.417), 1.0 (1.0) | 31%/26%, 0%/6% |
| v2 | strokes=12 carry_h=0.06 carry_tilt=0 mouth=0.12 mouth0=0.12 | 1/2 | 0.917 (0.917), 0.0 (0.583) | 0.917 (0.917), 0.0 (0.25) | 0%/4%, 28%/41% |
| v3 | strokes=12 carry_h=0.08 carry_tilt=4 mouth=0.14 mouth0=0.14 | 1/2 | 0.917 (0.917), 0.0 (0.917) | 0.917 (0.917), 0.0 (0.35) | 0%/3%, 60%/22% |

## v0: strokes=12 carry_h=0.05 carry_tilt=4

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-033340-case_on-s0 | case_on | bot | 62.6 | 0.0 → 0.833 (0.917) | 0.0 → 0.833 (0.917) | 0% / 5% | 1.0 | 1.2 | 4 | ✗ |
| 20261104-033629-case_on-s2 | case_on | bot | 72.4 | 0.0 → 0.917 (1.0) | 0.0 → 0.917 (0.95) | 0% / 6% | 1.0 | 1.18 | 4 | ✓ |

## 20261104-033340-case_on-s0

**What happened**

**What went well**
- real progress: the case moved 92% of the way (0.00 → best 0.92)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (56 N of 60): pull slower or with a second hand

- left: 2.1-12.4 s hem (6 pts, release); 15.4-24.3 s hem (6 pts, release); 27.4-36.2 s hem (6 pts, release); 39.2-48.0 s hem (6 pts, release); 51.1-58.8 s hem (6 pts, release)
- right: 6.4-10.2 s pillow (1 pts, release); 18.3-22.1 s pillow (1 pts, release); 30.2-34.0 s pillow (1 pts, release); 42.0-45.8 s pillow (1 pts, release); 53.9-56.6 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 12.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.05, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 4.0}:
  - 0.0 s: episode 1: case_on (case_on_strokes)
  - 10.17 s: stroke 1: mouth hem 6, push pillow, done, depth 0.048 m, inside 0.25 area 0.183
  - 22.03 s: stroke 2: mouth hem 6, push pillow, done, depth 0.085 m, inside 0.33 area 0.3
  - 33.9 s: stroke 3: mouth hem 6, push pillow, done, depth 0.189 m, inside 0.50 area 0.467
  - 45.77 s: stroke 4: mouth hem 6, push pillow, done, depth 0.266 m, inside 0.67 area 0.667
  - 56.57 s: stroke 5: mouth hem 6, push pillow, done, depth 0.352 m, inside 0.92 area 0.85
  - 62.57 s: done: not yet

## 20261104-033629-case_on-s2

**What happened**
- success at 65.533 s

**What went well**
- reached the goal at 65.533 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #6 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (63 N of 60): pull slower or with a second hand

- left: 2.2-12.6 s hem (6 pts, release); 15.6-24.4 s hem (6 pts, release); 27.5-35.2 s hem (6 pts, release); 38.2-45.9 s hem (6 pts, release); 49.0-57.8 s hem (6 pts, release); 60.9-68.6 s hem (6 pts, release)
- right: 6.6-10.4 s pillow (1 pts, release); 18.4-22.2 s pillow (1 pts, release); 30.3-33.0 s pillow (1 pts, release); 41.0-43.7 s pillow (1 pts, release); 51.8-55.6 s pillow (1 pts, release); 63.7-66.4 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 12.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.05, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 4.0}:
  - 0.0 s: episode 2: case_on (case_on_strokes)
  - 10.3 s: stroke 1: mouth hem 6, push pillow, done, depth 0.025 m, inside 0.17 area 0.167
  - 22.17 s: stroke 2: mouth hem 6, push pillow, done, depth 0.085 m, inside 0.33 area 0.317
  - 32.93 s: stroke 3: mouth hem 6, push pillow, done, depth 0.129 m, inside 0.42 area 0.417
  - 43.67 s: stroke 4: mouth hem 6, push pillow, done, depth 0.199 m, inside 0.58 area 0.55
  - 55.53 s: stroke 5: mouth hem 6, push pillow, done, depth 0.291 m, inside 0.75 area 0.733
  - 66.33 s: stroke 6: mouth hem 6, push pillow, done, depth 0.390 m, inside 1.00 area 0.933
  - 72.33 s: done: SUCCESS

## Across episodes

- 1/2 succeeded

**Top improvements for the next version**
- 2×: the opening hold took both layers
- 2×: a grip pulled near its limit

**Best episode**: 20261104-033629-case_on-s2 (0.0 → best 1.0)

Bot log (tail):

```
[  45.8s inside 0.67 on_bed 1.00] stroke 4: mouth hem 6, push pillow, done, depth 0.266 m, inside 0.67 area 0.667
[  56.6s inside 0.92 on_bed 1.00] stroke 5: mouth hem 6, push pillow, done, depth 0.352 m, inside 0.92 area 0.85
[  62.6s inside 0.83 on_bed 1.00] done: not yet
[   0.0s inside 0.00 on_bed 1.00] saved 20261104-033340-case_on-s0
[   0.0s inside 0.00 on_bed 1.00] episode 2: case_on (case_on_strokes)
[  10.3s inside 0.17 on_bed 1.00] stroke 1: mouth hem 6, push pillow, done, depth 0.025 m, inside 0.17 area 0.167
[  22.2s inside 0.33 on_bed 1.00] stroke 2: mouth hem 6, push pillow, done, depth 0.085 m, inside 0.33 area 0.317
[  32.9s inside 0.42 on_bed 1.00] stroke 3: mouth hem 6, push pillow, done, depth 0.129 m, inside 0.42 area 0.417
[  43.7s inside 0.58 on_bed 1.00] stroke 4: mouth hem 6, push pillow, done, depth 0.199 m, inside 0.58 area 0.55
[  55.5s inside 0.75 on_bed 1.00] stroke 5: mouth hem 6, push pillow, done, depth 0.291 m, inside 0.75 area 0.733
[  66.3s inside 1.00 on_bed 1.00] stroke 6: mouth hem 6, push pillow, done, depth 0.390 m, inside 1.00 area 0.933
[  72.3s inside 0.92 on_bed 1.00] done: SUCCESS
[   0.0s inside 0.00 on_bed 1.00] saved 20261104-033629-case_on-s2
BATCH DONE
```

## v1: strokes=12 carry_h=0.06 carry_tilt=3 mouth=0.12 mouth0=0.12

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-033340-case_on-s0 | case_on | bot | 166.0 | 0.0 → 0.0 (0.917) | 0.0 → 0.0 (0.417) | 31% / 26% | 1.0 | 1.28 | 3 | ✗ |
| 20261104-033851-case_on-s2 | case_on | bot | 73.6 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 6% | 1.0 | 1.46 | 4 | ✓ |

## 20261104-033340-case_on-s0

**What happened**

**What went well**
- real progress: the case moved 92% of the way (0.00 → best 0.92)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.083

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (60 N of 60): pull slower or with a second hand
- at the robot's full reach for left 31%, right 26% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.42) disagrees with the slice score (0.92): the case is on askew; pull it straight, both sides

- left: 2.1-12.4 s hem (6 pts, release); 15.4-23.3 s hem (6 pts, release); 26.4-34.2 s hem (6 pts, release); 37.3-46.2 s hem (6 pts, release); 49.2-57.1 s hem (6 pts, release); 60.3-69.3 s hem (6 pts, release); 72.3-81.3 s hem (6 pts, release); 84.5-92.3 s hem (6 pts, release); 95.7-103.5 s hem (6 pts, release)
- right: 6.4-10.2 s pillow (1 pts, release); 18.4-21.1 s pillow (1 pts, release); 29.3-32.0 s pillow (1 pts, release); 40.2-44.0 s pillow (1 pts, release); 52.2-54.9 s pillow (1 pts, release); 63.3-67.1 s pillow (1 pts, release); 75.3-79.1 s pillow (1 pts, release); 87.4-90.1 s pillow (1 pts, release); 98.6-101.3 s pillow (1 pts, release); 120.2-123.0 s pillow (1 pts, release); 138.7-141.4 s pillow (1 pts, release); 157.2-160.0 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 12.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.12, 'mouth0': 0.12, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.06, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 3.0}:
  - 0.0 s: episode 1: case_on (case_on_strokes)
  - 10.17 s: stroke 1: mouth hem 6, push pillow, done, depth 0.054 m, inside 0.25 area 0.183
  - 21.03 s: stroke 2: mouth hem 6, push pillow, done, depth 0.081 m, inside 0.33 area 0.3
  - 31.97 s: stroke 3: mouth hem 6, push pillow, done, depth 0.099 m, inside 0.50 area 0.35
  - 43.9 s: stroke 4: mouth hem 6, push pillow, done, depth 0.119 m, inside 0.58 area 0.35
  - 54.83 s: stroke 5: mouth hem 6, push pillow, done, depth 0.119 m, inside 0.67 area 0.417
  - 67.03 s: stroke 6: mouth hem 6, push pillow, done, depth 0.124 m, inside 0.75 area 0.383
  - 79.03 s: stroke 7: mouth hem 6, push pillow, done, depth 0.112 m, inside 0.83 area 0.4
  - 90.07 s: stroke 8: mouth hem 6, push pillow, reach, depth 0.093 m, inside 0.75 area 0.3
  - 101.23 s: stroke 9: mouth hem 6, push pillow, reach, depth 0.062 m, inside 0.83 area 0.167
  - 113.43 s: left got nothing at [0.555 5.722 0.055], wanted hem: again
  - 116.37 s: left got nothing at [0.551 5.703 0.055], wanted hem: again
  - 116.97 s: could not pinch the opening's top layer
  - 122.97 s: stroke 10: mouth  0, push pillow, reach, depth 0.672 m, inside 0.00 area 0.0

## 20261104-033851-case_on-s2

**What happened**
- success at 66.067 s

**What went well**
- reached the goal at 66.067 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.17); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (62 N of 60): pull slower or with a second hand

- left: 2.2-12.6 s hem (6 pts, release); 15.6-23.4 s hem (6 pts, release); 26.5-35.3 s hem (6 pts, release); 38.4-47.2 s hem (6 pts, release); 50.2-59.0 s hem (6 pts, release); 62.1-69.8 s hem (6 pts, release)
- right: 6.6-10.4 s pillow (1 pts, release); 18.5-21.2 s pillow (1 pts, release); 29.3-33.1 s pillow (1 pts, release); 41.2-45.0 s pillow (1 pts, release); 53.0-56.8 s pillow (1 pts, release); 64.9-67.6 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 12.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.12, 'mouth0': 0.12, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.06, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 3.0}:
  - 0.0 s: episode 2: case_on (case_on_strokes)
  - 10.3 s: stroke 1: mouth hem 6, push pillow, done, depth 0.031 m, inside 0.17 area 0.167
  - 21.17 s: stroke 2: mouth hem 6, push pillow, done, depth 0.110 m, inside 0.33 area 0.3
  - 33.03 s: stroke 3: mouth hem 6, push pillow, done, depth 0.187 m, inside 0.50 area 0.45
  - 44.9 s: stroke 4: mouth hem 6, push pillow, done, depth 0.260 m, inside 0.67 area 0.633
  - 56.77 s: stroke 5: mouth hem 6, push pillow, done, depth 0.339 m, inside 0.83 area 0.833
  - 67.57 s: stroke 6: mouth hem 6, push pillow, done, depth 0.442 m, inside 1.00 area 1.0
  - 73.57 s: done: SUCCESS

## Across episodes

- 1/2 succeeded

**Top improvements for the next version**
- 2×: the opening hold took both layers
- 2×: a grip pulled near its limit
- 1×: at the robot's full reach for left #%, right #% of the episode
- 1×: the area score

**Best episode**: 20261104-033851-case_on-s2 (0.0 → best 1.0)

Bot log (tail):

```
[ 160.0s inside 0.00 on_bed 1.00] stroke 12: mouth  0, push pillow, reach, depth 0.750 m, inside 0.00 area 0.0
[ 164.0s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 166.0s inside 0.00 on_bed 1.00] done: not yet
[ 166.0s inside 0.00 on_bed 1.00] saved 20261104-033340-case_on-s0
[   0.0s inside 0.00 on_bed 1.00] episode 2: case_on (case_on_strokes)
[  10.3s inside 0.17 on_bed 1.00] stroke 1: mouth hem 6, push pillow, done, depth 0.031 m, inside 0.17 area 0.167
[  21.2s inside 0.33 on_bed 1.00] stroke 2: mouth hem 6, push pillow, done, depth 0.110 m, inside 0.33 area 0.3
[  33.0s inside 0.50 on_bed 1.00] stroke 3: mouth hem 6, push pillow, done, depth 0.187 m, inside 0.50 area 0.45
[  44.9s inside 0.67 on_bed 1.00] stroke 4: mouth hem 6, push pillow, done, depth 0.260 m, inside 0.67 area 0.633
[  56.8s inside 0.83 on_bed 1.00] stroke 5: mouth hem 6, push pillow, done, depth 0.339 m, inside 0.83 area 0.833
[  67.6s inside 1.00 on_bed 1.00] stroke 6: mouth hem 6, push pillow, done, depth 0.442 m, inside 1.00 area 1.0
[  73.6s inside 1.00 on_bed 1.00] done: SUCCESS
[   0.0s inside 0.00 on_bed 1.00] saved 20261104-033851-case_on-s2
BATCH DONE
```

## v2: strokes=12 carry_h=0.06 carry_tilt=0 mouth=0.12 mouth0=0.12

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-033340-case_on-s0 | case_on | bot | 84.3 | 0.0 → 0.917 (0.917) | 0.0 → 0.917 (0.917) | 0% / 4% | 1.0 | 1.47 | 4 | ✓ |
| 20261104-033730-case_on-s2 | case_on | bot | 191.1 | 0.0 → 0.0 (0.583) | 0.0 → 0.0 (0.25) | 28% / 41% | 0.0 | 1.91 | 3 | ✗ |

## 20261104-033340-case_on-s0

**What happened**
- success at 77.5 s

**What went well**
- reached the goal at 77.5 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.166

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (63 N of 60): pull slower or with a second hand

- left: 2.1-12.4 s hem (6 pts, release); 15.4-23.2 s hem (6 pts, release); 26.2-35.0 s hem (6 pts, release); 38.2-46.0 s hem (6 pts, release); 49.0-57.9 s hem (6 pts, release); 61.0-69.8 s hem (6 pts, release); 72.8-80.6 s hem (6 pts, release)
- right: 6.4-10.2 s pillow (1 pts, release); 18.3-21.0 s pillow (1 pts, release); 29.0-32.8 s pillow (1 pts, release); 41.0-43.8 s pillow (1 pts, release); 51.9-55.7 s pillow (1 pts, release); 63.8-67.6 s pillow (1 pts, release); 75.6-78.4 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 12.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.12, 'mouth0': 0.12, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.06, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 0.0}:
  - 0.0 s: episode 1: case_on (case_on_strokes)
  - 10.17 s: stroke 1: mouth hem 6, push pillow, done, depth 0.040 m, inside 0.25 area 0.183
  - 20.97 s: stroke 2: mouth hem 6, push pillow, done, depth 0.060 m, inside 0.33 area 0.25
  - 32.77 s: stroke 3: mouth hem 6, push pillow, done, depth 0.082 m, inside 0.33 area 0.3
  - 43.7 s: stroke 4: mouth hem 6, push pillow, done, depth 0.094 m, inside 0.42 area 0.35
  - 55.63 s: stroke 5: mouth hem 6, push pillow, done, depth 0.219 m, inside 0.58 area 0.533
  - 67.5 s: stroke 6: mouth hem 6, push pillow, done, depth 0.298 m, inside 0.75 area 0.717
  - 78.3 s: stroke 7: mouth hem 6, push pillow, done, depth 0.388 m, inside 0.92 area 0.917
  - 84.3 s: done: SUCCESS

## 20261104-033730-case_on-s2

**What happened**
- the pillow partly left the bed (down to 0% on it)

**What went well**
- real progress: the case moved 58% of the way (0.00 → best 0.58)
- no grip slipped

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- the pillow left the bed: shorter pulls, or hold it nearer the bed's centre
- no per-stroke data: record the bot's events (bot.py --save) to see where it stalls
- at the robot's full reach for left 28%, right 41% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.25) disagrees with the slice score (0.58): the case is on askew; pull it straight, both sides

- left: 2.2-12.6 s hem (6 pts, release); 15.6-24.4 s hem (6 pts, release); 27.5-35.2 s hem (6 pts, release); 38.3-47.1 s hem (6 pts, release); 50.6-58.4 s hem (6 pts, release); 61.6-70.4 s hem (6 pts, release)
- right: 6.6-10.4 s pillow (1 pts, release); 18.4-22.2 s pillow (1 pts, release); 30.3-33.0 s pillow (1 pts, release); 41.1-44.9 s pillow (1 pts, release); 53.4-56.2 s pillow (1 pts, release); 64.4-68.2 s pillow (1 pts, release); 85.4-89.2 s pillow (1 pts, release); 104.9-107.6 s pillow (1 pts, release); 123.3-126.1 s pillow (1 pts, release); 141.9-144.7 s pillow (1 pts, release); 160.3-163.1 s pillow (1 pts, release)
- bot strategy None with None:

## Across episodes

- 1/2 succeeded
- 1×: the pillow partly left the bed

**Top improvements for the next version**
- 2×: the opening hold took both layers
- 1×: a grip pulled near its limit
- 1×: the pillow left the bed
- 1×: no per-stroke data
- 1×: at the robot's full reach for left #%, right #% of the episode
- 1×: the area score

**Best episode**: 20261104-033340-case_on-s0 (0.0 → best 0.917)

Bot log (tail):

```
[ 156.9s inside 0.00 on_bed 1.00] left got nothing at [0.659 5.851 0.043], wanted hem: again
[ 157.5s inside 0.00 on_bed 1.00] could not pinch the opening's top layer
[ 163.1s inside 0.00 on_bed 1.00] stroke 11: mouth  0, push pillow, reach, depth 0.369 m, inside 0.00 area 0.0
[ 167.1s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 172.4s inside 0.00 on_bed 0.00] left got nothing at [0.654 5.871 0.044], wanted hem: again
[ 175.3s inside 0.00 on_bed 0.00] left got nothing at [0.661 5.853 0.044], wanted hem: again
[ 175.9s inside 0.00 on_bed 0.00] could not pinch the opening's top layer
[ 179.4s inside 0.00 on_bed 0.00] right got nothing at [0.966 5.921 0.636], wanted pillow: again
[ 182.3s inside 0.00 on_bed 0.00] right got nothing at [0.976 5.893 0.636], wanted pillow: again
[ 185.1s inside 0.00 on_bed 0.00] stroke 12: mouth  0, push , reach, depth 0.492 m, inside 0.00 area 0.0
[ 189.1s inside 0.00 on_bed 0.00] pillow at the edge of reach
[ 191.1s inside 0.00 on_bed 0.00] done: not yet
[ 191.1s inside 0.00 on_bed 0.00] saved 20261104-033730-case_on-s2
BATCH DONE
```

## v3: strokes=12 carry_h=0.08 carry_tilt=4 mouth=0.14 mouth0=0.14

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-033340-case_on-s0 | case_on | bot | 72.3 | 0.0 → 0.917 (0.917) | 0.0 → 0.917 (0.917) | 0% / 3% | 1.0 | 1.15 | 4 | ✓ |
| 20261104-033641-case_on-s2 | case_on | bot | 189.7 | 0.0 → 0.0 (0.917) | 0.0 → 0.0 (0.35) | 60% / 22% | 1.0 | 1.45 | 3 | ✗ |

## 20261104-033340-case_on-s0

**What happened**
- success at 65.6 s

**What went well**
- reached the goal at 65.6 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (60 N of 60): pull slower or with a second hand

- left: 2.1-12.4 s hem (6 pts, release); 15.5-23.3 s hem (6 pts, release); 26.4-34.1 s hem (6 pts, release); 37.2-44.9 s hem (6 pts, release); 47.9-56.7 s hem (6 pts, release); 59.7-68.5 s hem (6 pts, release)
- right: 6.4-10.2 s pillow (1 pts, release); 18.4-21.1 s pillow (1 pts, release); 29.2-31.9 s pillow (1 pts, release); 40.0-42.7 s pillow (1 pts, release); 50.7-54.5 s pillow (1 pts, release); 62.5-66.3 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 12.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.14, 'mouth0': 0.14, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 4.0}:
  - 0.0 s: episode 1: case_on (case_on_strokes)
  - 10.17 s: stroke 1: mouth hem 6, push pillow, done, depth 0.062 m, inside 0.25 area 0.2
  - 21.03 s: stroke 2: mouth hem 6, push pillow, done, depth 0.087 m, inside 0.33 area 0.3
  - 31.83 s: stroke 3: mouth hem 6, push pillow, done, depth 0.112 m, inside 0.50 area 0.4
  - 42.63 s: stroke 4: mouth hem 6, push pillow, done, depth 0.197 m, inside 0.58 area 0.55
  - 54.43 s: stroke 5: mouth hem 6, push pillow, done, depth 0.290 m, inside 0.75 area 0.7
  - 66.23 s: stroke 6: mouth hem 6, push pillow, done, depth 0.354 m, inside 0.92 area 0.867
  - 72.23 s: done: SUCCESS

## 20261104-033641-case_on-s2

**What happened**

**What went well**
- real progress: the case moved 92% of the way (0.00 → best 0.92)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (57 N of 60): pull slower or with a second hand
- no per-stroke data: record the bot's events (bot.py --save) to see where it stalls
- at the robot's full reach for left 60%, right 22% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.35) disagrees with the slice score (0.92): the case is on askew; pull it straight, both sides

- left: 2.2-12.6 s hem (6 pts, release); 15.6-24.5 s hem (6 pts, release); 27.5-36.4 s hem (6 pts, release); 39.4-48.3 s hem (6 pts, release); 51.3-60.2 s hem (6 pts, release); 63.3-71.4 s hem (6 pts, release)
- right: 6.6-10.4 s pillow (1 pts, release); 18.5-22.3 s pillow (1 pts, release); 30.4-34.2 s pillow (1 pts, release); 42.3-46.1 s pillow (1 pts, release); 54.2-58.0 s pillow (1 pts, release); 66.5-69.2 s pillow (1 pts, release); 89.7-92.4 s pillow (1 pts, release); 107.9-110.7 s pillow (1 pts, release); 126.1-128.9 s pillow (1 pts, release); 144.4-147.2 s pillow (1 pts, release); 162.7-165.4 s pillow (1 pts, release); 180.9-183.7 s pillow (1 pts, release)
- bot strategy None with None:

## Across episodes

- 1/2 succeeded

**Top improvements for the next version**
- 2×: the opening hold took both layers
- 2×: a grip pulled near its limit
- 1×: no per-stroke data
- 1×: at the robot's full reach for left #%, right #% of the episode
- 1×: the area score

**Best episode**: 20261104-033340-case_on-s0 (0.0 → best 0.917)

Bot log (tail):

```
[ 151.1s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 156.3s inside 0.00 on_bed 1.00] left got nothing at [0.266 5.864 0.078], wanted hem: again
[ 159.2s inside 0.00 on_bed 1.00] left got nothing at [0.249 5.853 0.078], wanted hem: again
[ 159.8s inside 0.00 on_bed 1.00] could not pinch the opening's top layer
[ 165.3s inside 0.00 on_bed 1.00] stroke 11: mouth  0, push pillow, reach, depth 1.155 m, inside 0.00 area 0.0
[ 169.3s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 174.5s inside 0.00 on_bed 1.00] left got nothing at [0.265 5.864 0.078], wanted hem: again
[ 177.4s inside 0.00 on_bed 1.00] left got nothing at [0.248 5.854 0.078], wanted hem: again
[ 178.0s inside 0.00 on_bed 1.00] could not pinch the opening's top layer
[ 183.7s inside 0.00 on_bed 1.00] stroke 12: mouth  0, push pillow, reach, depth 1.189 m, inside 0.00 area 0.0
[ 187.7s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 189.7s inside 0.00 on_bed 1.00] done: not yet
[ 189.7s inside 0.00 on_bed 1.00] saved 20261104-033641-case_on-s2
BATCH DONE
```
