# Trial batch 20261103-1939: case_on_started

- code: `735637e trials.py: fix the putting-on check (a bad replace left a syntax error)`
- settings: defaults
- episodes: 4 (asked 4)
- tries: stuffing with a re-grip (teleop's winning stroke on the started case)

## Episodes

| episode | task | who | s | inside start → end (best) | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|
| 20261103-193000-case_on_started-s0 | case_on_started | bot | 86.6 | 0.417 → 0.917 (1.0) | 1.0 | 1.19 | 4 | ✓ |
| 20261103-193129-case_on_started-s2 | case_on_started | bot | 143.1 | 0.417 → 0.75 (0.833) | 1.0 | 1.19 | 3 | ✗ |
| 20261103-193355-case_on_started-s4 | case_on_started | bot | 137.4 | 0.417 → 0.0 (1.0) | 1.0 | 1.0 | 4 | ✗ |
| 20261103-193615-case_on_started-s6 | case_on_started | bot | 141.8 | 0.417 → 0.667 (0.917) | 1.0 | 1.09 | 4 | ✗ |

## 20261103-193000-case_on_started-s0

**What happened**
- success at 53.967 s

**What went well**
- reached the goal at 53.967 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.083

**Improve next version**
- a grip pulled near its limit (59 N of 60): pull slower or with a second hand

- left: 5.7-15.5 s hem (4 pts, release); 19.8-28.6 s hem (4 pts, release); 33.7-42.6 s hem (6 pts, release); 47.8-56.3 s hem (6 pts, release); 61.8-70.1 s hem (6 pts, release); 75.7-84.1 s hem (6 pts, release)
- right: 10.7-14.3 s pillow (1 pts, release); 23.8-27.4 s pillow (1 pts, release); 37.8-41.4 s pillow (1 pts, release); 51.5-55.1 s pillow (1 pts, release); 65.3-68.9 s pillow (1 pts, release); 79.3-82.9 s pillow (1 pts, release)
- bot strategy case_on_started with {'mouth': 0.25, 'push': 0.3, 'draw': 0.15, 'tilt': 3.0, 'strokes': 10, 'in_from_end': 0.06, 'off_centre': 0.08}:
  - 0.0 s: episode 1: case_on_started
  - 14.23 s: stroke 1: left hem 4, right pillow, left 31.5 N
  - 27.33 s: stroke 2: left hem 4, right pillow, left 24.9 N
  - 41.33 s: stroke 3: left hem 6, right pillow, left 35.0 N
  - 55.0 s: stroke 4: left hem 6, right pillow, left 34.5 N
  - 68.83 s: stroke 5: left hem 6, right pillow, left 34.0 N
  - 82.83 s: stroke 6: left hem 6, right pillow, left 35.9 N
  - 86.53 s: done: SUCCESS

## 20261103-193129-case_on_started-s2

**What happened**

**What went well**
- real progress: the case moved 42% of the way (0.42 → best 0.83)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.000

**Improve next version**
- a grip pulled near its limit (67 N of 60): pull slower or with a second hand
- progress stalled over the last 4 strokes (+0.000 each): change the stroke (side, length, re-grip point) rather than repeat it

- left: 5.5-15.2 s hem (4 pts, release); 19.5-28.3 s hem (4 pts, release); 33.4-42.4 s hem (5 pts, release); 47.2-55.5 s hem (5 pts, release); 60.7-69.4 s hem (4 pts, release); 74.6-83.4 s hem (5 pts, release); 88.7-97.4 s hem (4 pts, release); 103.1-111.5 s hem (4 pts, release); 117.0-126.2 s hem (4 pts, release); 131.5-140.5 s hem (4 pts, release)
- right: 10.4-14.0 s pillow (1 pts, release); 23.5-27.1 s pillow (1 pts, release); 37.6-41.2 s pillow (1 pts, release); 50.7-54.3 s pillow (1 pts, release); 64.6-68.2 s pillow (1 pts, release); 78.6-82.2 s pillow (1 pts, release); 92.6-96.2 s pillow (1 pts, release); 106.8-110.3 s pillow (1 pts, release); 121.4-125.0 s pillow (1 pts, release); 135.7-139.3 s pillow (1 pts, release)
- bot strategy case_on_started with {'mouth': 0.25, 'push': 0.3, 'draw': 0.15, 'tilt': 3.0, 'strokes': 10, 'in_from_end': 0.06, 'off_centre': 0.08}:
  - 0.0 s: episode 2: case_on_started
  - 13.93 s: stroke 1: left hem 4, right pillow, left 32.0 N
  - 27.03 s: stroke 2: left hem 4, right pillow, left 23.4 N
  - 41.1 s: stroke 3: left hem 5, right pillow, left 32.3 N
  - 54.27 s: stroke 4: left hem 5, right pillow, left 36.4 N
  - 68.13 s: stroke 5: left hem 4, right pillow, left 38.9 N
  - 82.1 s: stroke 6: left hem 5, right pillow, left 38.6 N
  - 96.13 s: stroke 7: left hem 4, right pillow, left 28.7 N
  - 110.27 s: stroke 8: left hem 4, right pillow, left 38.0 N
  - 124.9 s: stroke 9: left hem 4, right pillow, left 38.1 N
  - 139.27 s: stroke 10: left hem 4, right pillow, left 29.3 N
  - 143.07 s: done: not yet

## 20261103-193355-case_on_started-s4

**What happened**

**What went well**
- real progress: the case moved 58% of the way (0.42 → best 1.00)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.000

**Improve next version**
- a grip pulled near its limit (76 N of 60): pull slower or with a second hand

- left: 5.8-15.5 s hem (4 pts, release); 19.7-28.5 s hem (4 pts, release); 33.6-42.5 s hem (6 pts, release); 48.0-56.6 s hem (6 pts, release); 62.8-71.0 s hem (6 pts, release); 76.9-85.4 s hem (5 pts, release); 89.9-98.5 s hem (5 pts, release); 115.2-123.6 s hem (3 pts, release)
- right: 10.7-14.3 s pillow (1 pts, release); 23.7-27.3 s pillow (1 pts, release); 37.7-41.3 s pillow (1 pts, release); 51.8-55.4 s pillow (1 pts, release); 66.2-69.8 s pillow (1 pts, release); 80.6-84.2 s pillow (1 pts, release); 93.8-97.3 s pillow (1 pts, release); 105.2-108.6 s pillow (1 pts, release); 118.9-122.5 s pillow (1 pts, release); 130.4-133.7 s pillow (1 pts, release)
- bot strategy case_on_started with {'mouth': 0.25, 'push': 0.3, 'draw': 0.15, 'tilt': 3.0, 'strokes': 10, 'in_from_end': 0.06, 'off_centre': 0.08}:
  - 0.0 s: episode 3: case_on_started
  - 14.27 s: stroke 1: left hem 4, right pillow, left 33.3 N
  - 27.27 s: stroke 2: left hem 4, right pillow, left 29.6 N
  - 41.23 s: stroke 3: left hem 6, right pillow, left 37.4 N
  - 55.33 s: stroke 4: left hem 6, right pillow, left 34.8 N
  - 69.77 s: stroke 5: left hem 6, right pillow, left 29.8 N
  - 84.1 s: stroke 6: left hem 5, right pillow, left 30.8 N
  - 97.27 s: stroke 7: left hem 5, right pillow, left 0.5 N
  - 108.53 s: stroke 8: left  0, right pillow, left 0.0 N
  - 122.4 s: stroke 9: left hem 3, right pillow, left 0.8 N
  - 133.67 s: stroke 10: left  0, right pillow, left 0.0 N
  - 137.33 s: done: not yet

## 20261103-193615-case_on_started-s6

**What happened**

**What went well**
- real progress: the case moved 50% of the way (0.42 → best 0.92)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.083

**Improve next version**
- a grip pulled near its limit (68 N of 60): pull slower or with a second hand
- progress stalled over the last 4 strokes (+0.000 each): change the stroke (side, length, re-grip point) rather than repeat it

- left: 5.6-15.3 s hem (4 pts, release); 19.5-28.3 s hem (4 pts, release); 33.1-42.1 s hem (5 pts, release); 47.5-56.0 s hem (4 pts, release); 61.5-70.1 s hem (4 pts, release); 75.8-84.6 s hem (4 pts, release); 89.6-98.5 s hem (3 pts, release); 103.9-113.0 s hem (4 pts, release); 117.6-126.3 s hem (4 pts, release); 130.8-139.4 s hem (4 pts, release)
- right: 10.5-14.1 s pillow (1 pts, release); 23.5-27.1 s pillow (1 pts, release); 37.3-40.9 s pillow (1 pts, release); 51.2-54.8 s pillow (1 pts, release); 65.3-68.9 s pillow (1 pts, release); 79.8-83.4 s pillow (1 pts, release); 93.7-97.3 s pillow (1 pts, release); 108.2-111.8 s pillow (1 pts, release); 121.5-125.1 s pillow (1 pts, release); 134.6-138.2 s pillow (1 pts, release)
- bot strategy case_on_started with {'mouth': 0.25, 'push': 0.3, 'draw': 0.15, 'tilt': 3.0, 'strokes': 10, 'in_from_end': 0.06, 'off_centre': 0.08}:
  - 0.0 s: episode 4: case_on_started
  - 14.07 s: stroke 1: left hem 4, right pillow, left 31.9 N
  - 27.07 s: stroke 2: left hem 4, right pillow, left 23.7 N
  - 40.87 s: stroke 3: left hem 5, right pillow, left 35.5 N
  - 54.7 s: stroke 4: left hem 4, right pillow, left 28.9 N
  - 68.8 s: stroke 5: left hem 4, right pillow, left 32.5 N
  - 83.3 s: stroke 6: left hem 4, right pillow, left 33.0 N
  - 97.2 s: stroke 7: left hem 3, right pillow, left 34.2 N
  - 111.77 s: stroke 8: left hem 4, right pillow, left 35.2 N
  - 125.07 s: stroke 9: left hem 4, right pillow, left 33.3 N
  - 138.1 s: stroke 10: left hem 4, right pillow, left 34.7 N
  - 141.73 s: done: not yet

## Across episodes

- 1/4 succeeded

**Top improvements for the next version**
- 4×: a grip pulled near its limit
- 2×: progress stalled over the last # strokes

**Best episode**: 20261103-193000-case_on_started-s0 (0.417 → best 1.0)

## Bot log (tail)

```
[  27.1s inside 0.75 on_bed 1.00] stroke 2: left hem 4, right pillow, left 23.7 N
[  40.9s inside 0.83 on_bed 1.00] stroke 3: left hem 5, right pillow, left 35.5 N
[  54.7s inside 0.92 on_bed 1.00] stroke 4: left hem 4, right pillow, left 28.9 N
[  68.8s inside 0.83 on_bed 1.00] stroke 5: left hem 4, right pillow, left 32.5 N
[  83.3s inside 0.92 on_bed 1.00] stroke 6: left hem 4, right pillow, left 33.0 N
[  97.2s inside 0.92 on_bed 1.00] stroke 7: left hem 3, right pillow, left 34.2 N
[ 111.8s inside 0.83 on_bed 1.00] stroke 8: left hem 4, right pillow, left 35.2 N
[ 125.1s inside 0.83 on_bed 1.00] stroke 9: left hem 4, right pillow, left 33.3 N
[ 138.1s inside 0.92 on_bed 1.00] stroke 10: left hem 4, right pillow, left 34.7 N
[ 141.7s inside 0.67 on_bed 1.00] done: not yet
[   0.0s inside 0.42 on_bed 1.00] saved 20261103-193615-case_on_started-s6
BATCH DONE
```
