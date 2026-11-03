# Trial batch 20261103-1950: case_on_started

> **Correction (2026-11-04): the 3/4 is a scoring artefact.** `bags.enclosed` counts a slice along the pillow as
> enclosed when the case has *any* point above and below it, anywhere across the width. Replaying s14
> (`?replay=20261103-194743-case_on_started-s14`) shows the case pulled sideways: 6 cm of the pillow's width and a
> 2 cm strip at one end bare, while the score reads 100 %. On a stricter area measure (5 x 12 cells over the
> pillow, each needing case above and below), the end states are s8 0.42, s10 0.70, s12 0.18, s14 0.72 (start 0.37).
> No episode is fully covered, and the "failed" s10 ends among the best.

- code: `7349773 Teleop bot: case_on_started lays the opening down before letting go and stops once the case is on`
- settings: defaults
- episodes: 4 (asked 4)
- tries: v2: lay the opening down (0.14 m over the mattress) before letting go; stop once >= 0.9

## Episodes

| episode | task | who | s | inside start → end (best) | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|
| 20261103-194042-case_on_started-s8 | case_on_started | bot | 119.3 | 0.417 → 0.917 (1.0) | 1.0 | 1.02 | 4 | ✓ |
| 20261103-194244-case_on_started-s10 | case_on_started | bot | 171.6 | 0.417 → 0.833 (1.0) | 1.0 | 1.17 | 4 | ✗ |
| 20261103-194539-case_on_started-s12 | case_on_started | bot | 121.3 | 0.417 → 0.917 (1.0) | 1.0 | 0.92 | 4 | ✓ |
| 20261103-194743-case_on_started-s14 | case_on_started | bot | 86.5 | 0.417 → 1.0 (1.0) | 1.0 | 1.03 | 4 | ✓ |

## 20261103-194042-case_on_started-s8

**What happened**
- success at 95.7 s

**What went well**
- reached the goal at 95.7 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.083

**Improve next version**
- a grip pulled near its limit (66 N of 60): pull slower or with a second hand

- left: 6.1-17.5 s hem (4 pts, release); 23.2-33.2 s hem (4 pts, release); 39.6-49.6 s hem (4 pts, release); 56.2-66.2 s hem (5 pts, release); 72.8-82.6 s hem (4 pts, release); 89.9-99.5 s hem (3 pts, release); 106.0-115.9 s hem (5 pts, release)
- right: 11.5-15.1 s pillow (1 pts, release); 27.2-30.8 s pillow (1 pts, release); 43.6-47.2 s pillow (1 pts, release); 60.2-63.8 s pillow (1 pts, release); 76.6-80.2 s pillow (1 pts, release); 93.5-97.1 s pillow (1 pts, release); 109.9-113.5 s pillow (1 pts, release)
- bot strategy case_on_started with {'mouth': 0.25, 'push': 0.3, 'draw': 0.15, 'tilt': 3.0, 'strokes': 10, 'in_from_end': 0.06, 'off_centre': 0.08, 'lay': 0.14}:
  - 0.0 s: episode 1: case_on_started
  - 15.03 s: stroke 1: left hem 4, right pillow, left 32.4 N
  - 30.73 s: stroke 2: left hem 4, right pillow, left 22.5 N
  - 47.1 s: stroke 3: left hem 4, right pillow, left 36.9 N
  - 63.7 s: stroke 4: left hem 5, right pillow, left 36.8 N
  - 80.13 s: stroke 5: left hem 4, right pillow, left 32.0 N
  - 97.03 s: stroke 6: left hem 3, right pillow, left 36.5 N
  - 113.4 s: stroke 7: left hem 5, right pillow, left 36.1 N
  - 119.23 s: done: SUCCESS

## 20261103-194244-case_on_started-s10

**What happened**

**What went well**
- real progress: the case moved 58% of the way (0.42 → best 1.00)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.042

**Improve next version**
- a grip pulled near its limit (73 N of 60): pull slower or with a second hand

- left: 5.6-16.3 s hem (4 pts, release); 22.1-32.0 s hem (4 pts, release); 38.7-48.9 s hem (6 pts, release); 55.4-65.1 s hem (4 pts, release); 72.4-82.2 s hem (5 pts, release); 89.6-99.3 s hem (4 pts, release); 106.9-116.7 s hem (4 pts, release); 124.1-133.9 s hem (4 pts, release); 141.0-150.9 s hem (4 pts, release); 157.8-168.1 s hem (4 pts, release)
- right: 10.3-13.9 s pillow (1 pts, release); 26.0-29.6 s pillow (1 pts, release); 42.9-46.5 s pillow (1 pts, release); 59.1-62.7 s pillow (1 pts, release); 76.2-79.8 s pillow (1 pts, release); 93.3-96.9 s pillow (1 pts, release); 110.7-114.3 s pillow (1 pts, release); 127.9-131.5 s pillow (1 pts, release); 144.9-148.5 s pillow (1 pts, release); 162.1-165.7 s pillow (1 pts, release)
- bot strategy case_on_started with {'mouth': 0.25, 'push': 0.3, 'draw': 0.15, 'tilt': 3.0, 'strokes': 10, 'in_from_end': 0.06, 'off_centre': 0.08, 'lay': 0.14}:
  - 0.0 s: episode 2: case_on_started
  - 13.87 s: stroke 1: left hem 4, right pillow, left 31.0 N
  - 29.57 s: stroke 2: left hem 4, right pillow, left 28.8 N
  - 46.47 s: stroke 3: left hem 6, right pillow, left 32.2 N
  - 62.6 s: stroke 4: left hem 4, right pillow, left 31.8 N
  - 79.7 s: stroke 5: left hem 5, right pillow, left 36.9 N
  - 96.83 s: stroke 6: left hem 4, right pillow, left 37.1 N
  - 114.27 s: stroke 7: left hem 4, right pillow, left 34.7 N
  - 131.47 s: stroke 8: left hem 4, right pillow, left 36.1 N
  - 148.4 s: stroke 9: left hem 4, right pillow, left 35.2 N
  - 165.67 s: stroke 10: left hem 4, right pillow, left 31.4 N
  - 171.57 s: done: not yet

## 20261103-194539-case_on_started-s12

**What happened**
- success at 113.867 s

**What went well**
- reached the goal at 113.867 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.083

**Improve next version**
- a grip pulled near its limit (114 N of 60): pull slower or with a second hand

- left: 6.0-17.4 s hem (4 pts, release); 23.3-33.2 s hem (4 pts, release); 39.8-50.1 s hem (6 pts, release); 56.8-66.5 s hem (6 pts, release); 73.6-83.4 s hem (5 pts, release); 90.6-100.2 s hem (6 pts, release); 108.1-117.8 s hem (5 pts, release)
- right: 11.4-15.0 s pillow (1 pts, release); 27.2-30.8 s pillow (1 pts, release); 44.1-47.7 s pillow (1 pts, release); 60.5-64.1 s pillow (1 pts, release); 77.4-81.0 s pillow (1 pts, release); 94.2-97.8 s pillow (1 pts, release); 111.8-115.4 s pillow (1 pts, release)
- bot strategy case_on_started with {'mouth': 0.25, 'push': 0.3, 'draw': 0.15, 'tilt': 3.0, 'strokes': 10, 'in_from_end': 0.06, 'off_centre': 0.08, 'lay': 0.14}:
  - 0.0 s: episode 3: case_on_started
  - 14.9 s: stroke 1: left hem 4, right pillow, left 31.5 N
  - 30.77 s: stroke 2: left hem 4, right pillow, left 35.7 N
  - 47.6 s: stroke 3: left hem 6, right pillow, left 37.4 N
  - 64.03 s: stroke 4: left hem 6, right pillow, left 38.9 N
  - 80.93 s: stroke 5: left hem 5, right pillow, left 36.2 N
  - 97.77 s: stroke 6: left hem 6, right pillow, left 38.8 N
  - 115.33 s: stroke 7: left hem 5, right pillow, left 0.7 N
  - 121.27 s: done: SUCCESS

## 20261103-194743-case_on_started-s14

**What happened**
- success at 63.033 s

**What went well**
- reached the goal at 63.033 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.083

**Improve next version**
- a grip pulled near its limit (66 N of 60): pull slower or with a second hand

- left: 5.7-16.5 s hem (4 pts, release); 22.3-32.3 s hem (4 pts, release); 39.0-49.1 s hem (5 pts, release); 56.5-66.2 s hem (5 pts, release); 73.5-83.0 s hem (5 pts, release)
- right: 10.5-14.1 s pillow (1 pts, release); 26.3-29.9 s pillow (1 pts, release); 43.1-46.7 s pillow (1 pts, release); 60.2-63.8 s pillow (1 pts, release); 77.0-80.6 s pillow (1 pts, release)
- bot strategy case_on_started with {'mouth': 0.25, 'push': 0.3, 'draw': 0.15, 'tilt': 3.0, 'strokes': 10, 'in_from_end': 0.06, 'off_centre': 0.08, 'lay': 0.14}:
  - 0.0 s: episode 4: case_on_started
  - 14.03 s: stroke 1: left hem 4, right pillow, left 34.4 N
  - 29.8 s: stroke 2: left hem 4, right pillow, left 26.8 N
  - 46.63 s: stroke 3: left hem 5, right pillow, left 36.3 N
  - 63.77 s: stroke 4: left hem 5, right pillow, left 29.2 N
  - 80.5 s: stroke 5: left hem 5, right pillow, left 33.4 N
  - 86.47 s: done: SUCCESS

## Across episodes

- 3/4 succeeded

**Top improvements for the next version**
- 4×: a grip pulled near its limit

**Best episode**: 20261103-194042-case_on_started-s8 (0.417 → best 1.0)

## Bot log (tail)

```
[ 115.3s inside 0.92 on_bed 1.00] stroke 7: left hem 5, right pillow, left 0.7 N
[ 121.3s inside 0.92 on_bed 1.00] done: SUCCESS
[   0.0s inside 0.42 on_bed 1.00] saved 20261103-194539-case_on_started-s12
[   0.0s inside 0.42 on_bed 1.00] episode 4: case_on_started
[  14.0s inside 0.67 on_bed 1.00] stroke 1: left hem 4, right pillow, left 34.4 N
[  29.8s inside 0.75 on_bed 1.00] stroke 2: left hem 4, right pillow, left 26.8 N
[  46.6s inside 0.83 on_bed 1.00] stroke 3: left hem 5, right pillow, left 36.3 N
[  63.8s inside 0.92 on_bed 1.00] stroke 4: left hem 5, right pillow, left 29.2 N
[  80.5s inside 1.00 on_bed 1.00] stroke 5: left hem 5, right pillow, left 33.4 N
[  86.5s inside 1.00 on_bed 1.00] done: SUCCESS
[   0.0s inside 0.42 on_bed 1.00] saved 20261103-194743-case_on_started-s14
BATCH DONE
```
