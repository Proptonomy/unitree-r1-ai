# Sweep 20261104-0519: case_on (case_on_strokes)

- code: `d34350c bot put-on: start at 8 deg with an over-the-top-layer back-out, align the fingers to the case's axis, optional step after the work when a stroke stops at the reach (step_on_reach)`
- episodes per variant: 6
- tries: measured put-on: start tilt 4/8/8/6, step after the work off/off/on/on; 6 start seeds each

| variant | settings | success | inside end (best) per episode | area end (best) | at reach L/R |
|---|---|---|---|---|---|
| v0 | strokes=14 carry_tilt=4 step_on_reach=0 | 6/6 | 1.0 (1.0), 0.917 (0.917), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0) | 1.0 (1.0), 0.85 (0.883), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0) | 0%/3%, 0%/8%, 0%/9%, 0%/7%, 0%/20%, 0%/15% |
| v1 | strokes=14 carry_tilt=8 step_on_reach=0 | 4/6 | 0.0 (0.833), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0), 0.0 (1.0) | 0.0 (0.433), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0), 0.0 (0.333) | 28%/47%, 0%/10%, 0%/10%, 0%/6%, 0%/0%, 9%/51% |
| v2 | strokes=14 carry_tilt=8 step_on_reach=0.08 | 5/6 | 0.0 (0.833), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0), 1.0 (1.0), 0.917 (0.917) | 0.0 (0.45), 1.0 (1.0), 0.95 (0.967), 1.0 (1.0), 1.0 (1.0), 0.85 (0.883) | 55%/12%, 17%/53%, 0%/9%, 0%/6%, 0%/0%, 0%/36% |
| v3 | strokes=14 carry_tilt=6 step_on_reach=0.08 | 6/6 | 1.0 (1.0), 1.0 (1.0), 0.917 (0.917), 0.917 (0.917), 0.917 (0.917), 1.0 (1.0) | 1.0 (1.0), 1.0 (1.0), 0.917 (0.917), 0.867 (0.9), 0.917 (0.917), 1.0 (1.0) | 0%/4%, 0%/38%, 0%/11%, 0%/8%, 0%/0%, 73%/65% |

## v0: strokes=14 carry_tilt=4 step_on_reach=0

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-052057-case_on-s0 | case_on | bot | 75.4 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 3% | 1.0 | 1.39 | 4 | ✓ |
| 20261104-052431-case_on-s2 | case_on | bot | 87.7 | 0.0 → 0.917 (0.917) | 0.0 → 0.85 (0.883) | 0% / 8% | 1.0 | 1.41 | 4 | ✓ |
| 20261104-052801-case_on-s4 | case_on | bot | 77.3 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 9% | 1.0 | 1.7 | 4 | ✓ |
| 20261104-053133-case_on-s6 | case_on | bot | 76.6 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 7% | 1.0 | 1.68 | 4 | ✓ |
| 20261104-053508-case_on-s8 | case_on | bot | 109.0 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 20% | 1.0 | 1.34 | 4 | ✓ |
| 20261104-053932-case_on-s10 | case_on | bot | 99.8 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 15% | 1.0 | 1.48 | 4 | ✓ |

## 20261104-052057-case_on-s0

**What happened**
- success at 67.967 s

**What went well**
- reached the goal at 67.967 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (57 N of 60): pull slower or with a second hand

- left: 2.1-13.2 s hem (6 pts, release); 16.3-24.5 s hem (6 pts, release); 27.6-36.2 s hem (6 pts, release); 39.2-48.8 s hem (6 pts, release); 51.8-60.0 s hem (6 pts, release); 63.0-71.6 s hem (6 pts, release)
- right: 7.2-11.0 s pillow (1 pts, release); 19.6-22.3 s pillow (1 pts, release); 30.8-34.0 s pillow (1 pts, release); 42.4-46.6 s pillow (1 pts, release); 55.0-57.8 s pillow (1 pts, release); 66.2-69.4 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 4.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 1: case_on (case_on_strokes)
  - 10.97 s: stroke 1: mouth hem 6, push pillow, done, depth 0.058 m, inside 0.25 area 0.183, gap 0.158 carry 0.047
  - 22.23 s: stroke 2: mouth hem 6, push pillow, done, depth 0.082 m, inside 0.33 area 0.3, gap 0.143 carry 0.028
  - 33.3 s:   the case slid 0.032 m: pulled back
  - 33.9 s: stroke 3: mouth hem 6, push pillow, done, depth 0.144 m, inside 0.50 area 0.467, gap 0.148 carry 0.030
  - 45.9 s:   the case slid 0.022 m: pulled back
  - 46.5 s: stroke 4: mouth hem 6, push pillow, done, depth 0.245 m, inside 0.67 area 0.667, gap 0.152 carry 0.027
  - 57.7 s: stroke 5: mouth hem 6, push pillow, done, depth 0.304 m, inside 0.75 area 0.75, gap 0.146 carry 0.020
  - 68.77 s:   the case slid 0.030 m: pulled back
  - 69.37 s: stroke 6: mouth hem 6, push pillow, done, depth 0.416 m, inside 1.00 area 1.0, gap 0.149 carry 0.020
  - 75.37 s: done: SUCCESS

## 20261104-052431-case_on-s2

**What happened**
- success at 81.033 s

**What went well**
- reached the goal at 81.033 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #2 (+0.17); median per stroke +0.166

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (54 N of 60): pull slower or with a second hand

- left: 2.2-12.4 s hem (6 pts, release); 15.4-25.0 s hem (6 pts, release); 28.1-36.2 s hem (6 pts, release); 39.3-47.9 s hem (6 pts, release); 51.0-59.2 s hem (6 pts, release); 62.2-71.3 s hem (6 pts, release); 74.3-83.9 s hem (6 pts, release)
- right: 7.4-10.2 s pillow (1 pts, release); 19.0-22.8 s pillow (1 pts, release); 31.3-34.0 s pillow (1 pts, release); 42.5-45.7 s pillow (1 pts, release); 54.2-57.0 s pillow (1 pts, release); 65.4-69.1 s pillow (1 pts, release); 77.5-81.7 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 4.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 2: case_on (case_on_strokes)
  - 10.1 s: stroke 1: mouth hem 6, push pillow, reach, depth -0.005 m, inside 0.08 area 0.083, gap 0.158 carry 0.047
  - 22.77 s: stroke 2: mouth hem 6, push pillow, done, depth 0.064 m, inside 0.25 area 0.233, gap 0.155 carry 0.047
  - 33.97 s: stroke 3: mouth hem 6, push pillow, done, depth 0.082 m, inside 0.42 area 0.333, gap 0.147 carry 0.031
  - 45.03 s:   the case slid 0.032 m: pulled back
  - 45.63 s: stroke 4: mouth hem 6, push pillow, done, depth 0.115 m, inside 0.58 area 0.45, gap 0.150 carry 0.030
  - 56.9 s: stroke 5: mouth hem 6, push pillow, done, depth 0.175 m, inside 0.67 area 0.567, gap 0.155 carry 0.028
  - 69.07 s: stroke 6: mouth hem 6, push pillow, done, depth 0.248 m, inside 0.75 area 0.7, gap 0.155 carry 0.025
  - 81.07 s:   the case slid 0.028 m: pulled back
  - 81.67 s: stroke 7: mouth hem 6, push pillow, done, depth 0.334 m, inside 0.92 area 0.883, gap 0.158 carry 0.021
  - 87.67 s: done: SUCCESS

## 20261104-052801-case_on-s4

**What happened**
- success at 69.467 s

**What went well**
- reached the goal at 69.467 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #3 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (64 N of 60): pull slower or with a second hand

- left: 2.2-12.4 s hem (6 pts, release); 15.4-24.7 s hem (6 pts, release); 27.8-36.7 s hem (6 pts, release); 39.8-49.0 s hem (6 pts, release); 52.0-61.3 s hem (6 pts, release); 64.4-73.6 s hem (6 pts, release)
- right: 7.4-10.2 s pillow (1 pts, release); 18.7-22.5 s pillow (1 pts, release); 31.0-34.5 s pillow (1 pts, release); 43.0-46.8 s pillow (1 pts, release); 55.3-59.1 s pillow (1 pts, release); 67.6-71.4 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 4.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 3: case_on (case_on_strokes)
  - 10.1 s: stroke 1: mouth hem 6, push pillow, done, depth 0.032 m, inside 0.17 area 0.167, gap 0.159 carry 0.047
  - 22.43 s: stroke 2: mouth hem 6, push pillow, done, depth 0.114 m, inside 0.33 area 0.333, gap 0.142 carry 0.041
  - 33.83 s:   the case slid 0.048 m: pulled back
  - 34.43 s: stroke 3: mouth hem 6, push pillow, done, depth 0.221 m, inside 0.58 area 0.583, gap 0.145 carry 0.027
  - 46.7 s: stroke 4: mouth hem 6, push pillow, done, depth 0.278 m, inside 0.75 area 0.717, gap 0.146 carry 0.021
  - 59.03 s: stroke 5: mouth hem 6, push pillow, done, depth 0.318 m, inside 0.83 area 0.833, gap 0.146 carry 0.020
  - 71.3 s: stroke 6: mouth hem 6, push pillow, done, depth 0.410 m, inside 1.00 area 1.0, gap 0.150 carry 0.020
  - 77.3 s: done: SUCCESS

## 20261104-053133-case_on-s6

**What happened**
- success at 69.1 s

**What went well**
- reached the goal at 69.1 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.17); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (64 N of 60): pull slower or with a second hand

- left: 2.2-12.4 s hem (6 pts, release); 15.4-25.2 s hem (6 pts, release); 28.2-37.8 s hem (6 pts, release); 40.8-50.0 s hem (6 pts, release); 53.1-61.2 s hem (6 pts, release); 64.3-72.8 s hem (6 pts, release)
- right: 7.5-10.2 s pillow (1 pts, release); 19.2-23.0 s pillow (1 pts, release); 31.4-35.6 s pillow (1 pts, release); 44.0-47.8 s pillow (1 pts, release); 56.3-59.0 s pillow (1 pts, release); 67.5-70.6 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 4.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 4: case_on (case_on_strokes)
  - 10.17 s: stroke 1: mouth hem 6, push pillow, done, depth 0.042 m, inside 0.17 area 0.167, gap 0.158 carry 0.047
  - 22.9 s: stroke 2: mouth hem 6, push pillow, done, depth 0.110 m, inside 0.33 area 0.3, gap 0.150 carry 0.046
  - 34.9 s:   the case slid 0.024 m: pulled back
  - 35.5 s: stroke 3: mouth hem 6, push pillow, done, depth 0.203 m, inside 0.50 area 0.5, gap 0.147 carry 0.029
  - 47.77 s: stroke 4: mouth hem 6, push pillow, done, depth 0.264 m, inside 0.67 area 0.667, gap 0.145 carry 0.022
  - 58.93 s: stroke 5: mouth hem 6, push pillow, done, depth 0.315 m, inside 0.83 area 0.8, gap 0.145 carry 0.020
  - 69.93 s:   the case slid 0.028 m: pulled back
  - 70.53 s: stroke 6: mouth hem 6, push pillow, done, depth 0.431 m, inside 1.00 area 1.0, gap 0.147 carry 0.020
  - 76.53 s: done: SUCCESS

## 20261104-053508-case_on-s8

**What happened**
- success at 101.933 s

**What went well**
- reached the goal at 101.933 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.083

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- at the robot's full reach for right 20% of the episode: work nearer the body (bring the pillow or case closer first)

- left: 1.8-11.5 s hem (6 pts, release); 14.6-23.1 s hem (6 pts, release); 26.2-35.8 s hem (6 pts, release); 38.8-47.0 s hem (6 pts, release); 50.0-58.6 s hem (6 pts, release); 61.8-71.1 s hem (6 pts, release); 74.1-82.2 s hem (6 pts, release); 85.3-93.9 s hem (6 pts, release); 97.0-105.3 s hem (6 pts, release)
- right: 6.6-9.3 s pillow (1 pts, release); 18.2-20.9 s pillow (1 pts, release); 29.4-33.6 s pillow (1 pts, release); 42.0-44.8 s pillow (1 pts, release); 53.2-56.4 s pillow (1 pts, release); 65.1-68.9 s pillow (1 pts, release); 77.3-80.0 s pillow (1 pts, release); 88.9-91.7 s pillow (1 pts, release); 100.4-103.1 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 4.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 5: case_on (case_on_strokes)
  - 9.23 s: stroke 1: mouth hem 6, push pillow, done, depth 0.074 m, inside 0.25 area 0.25, gap 0.158 carry 0.047
  - 20.83 s: stroke 2: mouth hem 6, push pillow, done, depth 0.086 m, inside 0.33 area 0.333, gap 0.160 carry 0.031
  - 32.9 s:   the case slid 0.027 m: pulled back
  - 33.5 s: stroke 3: mouth hem 6, push pillow, done, depth 0.127 m, inside 0.50 area 0.433, gap 0.149 carry 0.030
  - 44.7 s: stroke 4: mouth hem 6, push pillow, done, depth 0.139 m, inside 0.58 area 0.483, gap 0.155 carry 0.028
  - 55.7 s:   the case slid 0.028 m: pulled back
  - 56.3 s: stroke 5: mouth hem 6, push pillow, done, depth 0.189 m, inside 0.67 area 0.583, gap 0.156 carry 0.026
  - 68.83 s: stroke 6: mouth hem 6, push pillow, done, depth 0.279 m, inside 0.75 area 0.75, gap 0.154 carry 0.024
  - 79.97 s: stroke 7: mouth hem 6, push pillow, reach, depth 0.300 m, inside 0.83 area 0.767, gap 0.155 carry 0.020
  - 83.97 s: pillow at the edge of reach
  - 91.63 s: stroke 8: mouth hem 6, push pillow, reach, depth 0.334 m, inside 0.83 area 0.817, gap 0.150 carry 0.020
  - 103.0 s: stroke 9: mouth hem 6, push pillow, reach, depth 0.408 m, inside 1.00 area 0.967, gap 0.146 carry 0.020
  - 109.0 s: done: SUCCESS

## 20261104-053932-case_on-s10

**What happened**
- success at 91.8 s

**What went well**
- reached the goal at 91.8 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #3 (+0.25); median per stroke +0.125

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (63 N of 60): pull slower or with a second hand
- at the robot's full reach for right 15% of the episode: work nearer the body (bring the pillow or case closer first)

- left: 2.4-12.8 s hem (6 pts, release); 15.8-24.4 s hem (6 pts, release); 27.5-36.5 s hem (6 pts, release); 39.6-49.5 s hem (6 pts, release); 52.6-61.1 s hem (6 pts, release); 64.4-72.5 s hem (6 pts, release); 75.5-83.8 s hem (6 pts, release); 86.8-96.0 s hem (6 pts, release)
- right: 7.8-10.6 s pillow (1 pts, release); 19.5-22.2 s pillow (1 pts, release); 31.2-34.3 s pillow (1 pts, release); 43.0-47.3 s pillow (1 pts, release); 55.9-58.9 s pillow (1 pts, release); 67.6-70.3 s pillow (1 pts, release); 78.8-81.6 s pillow (1 pts, release); 90.0-93.8 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 4.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 6: case_on (case_on_strokes)
  - 10.5 s: stroke 1: mouth hem 6, push pillow, done, depth -0.009 m, inside 0.08 area 0.083, gap 0.158 carry 0.047
  - 22.17 s: stroke 2: mouth hem 6, push pillow, done, depth -0.007 m, inside 0.17 area 0.1, gap 0.153 carry 0.047
  - 33.63 s:   the case slid 0.021 m: pulled back
  - 34.23 s: stroke 3: mouth hem 6, push pillow, done, depth 0.104 m, inside 0.42 area 0.383, gap 0.155 carry 0.046
  - 46.63 s:   the case slid 0.037 m: pulled back
  - 47.23 s: stroke 4: mouth hem 6, push pillow, done, depth 0.169 m, inside 0.58 area 0.5, gap 0.148 carry 0.029
  - 58.23 s:   the case slid 0.020 m: pulled back
  - 58.83 s: stroke 5: mouth hem 6, push pillow, done, depth 0.191 m, inside 0.58 area 0.55, gap 0.148 carry 0.026
  - 70.23 s: stroke 6: mouth hem 6, push pillow, done, depth 0.272 m, inside 0.75 area 0.7, gap 0.149 carry 0.024
  - 81.5 s: stroke 7: mouth hem 6, push pillow, done, depth 0.325 m, inside 0.83 area 0.833, gap 0.150 carry 0.020
  - 93.77 s: stroke 8: mouth hem 6, push pillow, done, depth 0.416 m, inside 1.00 area 1.0, gap 0.149 carry 0.020
  - 99.77 s: done: SUCCESS

## Across episodes

- 6/6 succeeded

**Top improvements for the next version**
- 6×: the opening hold took both layers
- 5×: a grip pulled near its limit
- 2×: at the robot's full reach for right #% of the episode

**Best episode**: 20261104-052057-case_on-s0 (0.0 → best 1.0)

Bot log (tail):

```
[  10.5s inside 0.08 on_bed 1.00] stroke 1: mouth hem 6, push pillow, done, depth -0.009 m, inside 0.08 area 0.083, gap 0.158 carry 0.047
[  22.2s inside 0.17 on_bed 1.00] stroke 2: mouth hem 6, push pillow, done, depth -0.007 m, inside 0.17 area 0.1, gap 0.153 carry 0.047
[  33.6s inside 0.42 on_bed 1.00]   the case slid 0.021 m: pulled back
[  34.2s inside 0.42 on_bed 1.00] stroke 3: mouth hem 6, push pillow, done, depth 0.104 m, inside 0.42 area 0.383, gap 0.155 carry 0.046
[  46.6s inside 0.58 on_bed 1.00]   the case slid 0.037 m: pulled back
[  47.2s inside 0.58 on_bed 1.00] stroke 4: mouth hem 6, push pillow, done, depth 0.169 m, inside 0.58 area 0.5, gap 0.148 carry 0.029
[  58.2s inside 0.58 on_bed 1.00]   the case slid 0.020 m: pulled back
[  58.8s inside 0.58 on_bed 1.00] stroke 5: mouth hem 6, push pillow, done, depth 0.191 m, inside 0.58 area 0.55, gap 0.148 carry 0.026
[  70.2s inside 0.75 on_bed 1.00] stroke 6: mouth hem 6, push pillow, done, depth 0.272 m, inside 0.75 area 0.7, gap 0.149 carry 0.024
[  81.5s inside 0.83 on_bed 1.00] stroke 7: mouth hem 6, push pillow, done, depth 0.325 m, inside 0.83 area 0.833, gap 0.150 carry 0.020
[  93.8s inside 1.00 on_bed 1.00] stroke 8: mouth hem 6, push pillow, done, depth 0.416 m, inside 1.00 area 1.0, gap 0.149 carry 0.020
[  99.8s inside 1.00 on_bed 1.00] done: SUCCESS
[   0.0s inside 0.00 on_bed 1.00] saved 20261104-053932-case_on-s10
BATCH DONE
```

## v1: strokes=14 carry_tilt=8 step_on_reach=0

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-052057-case_on-s0 | case_on | bot | 230.8 | 0.0 → 0.0 (0.833) | 0.0 → 0.0 (0.433) | 28% / 47% | 1.0 | 1.37 | 3 | ✗ |
| 20261104-052637-case_on-s2 | case_on | bot | 65.9 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 10% | 1.0 | 1.21 | 4 | ✓ |
| 20261104-052936-case_on-s4 | case_on | bot | 65.9 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 10% | 1.0 | 1.27 | 4 | ✓ |
| 20261104-053236-case_on-s6 | case_on | bot | 87.5 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 6% | 1.0 | 1.16 | 4 | ✓ |
| 20261104-053606-case_on-s8 | case_on | bot | 63.9 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 0% | 1.0 | 0.97 | 4 | ✓ |
| 20261104-053850-case_on-s10 | case_on | bot | 191.0 | 0.0 → 0.0 (1.0) | 0.0 → 0.0 (0.333) | 9% / 51% | 1.0 | 1.49 | 3 | ✗ |

## 20261104-052057-case_on-s0

**What happened**

**What went well**
- real progress: the case moved 83% of the way (0.00 → best 0.83)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (60 N of 60): pull slower or with a second hand
- no per-stroke data: record the bot's events (bot.py --save) to see where it stalls
- at the robot's full reach for left 28%, right 47% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.43) disagrees with the slice score (0.83): the case is on askew; pull it straight, both sides

- left: 2.1-13.2 s hem (6 pts, release); 16.2-25.5 s hem (6 pts, release); 28.6-36.8 s hem (6 pts, release); 40.0-48.6 s hem (6 pts, release); 52.0-60.9 s hem (6 pts, release); 64.2-72.9 s hem (6 pts, release); 75.9-85.4 s hem (6 pts, release)
- right: 7.2-11.0 s pillow (1 pts, release); 19.5-23.3 s pillow (1 pts, release); 31.9-34.6 s pillow (1 pts, release); 43.3-46.4 s pillow (1 pts, release); 55.5-58.7 s pillow (1 pts, release); 67.9-70.7 s pillow (1 pts, release); 80.4-83.2 s pillow (1 pts, release); 97.7-104.4 s pillow (1 pts, release); 121.6-125.4 s pillow (1 pts, release); 142.5-145.2 s pillow (1 pts, release); 162.3-165.0 s pillow (1 pts, release); 182.2-185.0 s pillow (1 pts, release); 202.1-204.8 s pillow (1 pts, release); 222.1-224.8 s pillow (1 pts, release)
- bot strategy None with None:

## 20261104-052637-case_on-s2

**What happened**
- success at 58.133 s

**What went well**
- reached the goal at 58.133 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #2 (+0.25); median per stroke +0.250

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it

- left: 2.2-12.4 s hem (6 pts, release); 15.4-24.0 s hem (6 pts, release); 27.0-36.7 s hem (6 pts, release); 39.8-49.5 s hem (6 pts, release); 52.6-62.2 s hem (6 pts, release)
- right: 7.4-10.2 s pillow (1 pts, release); 19.0-21.8 s pillow (1 pts, release); 30.2-34.5 s pillow (1 pts, release); 43.0-47.3 s pillow (1 pts, release); 55.8-60.0 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 2: case_on (case_on_strokes)
  - 10.1 s: stroke 1: mouth hem 6, push pillow, reach, depth 0.034 m, inside 0.08 area 0.083, gap 0.158 carry 0.047
  - 21.7 s: stroke 2: mouth hem 6, push pillow, done, depth 0.103 m, inside 0.33 area 0.267, gap 0.146 carry 0.046
  - 33.83 s:   the case slid 0.031 m: pulled back
  - 34.43 s: stroke 3: mouth hem 6, push pillow, done, depth 0.205 m, inside 0.58 area 0.517, gap 0.146 carry 0.028
  - 46.63 s:   the case slid 0.034 m: pulled back
  - 47.23 s: stroke 4: mouth hem 6, push pillow, done, depth 0.295 m, inside 0.75 area 0.75, gap 0.150 carry 0.023
  - 59.3 s:   the case slid 0.029 m: pulled back
  - 59.9 s: stroke 5: mouth hem 6, push pillow, done, depth 0.408 m, inside 1.00 area 1.0, gap 0.150 carry 0.020
  - 65.9 s: done: SUCCESS

## 20261104-052936-case_on-s4

**What happened**
- success at 58.0 s

**What went well**
- reached the goal at 58.0 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.250

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it

- left: 2.2-12.4 s hem (6 pts, release); 15.4-25.0 s hem (6 pts, release); 28.1-36.8 s hem (6 pts, release); 39.8-49.4 s hem (6 pts, release); 52.5-62.2 s hem (6 pts, release)
- right: 7.4-10.2 s pillow (1 pts, release); 19.0-22.8 s pillow (1 pts, release); 31.3-34.6 s pillow (1 pts, release); 43.0-47.2 s pillow (1 pts, release); 55.7-60.0 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 3: case_on (case_on_strokes)
  - 10.1 s: stroke 1: mouth hem 6, push pillow, done, depth 0.059 m, inside 0.25 area 0.183, gap 0.159 carry 0.047
  - 22.77 s: stroke 2: mouth hem 6, push pillow, done, depth 0.118 m, inside 0.33 area 0.283, gap 0.159 carry 0.034
  - 33.9 s:   the case slid 0.036 m: pulled back
  - 34.5 s: stroke 3: mouth hem 6, push pillow, done, depth 0.191 m, inside 0.58 area 0.533, gap 0.146 carry 0.027
  - 46.57 s:   the case slid 0.027 m: pulled back
  - 47.17 s: stroke 4: mouth hem 6, push pillow, done, depth 0.303 m, inside 0.75 area 0.75, gap 0.146 carry 0.023
  - 59.3 s:   the case slid 0.030 m: pulled back
  - 59.9 s: stroke 5: mouth hem 6, push pillow, done, depth 0.411 m, inside 1.00 area 1.0, gap 0.148 carry 0.020
  - 65.9 s: done: SUCCESS

## 20261104-053236-case_on-s6

**What happened**
- success at 79.633 s

**What went well**
- reached the goal at 79.633 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.166

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (55 N of 60): pull slower or with a second hand

- left: 2.2-12.4 s hem (6 pts, release); 15.4-24.1 s hem (6 pts, release); 27.2-35.8 s hem (6 pts, release); 39.0-48.2 s hem (6 pts, release); 51.3-59.7 s hem (6 pts, release); 62.8-71.6 s hem (6 pts, release); 74.6-83.8 s hem (6 pts, release)
- right: 7.5-10.2 s pillow (1 pts, release); 19.2-21.9 s pillow (1 pts, release); 30.4-33.6 s pillow (1 pts, release); 42.2-46.0 s pillow (1 pts, release); 54.5-57.5 s pillow (1 pts, release); 66.0-69.4 s pillow (1 pts, release); 77.8-81.6 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 4: case_on (case_on_strokes)
  - 10.17 s: stroke 1: mouth hem 6, push pillow, done, depth 0.056 m, inside 0.25 area 0.183, gap 0.158 carry 0.047
  - 21.83 s: stroke 2: mouth hem 6, push pillow, done, depth 0.091 m, inside 0.33 area 0.283, gap 0.156 carry 0.034
  - 32.97 s:   the case slid 0.033 m: pulled back
  - 33.57 s: stroke 3: mouth hem 6, push pillow, done, depth 0.091 m, inside 0.50 area 0.4, gap 0.147 carry 0.029
  - 45.97 s: stroke 4: mouth hem 6, push pillow, done, depth 0.139 m, inside 0.58 area 0.483, gap 0.155 carry 0.029
  - 56.83 s:   the case slid 0.020 m: pulled back
  - 57.43 s: stroke 5: mouth hem 6, push pillow, done, depth 0.195 m, inside 0.67 area 0.6, gap 0.155 carry 0.027
  - 68.7 s:   the case slid 0.034 m: pulled back
  - 69.3 s: stroke 6: mouth hem 6, push pillow, done, depth 0.307 m, inside 0.83 area 0.833, gap 0.154 carry 0.023
  - 81.5 s: stroke 7: mouth hem 6, push pillow, done, depth 0.390 m, inside 1.00 area 1.0, gap 0.156 carry 0.020
  - 87.5 s: done: SUCCESS

## 20261104-053606-case_on-s8

**What happened**
- success at 56.167 s

**What went well**
- reached the goal at 56.167 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.250

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it

- left: 1.8-11.5 s hem (6 pts, release); 14.6-23.4 s hem (6 pts, release); 26.5-35.7 s hem (6 pts, release); 38.8-48.5 s hem (6 pts, release); 51.6-60.2 s hem (6 pts, release)
- right: 6.6-9.3 s pillow (1 pts, release); 17.8-21.2 s pillow (1 pts, release); 29.7-33.5 s pillow (1 pts, release); 42.0-46.3 s pillow (1 pts, release); 54.8-58.0 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 5: case_on (case_on_strokes)
  - 9.23 s: stroke 1: mouth hem 6, push pillow, done, depth 0.080 m, inside 0.25 area 0.25, gap 0.158 carry 0.047
  - 20.57 s:   the case slid 0.047 m: pulled back
  - 21.17 s: stroke 2: mouth hem 6, push pillow, done, depth 0.138 m, inside 0.50 area 0.467, gap 0.145 carry 0.027
  - 33.43 s: stroke 3: mouth hem 6, push pillow, done, depth 0.239 m, inside 0.58 area 0.583, gap 0.155 carry 0.027
  - 45.63 s:   the case slid 0.035 m: pulled back
  - 46.23 s: stroke 4: mouth hem 6, push pillow, done, depth 0.326 m, inside 0.83 area 0.833, gap 0.148 carry 0.021
  - 57.3 s:   the case slid 0.030 m: pulled back
  - 57.9 s: stroke 5: mouth hem 6, push pillow, done, depth 0.442 m, inside 1.00 area 1.0, gap 0.150 carry 0.020
  - 63.9 s: done: SUCCESS

## 20261104-053850-case_on-s10

**What happened**

**What went well**
- real progress: the case moved 100% of the way (0.00 → best 1.00)
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.083

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (78 N of 60): pull slower or with a second hand
- at the robot's full reach for right 51% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.33) disagrees with the slice score (1.00): the case is on askew; pull it straight, both sides

- left: 2.4-12.8 s hem (6 pts, release); 15.8-24.4 s hem (6 pts, release); 27.4-35.8 s hem (6 pts, release); 38.8-47.0 s hem (6 pts, release); 50.0-58.4 s hem (6 pts, release); 61.5-70.4 s hem (6 pts, release); 73.4-82.4 s hem (6 pts, release); 85.6-94.1 s hem (6 pts, release); 97.1-105.8 s hem (6 pts, release); 108.8-117.4 s hem (6 pts, release); 120.7-129.8 s hem (6 pts, release); 133.0-143.0 s hem (6 pts, release)
- right: 7.8-10.6 s pillow (1 pts, release); 19.5-22.2 s pillow (1 pts, release); 30.8-33.6 s pillow (1 pts, release); 42.0-44.8 s pillow (1 pts, release); 53.4-56.2 s pillow (1 pts, release); 65.4-68.2 s pillow (1 pts, release); 77.4-80.2 s pillow (1 pts, release); 89.1-91.9 s pillow (1 pts, release); 100.8-103.6 s pillow (1 pts, release); 112.4-115.2 s pillow (1 pts, release); 124.8-127.6 s pillow (1 pts, release); 138.0-140.8 s pillow (1 pts, release); 160.3-167.6 s pillow (1 pts, release); 182.2-185.0 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.0}:
  - 0.0 s: episode 6: case_on (case_on_strokes)
  - 10.5 s: stroke 1: mouth hem 6, push pillow, reach, depth 0.053 m, inside 0.25 area 0.183, gap 0.158 carry 0.047
  - 22.17 s: stroke 2: mouth hem 6, push pillow, done, depth 0.061 m, inside 0.33 area 0.267, gap 0.152 carry 0.034
  - 33.5 s: stroke 3: mouth hem 6, push pillow, reach, depth 0.089 m, inside 0.42 area 0.267, gap 0.146 carry 0.033
  - 44.77 s: stroke 4: mouth hem 6, push pillow, reach, depth 0.085 m, inside 0.42 area 0.233, gap 0.140 carry 0.026
  - 56.1 s: stroke 5: mouth hem 6, push pillow, reach, depth 0.118 m, inside 0.67 area 0.3, gap 0.141 carry 0.037
  - 68.1 s: stroke 6: mouth hem 6, push pillow, reach, depth 0.118 m, inside 0.75 area 0.267, gap 0.152 carry 0.033
  - 80.1 s:   depth stalled (0.118 -> 0.076): tilt 10 deg
  - 80.1 s: stroke 7: mouth hem 6, push pillow, reach, depth 0.076 m, inside 0.67 area 0.233, gap 0.152 carry 0.034
  - 91.87 s: stroke 8: mouth hem 6, push pillow, reach, depth 0.035 m, inside 0.67 area 0.167, gap 0.158 carry 0.047
  - 103.53 s: stroke 9: mouth hem 6, push pillow, reach, depth -0.001 m, inside 0.67 area 0.15, gap 0.140 carry 0.054
  - 115.13 s: stroke 10: mouth hem 6, push pillow, reach, depth 0.045 m, inside 0.75 area 0.183, gap 0.142 carry 0.051
  - 119.13 s: pillow at the edge of reach
  - 127.5 s: stroke 11: mouth hem 6, push pillow, reach, depth 0.050 m, inside 0.75 area 0.167, gap 0.158 carry 0.049

## Across episodes

- 4/6 succeeded

**Top improvements for the next version**
- 6×: the opening hold took both layers
- 3×: a grip pulled near its limit
- 2×: the area score
- 1×: no per-stroke data
- 1×: at the robot's full reach for left #%, right #% of the episode
- 1×: at the robot's full reach for right #% of the episode

**Best episode**: 20261104-052637-case_on-s2 (0.0 → best 1.0)

Bot log (tail):

```
[ 131.5s inside 0.67 on_bed 1.00] pillow at the edge of reach
[ 140.7s inside 0.92 on_bed 1.00] stroke 12: mouth hem 6, push pillow, reach, depth 0.076 m, inside 0.92 area 0.317, gap 0.147 carry 0.049
[ 152.2s inside 0.00 on_bed 1.00] left got nothing at [0.637 5.745 0.049], wanted hem: again
[ 155.2s inside 0.00 on_bed 1.00] left got nothing at [0.638 5.725 0.049], wanted hem: again
[ 155.8s inside 0.00 on_bed 1.00] could not pinch the opening's top layer
[ 163.0s inside 0.00 on_bed 1.00]   over the top layer (depth 0.460, area 0.0): back out, tilt 4
[ 174.0s inside 0.00 on_bed 1.00] left got nothing at [0.632 5.75  0.051], wanted hem: again
[ 177.0s inside 0.00 on_bed 1.00] left got nothing at [0.634 5.73  0.051], wanted hem: again
[ 177.6s inside 0.00 on_bed 1.00] could not pinch the opening's top layer
[ 185.0s inside 0.00 on_bed 1.00] stroke 14: mouth  0, push pillow, reach, depth 0.590 m, inside 0.00 area 0.0, gap -0.041 carry 0.020
[ 189.0s inside 0.00 on_bed 1.00] pillow at the edge of reach
[ 191.0s inside 0.00 on_bed 1.00] done: not yet
[ 191.0s inside 0.00 on_bed 1.00] saved 20261104-053850-case_on-s10
BATCH DONE
```

## v2: strokes=14 carry_tilt=8 step_on_reach=0.08

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-052057-case_on-s0 | case_on | bot | 236.1 | 0.0 → 0.0 (0.833) | 0.0 → 0.0 (0.45) | 55% / 12% | 0.0 | 1.78 | 3 | ✗ |
| 20261104-052700-case_on-s2 | case_on | bot | 78.6 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 17% / 53% | 1.0 | 1.2 | 4 | ✓ |
| 20261104-053023-case_on-s4 | case_on | bot | 77.9 | 0.0 → 1.0 (1.0) | 0.0 → 0.95 (0.967) | 0% / 9% | 1.0 | 1.18 | 4 | ✓ |
| 20261104-053348-case_on-s6 | case_on | bot | 87.5 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 6% | 1.0 | 1.16 | 4 | ✓ |
| 20261104-053717-case_on-s8 | case_on | bot | 63.9 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 0% | 1.0 | 0.97 | 4 | ✓ |
| 20261104-054004-case_on-s10 | case_on | bot | 54.5 | 0.0 → 0.917 (0.917) | 0.0 → 0.85 (0.883) | 0% / 36% | 1.0 | 1.05 | 4 | ✓ |

## 20261104-052057-case_on-s0

**What happened**
- the pillow partly left the bed (down to 0% on it)

**What went well**
- real progress: the case moved 83% of the way (0.00 → best 0.83)
- no grip slipped

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- the pillow left the bed: shorter pulls, or hold it nearer the bed's centre
- a grip pulled near its limit (55 N of 60): pull slower or with a second hand
- no per-stroke data: record the bot's events (bot.py --save) to see where it stalls
- at the robot's full reach for left 55%, right 12% of the episode: work nearer the body (bring the pillow or case closer first)
- the area score (0.00 → best 0.45) disagrees with the slice score (0.83): the case is on askew; pull it straight, both sides

- left: 2.1-13.2 s hem (6 pts, release); 16.2-25.5 s hem (6 pts, release); 28.5-37.7 s hem (6 pts, release); 40.7-49.5 s hem (6 pts, release); 52.9-63.0 s hem (6 pts, release); 66.0-75.8 s hem (6 pts, release); 78.9-88.7 s hem (6 pts, release); 92.2-102.7 s hem (6 pts, release)
- right: 7.2-11.0 s pillow (1 pts, release); 19.5-23.3 s pillow (1 pts, release); 31.7-35.5 s pillow (1 pts, release); 44.1-47.3 s pillow (1 pts, release); 56.8-60.8 s pillow (1 pts, release); 69.6-73.6 s pillow (1 pts, release); 82.5-86.5 s pillow (1 pts, release); 96.6-100.5 s pillow (1 pts, release); 120.1-131.6 s pillow (1 pts, release); 145.9-149.2 s pillow (1 pts, release); 166.2-169.6 s pillow (1 pts, release); 186.4-189.8 s pillow (1 pts, release); 206.6-210.0 s pillow (1 pts, release); 226.7-230.1 s pillow (1 pts, release)
- bot strategy None with None:

## 20261104-052700-case_on-s2

**What happened**
- success at 69.667 s

**What went well**
- reached the goal at 69.667 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (61 N of 60): pull slower or with a second hand
- at the robot's full reach for left 17%, right 53% of the episode: work nearer the body (bring the pillow or case closer first)

- left: 2.2-13.6 s hem (6 pts, release); 16.6-26.0 s hem (6 pts, release); 29.1-38.5 s hem (6 pts, release); 41.5-50.3 s hem (6 pts, release); 53.3-62.1 s hem (6 pts, release); 65.2-74.9 s hem (6 pts, release)
- right: 7.4-11.4 s pillow (1 pts, release); 19.8-23.8 s pillow (1 pts, release); 32.3-36.3 s pillow (1 pts, release); 44.7-48.1 s pillow (1 pts, release); 56.7-59.9 s pillow (1 pts, release); 68.4-72.7 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 2: case_on (case_on_strokes)
  - 10.7 s: stepped to +0.08 m (asked +0.08)
  - 11.3 s: stroke 1: mouth hem 6, push pillow, reach, depth 0.067 m, inside 0.25 area 0.233, gap 0.158 carry 0.047
  - 15.3 s: pillow at the edge of reach
  - 23.17 s: stepped to +0.16 m (asked +0.16)
  - 23.77 s: stroke 2: mouth hem 6, push pillow, reach, depth 0.138 m, inside 0.42 area 0.35, gap 0.144 carry 0.028
  - 27.73 s: pillow at the edge of reach
  - 35.6 s: stepped to +0.24 m (asked +0.24)
  - 36.2 s: stroke 3: mouth hem 6, push pillow, reach, depth 0.210 m, inside 0.50 area 0.5, gap 0.148 carry 0.028
  - 40.2 s: pillow at the edge of reach
  - 47.4 s:   the case slid 0.039 m: pulled back
  - 48.0 s: stroke 4: mouth hem 6, push pillow, done, depth 0.267 m, inside 0.75 area 0.717, gap 0.148 carry 0.023
  - 59.27 s:   the case slid 0.037 m: pulled back
  - 59.87 s: stroke 5: mouth hem 6, push pillow, done, depth 0.332 m, inside 0.83 area 0.833, gap 0.151 carry 0.020

## 20261104-053023-case_on-s4

**What happened**
- success at 70.5 s

**What went well**
- reached the goal at 70.5 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it

- left: 2.2-12.3 s hem (6 pts, release); 15.3-24.7 s hem (6 pts, release); 27.7-36.5 s hem (6 pts, release); 39.6-49.3 s hem (6 pts, release); 52.4-61.6 s hem (6 pts, release); 64.6-74.1 s hem (6 pts, release)
- right: 7.4-10.1 s pillow (1 pts, release); 18.7-22.5 s pillow (1 pts, release); 30.9-34.3 s pillow (1 pts, release); 42.8-47.1 s pillow (1 pts, release); 55.6-59.4 s pillow (1 pts, release); 67.8-71.9 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 3: case_on (case_on_strokes)
  - 10.07 s: stroke 1: mouth hem 6, push pillow, done, depth 0.059 m, inside 0.25 area 0.183, gap 0.159 carry 0.047
  - 22.4 s: stroke 2: mouth hem 6, push pillow, done, depth 0.095 m, inside 0.33 area 0.267, gap 0.141 carry 0.027
  - 33.6 s:   the case slid 0.041 m: pulled back
  - 34.2 s: stroke 3: mouth hem 6, push pillow, done, depth 0.109 m, inside 0.58 area 0.467, gap 0.147 carry 0.030
  - 46.47 s:   the case slid 0.036 m: pulled back
  - 47.07 s: stroke 4: mouth hem 6, push pillow, done, depth 0.185 m, inside 0.67 area 0.567, gap 0.153 carry 0.028
  - 59.3 s: stroke 5: mouth hem 6, push pillow, done, depth 0.283 m, inside 0.75 area 0.75, gap 0.154 carry 0.024
  - 71.23 s:   the case slid 0.024 m: pulled back
  - 71.83 s: stroke 6: mouth hem 6, push pillow, done, depth 0.378 m, inside 1.00 area 0.967, gap 0.156 carry 0.020
  - 77.83 s: done: SUCCESS

## 20261104-053348-case_on-s6

**What happened**
- success at 79.633 s

**What went well**
- reached the goal at 79.633 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.166

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (55 N of 60): pull slower or with a second hand

- left: 2.2-12.4 s hem (6 pts, release); 15.4-24.1 s hem (6 pts, release); 27.2-35.8 s hem (6 pts, release); 39.0-48.2 s hem (6 pts, release); 51.3-59.7 s hem (6 pts, release); 62.8-71.6 s hem (6 pts, release); 74.6-83.8 s hem (6 pts, release)
- right: 7.5-10.2 s pillow (1 pts, release); 19.2-21.9 s pillow (1 pts, release); 30.4-33.6 s pillow (1 pts, release); 42.2-46.0 s pillow (1 pts, release); 54.5-57.5 s pillow (1 pts, release); 66.0-69.4 s pillow (1 pts, release); 77.8-81.6 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 4: case_on (case_on_strokes)
  - 10.17 s: stroke 1: mouth hem 6, push pillow, done, depth 0.056 m, inside 0.25 area 0.183, gap 0.158 carry 0.047
  - 21.83 s: stroke 2: mouth hem 6, push pillow, done, depth 0.091 m, inside 0.33 area 0.283, gap 0.156 carry 0.034
  - 32.97 s:   the case slid 0.033 m: pulled back
  - 33.57 s: stroke 3: mouth hem 6, push pillow, done, depth 0.091 m, inside 0.50 area 0.4, gap 0.147 carry 0.029
  - 45.97 s: stroke 4: mouth hem 6, push pillow, done, depth 0.139 m, inside 0.58 area 0.483, gap 0.155 carry 0.029
  - 56.83 s:   the case slid 0.020 m: pulled back
  - 57.43 s: stroke 5: mouth hem 6, push pillow, done, depth 0.195 m, inside 0.67 area 0.6, gap 0.155 carry 0.027
  - 68.7 s:   the case slid 0.034 m: pulled back
  - 69.3 s: stroke 6: mouth hem 6, push pillow, done, depth 0.307 m, inside 0.83 area 0.833, gap 0.154 carry 0.023
  - 81.5 s: stroke 7: mouth hem 6, push pillow, done, depth 0.390 m, inside 1.00 area 1.0, gap 0.156 carry 0.020
  - 87.5 s: done: SUCCESS

## 20261104-053717-case_on-s8

**What happened**
- success at 56.167 s

**What went well**
- reached the goal at 56.167 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.250

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it

- left: 1.8-11.5 s hem (6 pts, release); 14.6-23.4 s hem (6 pts, release); 26.5-35.7 s hem (6 pts, release); 38.8-48.5 s hem (6 pts, release); 51.6-60.2 s hem (6 pts, release)
- right: 6.6-9.3 s pillow (1 pts, release); 17.8-21.2 s pillow (1 pts, release); 29.7-33.5 s pillow (1 pts, release); 42.0-46.3 s pillow (1 pts, release); 54.8-58.0 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 5: case_on (case_on_strokes)
  - 9.23 s: stroke 1: mouth hem 6, push pillow, done, depth 0.080 m, inside 0.25 area 0.25, gap 0.158 carry 0.047
  - 20.57 s:   the case slid 0.047 m: pulled back
  - 21.17 s: stroke 2: mouth hem 6, push pillow, done, depth 0.138 m, inside 0.50 area 0.467, gap 0.145 carry 0.027
  - 33.43 s: stroke 3: mouth hem 6, push pillow, done, depth 0.239 m, inside 0.58 area 0.583, gap 0.155 carry 0.027
  - 45.63 s:   the case slid 0.035 m: pulled back
  - 46.23 s: stroke 4: mouth hem 6, push pillow, done, depth 0.326 m, inside 0.83 area 0.833, gap 0.148 carry 0.021
  - 57.3 s:   the case slid 0.030 m: pulled back
  - 57.9 s: stroke 5: mouth hem 6, push pillow, done, depth 0.442 m, inside 1.00 area 1.0, gap 0.150 carry 0.020
  - 63.9 s: done: SUCCESS

## 20261104-054004-case_on-s10

**What happened**
- success at 47.967 s

**What went well**
- reached the goal at 47.967 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.33); median per stroke +0.250

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- at the robot's full reach for right 36% of the episode: work nearer the body (bring the pillow or case closer first)

- left: 2.4-14.0 s hem (6 pts, release); 17.0-25.7 s hem (6 pts, release); 28.8-38.0 s hem (6 pts, release); 41.0-50.7 s hem (6 pts, release)
- right: 7.8-11.8 s pillow (1 pts, release); 20.2-23.5 s pillow (1 pts, release); 32.1-35.8 s pillow (1 pts, release); 44.4-48.5 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 8.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 6: case_on (case_on_strokes)
  - 11.1 s: stepped to +0.08 m (asked +0.08)
  - 11.7 s: stroke 1: mouth hem 6, push pillow, reach, depth 0.087 m, inside 0.33 area 0.267, gap 0.158 carry 0.047
  - 15.7 s: pillow at the edge of reach
  - 22.83 s:   the case slid 0.034 m: pulled back
  - 23.43 s: stroke 2: mouth hem 6, push pillow, done, depth 0.160 m, inside 0.42 area 0.417, gap 0.147 carry 0.029
  - 35.17 s:   the case slid 0.066 m: pulled back
  - 35.77 s: stroke 3: mouth hem 6, push pillow, done, depth 0.269 m, inside 0.67 area 0.667, gap 0.146 carry 0.026
  - 47.83 s:   the case slid 0.022 m: pulled back
  - 48.43 s: stroke 4: mouth hem 6, push pillow, done, depth 0.339 m, inside 0.92 area 0.867, gap 0.152 carry 0.020
  - 54.43 s: done: SUCCESS

## Across episodes

- 5/6 succeeded
- 1×: the pillow partly left the bed

**Top improvements for the next version**
- 6×: the opening hold took both layers
- 3×: a grip pulled near its limit
- 2×: at the robot's full reach for left #%, right #% of the episode
- 1×: the pillow left the bed
- 1×: no per-stroke data
- 1×: the area score

**Best episode**: 20261104-052700-case_on-s2 (0.0 → best 1.0)

Bot log (tail):

```
[   0.0s inside 0.00 on_bed 1.00] saved 20261104-053717-case_on-s8
[   0.0s inside 0.00 on_bed 1.00] episode 6: case_on (case_on_strokes)
[  11.1s inside 0.25 on_bed 1.00] stepped to +0.08 m (asked +0.08)
[  11.7s inside 0.33 on_bed 1.00] stroke 1: mouth hem 6, push pillow, reach, depth 0.087 m, inside 0.33 area 0.267, gap 0.158 carry 0.047
[  15.7s inside 0.25 on_bed 1.00] pillow at the edge of reach
[  22.8s inside 0.42 on_bed 1.00]   the case slid 0.034 m: pulled back
[  23.4s inside 0.42 on_bed 1.00] stroke 2: mouth hem 6, push pillow, done, depth 0.160 m, inside 0.42 area 0.417, gap 0.147 carry 0.029
[  35.2s inside 0.67 on_bed 1.00]   the case slid 0.066 m: pulled back
[  35.8s inside 0.67 on_bed 1.00] stroke 3: mouth hem 6, push pillow, done, depth 0.269 m, inside 0.67 area 0.667, gap 0.146 carry 0.026
[  47.8s inside 0.83 on_bed 1.00]   the case slid 0.022 m: pulled back
[  48.4s inside 0.92 on_bed 1.00] stroke 4: mouth hem 6, push pillow, done, depth 0.339 m, inside 0.92 area 0.867, gap 0.152 carry 0.020
[  54.4s inside 0.92 on_bed 1.00] done: SUCCESS
[   0.0s inside 0.00 on_bed 1.00] saved 20261104-054004-case_on-s10
BATCH DONE
```

## v3: strokes=14 carry_tilt=6 step_on_reach=0.08

| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261104-052057-case_on-s0 | case_on | bot | 76.3 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 4% | 1.0 | 1.48 | 4 | ✓ |
| 20261104-052421-case_on-s2 | case_on | bot | 77.0 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 0% / 38% | 1.0 | 1.2 | 4 | ✓ |
| 20261104-052743-case_on-s4 | case_on | bot | 64.8 | 0.0 → 0.917 (0.917) | 0.0 → 0.917 (0.917) | 0% / 11% | 1.0 | 1.3 | 4 | ✓ |
| 20261104-053041-case_on-s6 | case_on | bot | 66.6 | 0.0 → 0.917 (0.917) | 0.0 → 0.867 (0.9) | 0% / 8% | 1.0 | 1.25 | 4 | ✓ |
| 20261104-053343-case_on-s8 | case_on | bot | 62.7 | 0.0 → 0.917 (0.917) | 0.0 → 0.917 (0.917) | 0% / 0% | 1.0 | 1.25 | 4 | ✓ |
| 20261104-053624-case_on-s10 | case_on | bot | 144.3 | 0.0 → 1.0 (1.0) | 0.0 → 1.0 (1.0) | 73% / 65% | 1.0 | 1.26 | 4 | ✓ |

## 20261104-052057-case_on-s0

**What happened**
- success at 58.467 s

**What went well**
- reached the goal at 58.467 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (55 N of 60): pull slower or with a second hand

- left: 2.1-13.2 s hem (6 pts, release); 16.3-24.9 s hem (6 pts, release); 28.0-37.5 s hem (6 pts, release); 40.6-49.8 s hem (6 pts, release); 52.8-61.4 s hem (6 pts, release); 64.4-72.6 s hem (6 pts, release)
- right: 7.2-11.0 s pillow (1 pts, release); 20.0-22.7 s pillow (1 pts, release); 31.2-35.3 s pillow (1 pts, release); 43.8-47.6 s pillow (1 pts, release); 56.0-59.2 s pillow (1 pts, release); 67.6-70.4 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 6.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 1: case_on (case_on_strokes)
  - 10.97 s: stroke 1: mouth hem 6, push pillow, done, depth 0.061 m, inside 0.25 area 0.183, gap 0.158 carry 0.047
  - 22.63 s: stroke 2: mouth hem 6, push pillow, done, depth 0.110 m, inside 0.33 area 0.317, gap 0.155 carry 0.032
  - 34.63 s:   the case slid 0.022 m: pulled back
  - 35.23 s: stroke 3: mouth hem 6, push pillow, done, depth 0.217 m, inside 0.58 area 0.55, gap 0.147 carry 0.028
  - 47.5 s: stroke 4: mouth hem 6, push pillow, done, depth 0.281 m, inside 0.75 area 0.733, gap 0.145 carry 0.021
  - 58.5 s:   the case slid 0.027 m: pulled back
  - 59.1 s: stroke 5: mouth hem 6, push pillow, done, depth 0.337 m, inside 0.92 area 0.867, gap 0.145 carry 0.020
  - 70.3 s: stroke 6: mouth hem 6, push pillow, done, depth 0.425 m, inside 1.00 area 1.0, gap 0.148 carry 0.020
  - 76.3 s: done: SUCCESS

## 20261104-052421-case_on-s2

**What happened**
- success at 69.367 s

**What went well**
- reached the goal at 69.367 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (59 N of 60): pull slower or with a second hand
- at the robot's full reach for right 38% of the episode: work nearer the body (bring the pillow or case closer first)

- left: 2.2-13.6 s hem (6 pts, release); 16.6-26.4 s hem (6 pts, release); 29.4-38.0 s hem (6 pts, release); 41.0-50.0 s hem (6 pts, release); 53.1-61.7 s hem (6 pts, release); 64.8-73.2 s hem (6 pts, release)
- right: 7.4-11.4 s pillow (1 pts, release); 20.2-24.2 s pillow (1 pts, release); 32.6-35.8 s pillow (1 pts, release); 44.4-47.8 s pillow (1 pts, release); 56.4-59.5 s pillow (1 pts, release); 68.0-71.0 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 6.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 2: case_on (case_on_strokes)
  - 10.7 s: stepped to +0.08 m (asked +0.08)
  - 11.3 s: stroke 1: mouth hem 6, push pillow, reach, depth 0.082 m, inside 0.25 area 0.233, gap 0.158 carry 0.047
  - 15.3 s: pillow at the edge of reach
  - 23.5 s: stepped to +0.16 m (asked +0.16)
  - 24.1 s: stroke 2: mouth hem 6, push pillow, reach, depth 0.138 m, inside 0.42 area 0.35, gap 0.156 carry 0.030
  - 28.1 s: pillow at the edge of reach
  - 35.1 s:   the case slid 0.033 m: pulled back
  - 35.7 s: stroke 3: mouth hem 6, push pillow, done, depth 0.180 m, inside 0.50 area 0.5, gap 0.151 carry 0.027
  - 47.1 s:   the case slid 0.042 m: pulled back
  - 47.7 s: stroke 4: mouth hem 6, push pillow, done, depth 0.252 m, inside 0.67 area 0.667, gap 0.150 carry 0.025
  - 58.83 s:   the case slid 0.026 m: pulled back
  - 59.43 s: stroke 5: mouth hem 6, push pillow, done, depth 0.335 m, inside 0.83 area 0.833, gap 0.146 carry 0.020
  - 70.37 s:   the case slid 0.024 m: pulled back

## 20261104-052743-case_on-s4

**What happened**
- success at 57.867 s

**What went well**
- reached the goal at 57.867 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #2 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- at the robot's full reach for right 11% of the episode: work nearer the body (bring the pillow or case closer first)

- left: 2.2-12.4 s hem (6 pts, release); 15.4-25.1 s hem (6 pts, release); 28.2-37.1 s hem (6 pts, release); 40.2-48.3 s hem (6 pts, release); 51.4-61.1 s hem (6 pts, release)
- right: 7.4-10.2 s pillow (1 pts, release); 19.1-22.9 s pillow (1 pts, release); 31.4-34.9 s pillow (1 pts, release); 43.4-46.1 s pillow (1 pts, release); 54.6-58.9 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 6.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 3: case_on (case_on_strokes)
  - 10.1 s: stroke 1: mouth hem 6, push pillow, done, depth 0.051 m, inside 0.17 area 0.167, gap 0.159 carry 0.047
  - 22.83 s: stroke 2: mouth hem 6, push pillow, done, depth 0.107 m, inside 0.42 area 0.283, gap 0.152 carry 0.034
  - 34.27 s:   the case slid 0.053 m: pulled back
  - 34.87 s: stroke 3: mouth hem 6, push pillow, done, depth 0.217 m, inside 0.58 area 0.567, gap 0.146 carry 0.028
  - 46.07 s: stroke 4: mouth hem 6, push pillow, done, depth 0.285 m, inside 0.75 area 0.75, gap 0.148 carry 0.023
  - 58.2 s:   the case slid 0.030 m: pulled back
  - 58.8 s: stroke 5: mouth hem 6, push pillow, done, depth 0.369 m, inside 0.92 area 0.917, gap 0.145 carry 0.020
  - 64.8 s: done: SUCCESS

## 20261104-053041-case_on-s6

**What happened**
- success at 59.933 s

**What went well**
- reached the goal at 59.933 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- a grip pulled near its limit (59 N of 60): pull slower or with a second hand

- left: 2.2-12.4 s hem (6 pts, release); 15.4-26.0 s hem (6 pts, release); 29.0-38.6 s hem (6 pts, release); 41.7-50.3 s hem (6 pts, release); 53.4-62.8 s hem (6 pts, release)
- right: 7.5-10.2 s pillow (1 pts, release); 20.0-23.8 s pillow (1 pts, release); 32.2-36.4 s pillow (1 pts, release); 44.9-48.1 s pillow (1 pts, release); 56.6-60.6 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 6.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 4: case_on (case_on_strokes)
  - 10.17 s: stroke 1: mouth hem 6, push pillow, done, depth 0.046 m, inside 0.25 area 0.183, gap 0.158 carry 0.047
  - 23.7 s: stroke 2: mouth hem 6, push pillow, done, depth 0.090 m, inside 0.33 area 0.267, gap 0.136 carry 0.024
  - 35.77 s:   the case slid 0.027 m: pulled back
  - 36.37 s: stroke 3: mouth hem 6, push pillow, done, depth 0.187 m, inside 0.50 area 0.5, gap 0.147 carry 0.030
  - 47.43 s:   the case slid 0.031 m: pulled back
  - 48.03 s: stroke 4: mouth hem 6, push pillow, done, depth 0.282 m, inside 0.75 area 0.7, gap 0.145 carry 0.023
  - 59.97 s:   the case slid 0.020 m: pulled back
  - 60.57 s: stroke 5: mouth hem 6, push pillow, done, depth 0.342 m, inside 0.92 area 0.883, gap 0.147 carry 0.020
  - 66.57 s: done: SUCCESS

## 20261104-053343-case_on-s8

**What happened**
- success at 55.8 s

**What went well**
- reached the goal at 55.8 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped
- best stroke: #1 (+0.25); median per stroke +0.167

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it

- left: 1.8-11.5 s hem (6 pts, release); 14.6-24.2 s hem (6 pts, release); 27.3-36.1 s hem (6 pts, release); 39.2-47.8 s hem (6 pts, release); 50.8-59.0 s hem (6 pts, release)
- right: 6.6-9.3 s pillow (1 pts, release); 18.2-22.0 s pillow (1 pts, release); 30.5-33.9 s pillow (1 pts, release); 42.4-45.6 s pillow (1 pts, release); 54.0-56.8 s pillow (1 pts, release)
- bot strategy case_on_strokes with {'stroke': 0.1, 'guard': 0.8, 'lift_to': 0.78, 'shake': 0.03, 'lay': 0.14, 'strokes': 14.0, 'draw': 0.0, 'push_in': 0.06, 'mouth': 0.1, 'mouth0': 0.1, 'lead': 0.12, 'lift_end': 0.03, 'carry': 1.0, 'carry_h': 0.08, 'hang_at': 0.0, 'hang_to': 0.72, 'pin_in': 0.13, 'step_side': -0.09, 'follow': 0.0, 'carry_tilt': 6.0, 'adapt': 1.0, 'gap': 0.14, 'clear': 0.015, 'mouth_max': 0.2, 'unslide': 1.0, 'tilt_max': 10.0, 'step_on_reach': 0.08}:
  - 0.0 s: episode 5: case_on (case_on_strokes)
  - 9.23 s: stroke 1: mouth hem 6, push pillow, done, depth 0.076 m, inside 0.25 area 0.25, gap 0.158 carry 0.047
  - 21.97 s: stroke 2: mouth hem 6, push pillow, done, depth 0.127 m, inside 0.42 area 0.367, gap 0.158 carry 0.030
  - 33.23 s:   the case slid 0.044 m: pulled back
  - 33.83 s: stroke 3: mouth hem 6, push pillow, done, depth 0.183 m, inside 0.58 area 0.533, gap 0.147 carry 0.028
  - 44.9 s:   the case slid 0.026 m: pulled back
  - 45.5 s: stroke 4: mouth hem 6, push pillow, done, depth 0.300 m, inside 0.83 area 0.767, gap 0.149 carry 0.024
  - 56.7 s: stroke 5: mouth hem 6, push pillow, done, depth 0.378 m, inside 0.92 area 0.917, gap 0.148 carry 0.020
  - 62.67 s: done: SUCCESS

## 20261104-053624-case_on-s10

**What happened**
- success at 125.033 s

**What went well**
- reached the goal at 125.033 s: keep this strategy and its settings
- the pillow stayed on the bed (≥ 100%)
- no grip slipped

**Improve next version**
- the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays flat and the pillow slides in over it
- at the robot's full reach for left 73%, right 65% of the episode: work nearer the body (bring the pillow or case closer first)

- left: 2.4-14.0 s hem (6 pts, release); 17.0-26.7 s hem (6 pts, release); 29.8-39.5 s hem (6 pts, release); 42.7-52.8 s hem (6 pts, release); 56.3-66.8 s hem (6 pts, release); 70.4-79.2 s hem (6 pts, release); 82.2-91.2 s hem (6 pts, release); 94.2-103.6 s hem (6 pts, release); 106.8-116.3 s hem (6 pts, release); 119.4-128.2 s hem (6 pts, release); 131.2-140.5 s hem (6 pts, release)
- right: 7.8-11.8 s pillow (1 pts, release); 20.2-24.5 s pillow (1 pts, release); 33.0-37.3 s pillow (1 pts, release); 45.9-50.6 s pillow (1 pts, release); 59.9-64.6 s pillow (1 pts, release); 73.6-77.0 s pillow (1 pts, release); 85.6-89.0 s pillow (1 pts, release); 97.5-101.4 s pillow (1 pts, release); 110.3-114.1 s pillow (1 pts, release); 122.6-126.0 s pillow (1 pts, release); 134.4-138.3 s pillow (1 pts, release)
- bot strategy None with None:

## Across episodes

- 6/6 succeeded

**Top improvements for the next version**
- 6×: the opening hold took both layers
- 3×: a grip pulled near its limit
- 2×: at the robot's full reach for right #% of the episode
- 1×: at the robot's full reach for left #%, right #% of the episode

**Best episode**: 20261104-052057-case_on-s0 (0.0 → best 1.0)

Bot log (tail):

```
[ 100.2s inside 0.75 on_bed 1.00] stepped to +0.40 m (asked +0.40)
[ 100.8s inside 0.75 on_bed 1.00]   the case slid 0.039 m: pulled back
[ 101.4s inside 0.75 on_bed 1.00] stroke 8: mouth hem 6, push pillow, reach, depth 0.270 m, inside 0.75 area 0.75, gap 0.141 carry 0.020
[ 113.0s inside 0.75 on_bed 1.00] stepped to +0.40 m (asked +0.40)
[ 113.4s inside 0.75 on_bed 1.00]   the case slid 0.026 m: pulled back
[ 114.0s inside 0.75 on_bed 1.00] stroke 9: mouth hem 6, push pillow, reach, depth 0.291 m, inside 0.75 area 0.75, gap 0.144 carry 0.020
[ 125.3s inside 0.92 on_bed 1.00] stepped to +0.40 m (asked +0.40)
[ 125.9s inside 0.92 on_bed 1.00] stroke 10: mouth hem 6, push pillow, reach, depth 0.345 m, inside 0.92 area 0.85, gap 0.144 carry 0.020
[ 137.1s inside 1.00 on_bed 1.00] stepped to +0.40 m (asked +0.40)
[ 137.6s inside 1.00 on_bed 1.00]   the case slid 0.034 m: pulled back
[ 138.2s inside 1.00 on_bed 1.00] stroke 11: mouth hem 6, push pillow, reach, depth 0.439 m, inside 1.00 area 1.0, gap 0.142 carry 0.020
[ 144.2s inside 1.00 on_bed 1.00] done: SUCCESS
[ 144.3s inside 1.00 on_bed 1.00] saved 20261104-053624-case_on-s10
BATCH DONE
```
