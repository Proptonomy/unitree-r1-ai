"""Two single-pillow scenes on a small single bed (1.0 x 2.0 m), the robot standing at the bed's long (west) side,
facing it, square to the pillow, within reach of all of it (from the foot the far end of the pillow was 0.6-0.75 m
away, out of the R1's reach: measured). It starts on that spot: walking up to the bed stopped 0.19 m short (walk_to's
"close enough") and added nothing.

  pillow_off  one pillow in a dirty (greyish) pillowcase, fully on, lying along the bed, the case's opening toward the
              foot (the robot's right): take the case off, the pillow stays on the bed. Method (as in the hotel
              videos, the hands move apart along the pillow): the left hand takes the case near its closed end and
              draws it toward the head, the right holds the pillow near the opening and draws it toward the foot;
              let go, take new holds, again.
  pillow_on   a bare pillow and a clean (blue) pillowcase lie end to end along the bed in front of the robot, the
              case's opening facing the pillow's end: put the case on. Method (on_mode pull_over): the right hand
              lifts the case's top layer at the opening (opens it), the left holds the pillow still, and the right
              draws the open mouth over the pillow's end, a stroke at a time (best so far 42-67 % in, dex3; pushing
              the pillow into the held-open case instead reached 33 %). Not solved yet.

    .venv/bin/python worker.py '{"task": "pillow_off", "robot": "r1"}'
"""

from __future__ import annotations

import dataclasses
import os

import mujoco
import numpy as np

import apartment as A
import bags
import linen as L
from sim import Fell, Sim

SMALL = dataclasses.replace(A.L, bed_size=(1.0, 2.0))
DIRTY = (0.55, 0.53, 0.48, 1.0)       # a used, greyish-yellow case
CLEAN = (0.45, 0.62, 0.86, 1.0)       # a fresh blue case
PARAMS = {
    "stand_back": (0.22, (0.12, 0.35)),   # m from the robot's base to the mattress edge
    "in_x": (0.25, (0.1, 0.4)),          # m from the mattress edge to the pillow's centre line (0.17-0.2: at the edge,
    # where the user works with it, right in front: the G1's hand stopped 0.25 m short of a pillow centred 0.25 in)
    "hold_dy": (0.0, (-0.2, 0.3)),        # pillow_on: m from the pillow's centre (toward the head) where the left hand holds it
    "take_in": (0.12, (0.0, 0.3)),         # pillow_off: m in from the case's closed end where the left hand takes it
    "hold_in": (0.12, (0.05, 0.35)),      # pillow_off: m in from the pillow's foot end where the right hand holds it
    "reach_dy": (0.3, (0.15, 0.45)),      # pillow_off: holds no further than this to either side of the robot
    "pull": (0.25, (0.1, 0.45)),          # m per stroke: the case toward the head (off) / the pillow in (on)
    "push": (0.2, (0.0, 0.35)),           # pillow_off: m the right hand draws the pillow toward the foot per stroke
    "lift": (0.06, (0.0, 0.15)),
    "grip_r": (0.26, (0.06, 0.32)),       # the case's grid is ~10 cm: a 0.15 m grip caught 0-3 points (measured)
    "max_pts": (10, (2, 16)),
    "on_dy": (-0.15, (-0.35, 0.1)),
    "on_mode": ("pull_over", ["push", "pull_over", "lift_pull", "honest_pull", "human", "drape", "stuff", "liftdrop", "liftdrop2"]),
    "ld_box": (0.05, (0.0, 0.08)),
    "ld_free_case": (0, (0, 1)),          # liftdrop2: let go of the case (not the pillow) at the top, shake, then lay down
    "ld_lay_s": (1.2, (0.5, 4.0)),        # liftdrop2: seconds to lay the pillow back down        # liftdrop2: half size of the palm-sized case grip at each corner
    "ld_back": (0.06, (0.02, 0.15)),      # liftdrop: m in from the pillow's covered end where it is held
    "ld_lift": (0.35, (0.15, 0.6)),       # liftdrop: m above the mattress the held end is lifted to
    "ld_shakes": (3, (0, 6)),
    # shake strokes: half-amplitude (m) and down/up stroke times (s). Default the old +-3 cm at ~3 Hz; the YouTube
    # put-ons (tools/video_collect/arm_targets.py, docs/human-demos.md) tug both hands in phase, 12-16 cm strokes at
    # ~1.2 Hz (0.4 s a stroke), peak ~1 m/s
    "ld_shake_amp": (0.03, (0.01, 0.1)),
    # liftdrop2: once lifted, stand up to this base height (0 = stay crouched) and this torso pitch, so the held end
    # rises with the body (the humans hold the pillow upright at chest height; the crouched G1's arms lift it 0.21 m)
    "ld_stand": (0.0, (0.0, 0.74)),
    "ld_relatch": (0, (0, 1)),
    # liftdrop2: side-step first when the held end is more than this far to the side of the base (after a tent start
    # the case's closed end lay ~0.5 m to the side: no corner reached, batch 91); 0 = never
    "ld_follow": (0.0, (0.0, 0.5)),
    # lay down along an arc round the pillow's resting end (straight down slid that end 6-13 cm out along the mattress,
    # out of the case's mouth, which the mattress held: bare_m 0.13 after every lay-down, batch 57)
    "ld_lay_arc": (0, (0, 1)),            # liftdrop2: grab the case again (box grip) before laying the pillow down
    # after the lift-drop: up to ld_tuck tugs of the mouth's top edge out over the pillow's bare end, ld_tuck_step each
    # (the YouTube put-ons end so: "lay_tuck", 0.11-0.15 m strokes); the other hand holds the pillow still
    "ld_tuck": (0, (0, 6)),
    # after the lift-drop: up to ld_push strokes: one hand holds the case's closed end (palm-sized box grip), the other
    # holds the pillow's bare mouth end (honest hold) and pushes it ld_push_step into the case. Lifted, the mouth end
    # rests on the mattress, which stops the case 0.13 m short of it (batches 57-58, the arc lay-down did not help)
    "ld_push": (0, (0, 6)),
    # before the push: up to ld_square drags (10 cm each, a new hold each) that bring the pillow square to the bed's
    # edge and as near as the bed allows (the bare end lay 0.9-1.0 m ahead of the base, the hand reaches 0.6:
    # batch 61). 0 = off
    "ld_square": (0, (0, 12)),
    "ld_square_each": (0, (0, 1)),
    # liftdrop2 from a flat case (the swap, or pillow_on not started): drape strokes until the case covers this much,
    # then lift-drops (the lift-drop needs the case's closed end over the pillow's end: every pass started there)
    "drape_until": (0.3, (0.05, 0.8)),
    # the swap: after the take-off, drag the bare pillow (two hands, 10 cm moves) to the put-on's start: its centre
    # in_x from the mattress edge, its end GAP from the clean case's mouth (the take-off left it 0.15-0.35 m deeper)
    "swap_place": (0, (0, 1)),
    "swap_teleport": (0, (0, 1)),         # test only: the pillow put at the put-on's start by hand after the take-off
    # a case lying apart turns with the pillow (and is moved in to stay on the mattress), or (0) lies square to the bed
    "case_turn": (1, (0, 1)),
    # the drag holds no weight, so it needs no full crouch (crouched 0.435 m from the edge the hands stopped 0.24-0.33 m
    # short, batch 95; at height 0.62 the descent shoved the pillow 9 cm a hold, at 0.56 about 3, batch 97): stand this
    # far from the mattress edge, at this height, leaning `lean`, between the pillow (0) and its goal (1) along the bed
    "place_at": (0.10, (-0.05, 0.4)),
    "place_h": (0.56, (0.52, 0.74)),
    "place_mid": (0.5, (0.0, 1.0)),
    # the straight pull: hold this far toward the robot of the centre line, the hands this share of the half length apart
    "place_near": (0.10, (0.0, 0.14)),
    "place_g": (0.25, (0.1, 0.6)),
    # done within place_x2 of the goal's depth, place_yaw of square, 4 cm along the bed
    "place_x2": (0.04, (0.0, 0.2)),
    "place_x1": (0.12, (0.0, 0.3)),       # the straight pull stops this far short of the goal's depth until it is square
    "place_yaw": (10.0, (2.0, 30.0)),
    "place_pivot_g": (0.6, (0.2, 0.9)),   # the pivot's hold along the pillow, share of the half length
    "place_press": (0.0, (0.0, 0.03)),    # m below the pillow's top the hand first comes down to (then lower until in contact)
    "place_steps": (22, (1, 40)),
    # the grip while placing: anchored at the hand, torque scale of the weld (1: the old rigid lock to the wrist, its
    # anchor at the pillow's centre; 0.01: nearly a pivot, as a palm on a soft pillow)
    "place_ts": (0.02, (0.0, 1.0)),
    "place_anchor": (1, (0, 1)),
    "place_restep": (0.0, (0.0, 0.3)),    # before a hold, step along the bed if this far from over the pillow (0: off)
    "mj_memory_mb": (0, (0, 2048)),        # MuJoCo arena in MB (0: MuJoCo's own size; read by Sim)
    "grip_soft": (0.0, (0.0, 1.0)),       # s, the time constant of a hold on the pillow (0: the stiff 0.02): the give of fingers on something soft
    "grip_slip_nm": (1e9, (0.1, 1e9)),    # a hold also lets go above this torque about the hand (N m)
    "case_margin": (0.02, (0.0, 0.2)),    # m the flat case's edge lies in from the mattress edge
    # a pillow that can buckle: three hinged sections, spring N m/rad (0: the rigid block) and damping
    "pillow_k": (0.0, (0.0, 50.0)),
    "pillow_b": (0.2, (0.0, 5.0)),
    # the put-on's start: this far in from the mattress edge. in_x is where the cased pillow starts the swap: at the
    # edge too (0.17) the take-off threw it off the bed (batch 118, seeds 2, 3), and nobody leaves a pillow there
    "place_in_x": (0.0, (0.0, 0.3)),      # 0: the same as in_x
    # hands lifted this far clear of the pillow before the body stands, crouches or the arms go home (held at x 1.37,
    # the pillow was knocked to 1.29 on the withdraw and 1.22 in the next crouch, and fell: batch 118, seed 1). 0: off
    "hands_clear": (0.0, (0.0, 0.4)),
    "grip_slip_n": (80.0, (1.0, 200.0)),  # a hold on a rigid thing lets go above this force (sim.TOOL_SLIP_N)
    "place_pull_rigid": (0, (0, 1)),      # the straight pull grips with the rigid lock, the final hold with place_flat
    # aim this far past the goal toward the mouth: the put-on fails from further away (5-10 cm: cover 0) and passes from
    # nearer (10 cm: pass, batch 106); the placement's own error is about 4 cm the bad way (batch 107)
    "place_bias": (0.0, (-0.1, 0.15)),
    "tent_steer": (0.0, (0.0, 1.5)),      # tent feed: gain of the pull toward the mouth's depth, at most 5 cm a feed
    "tent_flat": (0, (0, 1)),             # tent feed: the held pillow stays flat and may twist under the hand
    "tent_ko": (0, (0, 1)),               # tent feed: the IK also keeps the held pillow's up axis (no fight with the wrist)
    "tent_track": (0, (0, 4)),            # tent feed: up to this many extra moves until the pillow itself has gone 10 cm
    "tent_draw": (0.0, (0.0, 0.1)),       # tent feed: the mouth hand also moves this far toward the pillow in each feed
    "tent_center": (0.0, (0.0, 1.5)),     # tent feed: gain of the mouth hand's move across the bed to keep the mouth over the pillow, at most 3 cm a feed
    "tent_shove": (0, (0, 1)),            # tent feed: no hold, the open hand pushes the pillow's back end, by contact alone
    "tent_shove_gap": (0.06, (0.0, 0.15)),  # m behind the pillow's end the grasp point starts
    "tent_shove_z": (0.0, (-0.05, 0.08)),   # m above the pillow's centre height the hand pushes
    "tent_shove_dx": (0.0, (0.0, 0.15)),  # m toward the robot from the pillow's centre line the hand pushes (reach: batch 137 pushed at x 1.45 and the arm stopped 13-18 cm high)
    "tent_shove_settle": (0.0, (0.0, 1.5)),
    "tent_shove_back": (0, (0, 1)),        # tent_shove with the back of the hand turned to the pillow's end (the palm can't
                                           # face it: 63-68 deg off, or 16-24 cm short; the back: 1-9 deg, 2-10 cm)
    "tent_shove_deep": (0, (0, 1)),        # the push goes on until the pillow is in to the closed end (cover 0.85, bare end
                                           # 4 cm: the pass bar), not tent_stop: covered, it stopped ~30 cm short (batch 147)
    "tent_shove_edge": (0, (0, 1)),        # with tent_shove_back: the little-finger edge faces the push instead of the back of
                                           # the hand (fingers run index +z to little -z in both grasp frames, measured)
    "tent_shove_w": (0.2, (0.0, 1.0)),     # weight of that turn against the hand's position in the arm IK
    "tent_shove_late": (0, (0, 1)),        # turn the hand only once it is down behind the pillow (held turned on the way
                                           # over, it stopped on the pillow's top when the pillow lay deep: batch 143)
    "tent_shove_after": (0, (0, 12)),      # hold feeds, then the push (tent_shove's settings) for the rest: by the stall the
                                           # pillow's back end is in front of the robot, where the turned hand reaches (0: off)
    "tent_shove_stall": (0.0, (0.0, 0.1)), # also switch to the push when a hold feed advanced the pillow less than this (m)
    "tent_stand_dy": (0.0, (0.0, 0.3)),    # tent: the robot first steps this far along the bed toward the pillow's back end
                                           # (the turned hand stopped 25 cm short of it, about 45 cm to the robot's side: batch 144)
    "tent_shove_pre": (0.0, (0.0, 0.2)),   # m further behind the start the hand comes down, then slides forward to it  # s of a second descent onto the start point before pushing
    "tent_clear": (0.06, (0.0, 0.25)),    # tent: how high the hands pass over: at 0.06 they push the pillow 6-22 cm across the bed before the feed starts (batch 136)
    "tent_park": (0.0, (0.0, 0.3)),       # tent: before the pinch the pillow hand goes this far above the pillow's top (0: stays down): the pinch still shifts the pillow up to 13 cm with tent_clear 0.14 (batch 137)
    "tent_first": (0, (0, 1)),            # tent: tent_draw and tent_stop only in the swap's first tent round (later rounds repeated and lost cover: batch 139)
    "tent_stop": (0.0, (0.0, 1.0)),       # tent feed: at this cover the mouth hand stops drawing, and two feeds later the feeding ends (0: all tent_pushes)
    "place_flat": (0, (0, 1)),            # the held pillow stays flat and may twist under the hands (_flat_hook)
    "place_clear": (0.06, (0.02, 0.3)),   # m the hands travel above the pillow before coming down on it
    "place_friction": (0, (0, 1)),        # 1: no weld, the hands drag by contact friction alone (needs place_press)
    "place_noise_xy": (0.0, (0.0, 0.05)), # the robot's estimate of the pillow: m and deg of error (one sigma)
    "place_noise_yaw": (0.0, (0.0, 15.0)),
    # pillow_on tolerance tests, no randomization: the bare pillow this far off its place at the start (deg, m along)
    "test_yaw": (0.0, (-90.0, 90.0)),
    "test_dy": (0.0, (-0.4, 0.4)),
    # "drag": holds and let-gos (straight pull, pivot, tow); "hold": straight pull until within place_x1 of the goal's
    # depth, then one continuous two-handed hold moves it rigidly to its pose (lifted place_lift: the humans lift)
    "place_mode": ("drag", None),
    "place_lift": (0.0, (0.0, 0.15)),
    "place_g2": (0.5, (0.1, 0.8)),        # hold mode: hands this share of the half length from the centre
    "place_near2": (0.03, (0.0, 0.14)),   # hold mode: hold this far toward the robot of the centre line
    # pillow_place: the bare pillow starts this far from the goal (m in, m along, deg), as the take-off leaves it
    "from_dx": (0.19, (-0.1, 0.4)),
    "from_dy": (-0.12, (-0.4, 0.4)),
    "from_yaw": (31.0, (-180.0, 180.0)),
    # liftdrop2: let go of the case at the top only if it covers at least this much in the air (a barely started
    # case, cover 0.1, let go slid straight off: batch 68); below it the case stays held through the lay-down
    "ld_free_min": (0.0, (0.0, 1.0)),
    # how the flat case is started: "drape" (the mouth carried over the pillow lying on the bed: cover <= 0.13), or
    # "lift" (the user's "insert the end": one hand holds the pillow and lifts it st_raise off the bed, the other
    # carries the mouth's top layer over its end, st_over onto it, in 10 cm moves; the bottom layer stays under)
    "start_mode": ("drape", ["drape", "lift", "corner", "tent"]),
    "tent_pushes": (3, (1, 12)),           # tent start: 10 cm feeds of the pillow per held mouth
    "tent_lift": (0.04, (0.0, 0.1)),
    "tent_near": (0.0, (0.0, 0.2)),
    # tent: 1 = the mouth hand's point is held fixed while the pillow hand reaches (both arms on one waist: the pillow
    # hand then stopped 0.1-0.2 m short, batches 81-83); 0 = its arm keeps its joint pose and rides with the torso
    "tent_keep": (1, (0, 1)),
    "tent_mouth_h": (0.05, (0.0, 0.25)),
    # tent: the pillow hand holds this far behind the pillow's middle (toward its rear end). Behind the middle by 0.06
    # the hold point travelled with the pillow away from the right shoulder: the hand moved ~4 cm a 10 cm feed
    # (reach limited), batch 92
    "tent_back": (0.06, (0.0, 0.24)),
    # tent: 1 = finish with tent strokes too (more feeds close the bare end); the lift-drop after a tent that had the
    # case fully on lost it in 3 of 4 runs (cover 1.0 -> 0.72, 0.03, 0.0, batch 94)
    "tent_finish": (0, (0, 1)),  # tent: the mouth's top layer held this far above the pillow's top      # tent: hold the pillow and pinch the mouth this far toward the robot of centre      # tent start: how far the pillow is lifted off the case's bottom layer to feed it
    "cs_carry": (0.15, (0.05, 0.3)),      # corner start: how far the pillow's end is carried over the case's bottom layer
    "st_raise": (0.10, (0.03, 0.25)),
    "st_over": (0.15, (0.05, 0.3)),        # square before every lift-drop stroke too, not only before the push
    "ld_push_step": (0.08, (0.03, 0.15)),
    "ld_tuck_step": (0.08, (0.03, 0.15)),
    # liftdrop2: 2 = both corners; "left"/"right" = that hand alone at its corner (the pillow hangs from one corner,
    # tilted up like AMXcY's lift by the covered end: the first put-on pass held one corner, 2026-11-07)
    "ld_hands": ("2", ["2", "left", "right"]),
    "ld_stand_pitch": (0.0, (-0.2, 0.4)),
    "ld_shake_up_s": (0.15, (0.1, 0.8)),
    "ld_shake_down_s": (0.15, (0.1, 0.8)),
    "ld_tugs": (3, (0, 6)),               # liftdrop: 10 cm tugs of the mouth down along the pillow
    "started_frac": (0.0, (0.0, 0.9)),    # on_started: how much of the pillow the started case covers (0: the spec's)
    "stuff_step": (0.1, (0.03, 0.2)),
    "stuff_hold": ("entering", ["entering", "exposed"]),  # stuff: hold the pillow by its entering end or its bare end
    "on_started": (0, (0, 1)),            # pillow_on: start with the case already started over the pillow     # stuff: m the held pillow is fed into the case per stroke
    "stuff_back": (0.08, (0.03, 0.25)),   # stuff: m behind the pillow's entering end where the hand holds it
    "stuff_squeeze": (0.02, (0.0, 0.05)), # stuff: m the hand presses the pillow down before holding it
    "stuff_mouth": (0.05, (0.0, 0.2)),    # stuff: m above the pillow's top the mouth's top layer is held
    "drape_dy": (0.15, (0.0, 0.3)),       # drape: m the lifted mouth is carried over the pillow per stroke
    "drape_press": (0.02, (0.0, 0.05)),
    "finish_at": (0.0, (0.0, 0.9)),       # drape: from this much on, push the held pillow deeper while the closed end
                                          # is held still (0: drape only)
    "finish_step": (0.08, (0.03, 0.15)),
    "finish_hold": ("closed", ["closed", "mouth"]),  # finish: what the left hand holds still
    "finish_hold_dy": (-0.15, (-0.25, 0.0)),  # finish: where on the pillow (from its centre) the right hand holds it
    "drape_low_after": (0.0, (0.0, 0.8)), # drape: once this much is on, lift the mouth only drape_low above the pillow
    "drape_low": (0.05, (0.02, 0.15)),   # drape: m the right hand presses on the pillow's far end (0: no press)
    "face_yaw": (0.0, (0.0, 1.2)),        # human: rad the robot turns toward the bed's head before the put-on
    "mouth_box": (0.0, (0.0, 0.06)),      # put-on: take the opening's top layer along +-this much of the edge (a hand's
                                          # width: Dex5 ~0.09 m) instead of the points within contact_r of one spot
    "ease_press": (0.0, (0.0, 0.03)),     # m the hand eases up after the contact press, before the pillow is held
    "keep_heading": (0, (0, 1)),          # hold the held pillow's long axis where it pointed when taken
    "pillow_share": (0.5, (0.0, 1.0)),    # human: share of each step the pillow moves toward the case (the rest: the
                                          # case's mouth drawn over the pillow toward the pillow hand)
    "pull_total": (0.5, (0.2, 0.8)),      # honest_pull: m the case's opening is drawn over the pillow per stroke
    "on_bring": (0, (0, 1)),              # honest_pull: 1 = first drag the pillow (and the case's opening) near
    "pillow_margin": (0.19, (0.05, 0.25)),  # on_bring: m from the mattress edge to the pillow's centre at least (0.19 =
                                          # its half width + 3 cm; less lets it hang over the edge a little, its centre
                                          # of mass still on the bed: with 0.19 it stays 0.57 m ahead of the robot)
    "bring_y": (1, (0, 1)),               # on_bring: also drag sideways (the right arm hardly moves across the body:
                                          # 1 cm per 10 cm commanded, measured 2026-11-07; toward the robot: 8.5 cm)
    "want_px": (0.5, (0.35, 0.7)),        # on_bring: the pillow's centre this far ahead of the base (if the bed allows)
    "want_py": (-0.08, (-0.3, 0.3)),      # on_bring: and this far to the side (+ = the robot's left)
    "on_dir": ("pull", ["pull", "push"]),  # honest_pull: draw the case over the pillow, or push the pillow into the held mouth
    "on_step": (0.1, (0.05, 0.2)),        # honest_pull: m per move before a new hold (the user's 10 cm rule)
    "on_lift": (0.08, (0.02, 0.25)),      # honest_pull: m above the mattress the opening's top layer is held  # pillow_on: push the pillow into the held-open case, or hold the
                                          # pillow still and pull the opened case over it
    "on_shift": (0.3, (0.0, 0.5)),        # pillow_on: m the pillow, case and robot sit further toward the head (the pull
                                          # draws the pillow toward the foot: 0.33 m from the edge it went off, measured)
    "clear": (0.12, (0.05, 0.2)),         # pillow_on lift_pull: m the empty hands pass over the pillow (at 0.05 an open
                                          # hand swept it 0.25 m aside, measured)
    "raise": (0.1, (0.0, 0.25)),          # lift_pull: m the held pillow is raised off the bed (its end in the air)
    "mouth": (0.25, (0.1, 0.4)),          # lift_pull: m the opening's top layer is lifted above the bed
    "above": (0.07, (0.02, 0.15)),        # pillow_on: m above the flat case's opening the hand closes (the grip's
                                          # radius reaches down): at 2 cm the open five-finger hand's fingertips
                                          # jammed into the mattress and shoved the robot 0.6 m back (measured)       # pillow_on: the robot's spot from the junction (toward the pillow: < 0)
    "strokes": (5, (2, 10)),
    # pillow_off, off_mode reach_in (passed first in Isaac on the H2, sim/isaac): the left hand holds both layers near
    # the closed end, the right takes the pillow deep inside the case (the hands pass through cloth here) and draws it
    # all the way out toward the foot in one long stroke
    "off_mode": ("apart", ["apart", "reach_in", "lift"]),
    "lift_to": (0.62, (0.4, 0.8)),        # pillow_off lift: m above the mattress the case's closed end is lifted to
    "lift_waist": (1, (0, 1)),            # pillow_off lift: lean with the waist while lifting (0: arms only)
    "lift_second": (1, (0, 1)),           # pillow_off lift: the second hand joins in the air (0: one arm only)
    "lift_toward": (0.02, (0.0, 0.08)),   # pillow_off lift: m each 10 cm step comes back toward the robot (close to
                                          # the body: lifting the cased pillow at arm's length tilted the robot 12 deg
                                          # and its balance reflex let go, measured)
    "case_mu": (0.8, (0.2, 0.8)),
    # the case's size against the pillow (m added to width, length). The fluffy pillow's girth (~0.9 m) is more than the
    # case's (0.80): it can only be squeezed in. Real cases are made a few cm larger than the pillow; flat-case
    # starts never passed cover 0.13 (batches 67-76), so the size is a candidate for "too much force" (the user)
    "case_w_d": (0.0, (-0.05, 0.2)),
    "case_l_d": (0.0, (-0.05, 0.2)),         # the case's friction (linen.CASE_FRICTION)
    "edge_tc": (0.008, (0.008, 0.02)),    # the case's edge-constraint time constant (bags.EDGE_SOLREF)
    "pillow_dy": (0.3, (0.0, 0.5)),       # reach_in: m the pillow (and robot) sit further toward the head, so the
                                          # pillow is still on the bed after coming out
    "deep": (0.2, (0.0, 0.3)),            # reach_in: m from the pillow's centre toward the closed end where it is taken
    "pull_out": (0.65, (0.3, 0.8)),       # reach_in: m the pillow is drawn toward the foot
    "hold_case": (0.1, (0.0, 0.3)),       # reach_in: m the left hand draws the case toward the head meanwhile
    "contact_r": (0.05, (0.0, 0.3)),     # m: a grip takes only cloth points this close to the hand (what the fingers
                                          # touch); 0 = the old reach-radius grip (grip_r), which held the case by
                                          # points 20+ cm from the hand
    "lift_dy": (0.0, (0.0, 0.3)),         # lift: m the robot stands further toward the head, nearer the closed end
                                          # (square to the pillow's middle the hand stopped 14 cm short of it)
    "press_tries": (3, (1, 6)),           # lift: tries to get the hand onto the closed end, 1 cm lower each
    "approach": (0, (0, 1)),              # lift: 1 = before going down, step (GR00T's walking policy) to the spot the
                                          # passing runs stood on, relative to the case's closed end: base_dx behind
                                          # it and base_dy beside it, no nearer the bed than 0.145 m (0.10 m: the
                                          # robot hit the frame and fell). The fixed crouch then fits wherever the
                                          # pillow lies (fixed posture from a fixed start: 6/7 at 0.15 m, 1/12 at
                                          # 0.13-0.22 m; growing the crouch and lean instead: 5/37, 10 falls)
    "posture_ramp": (0.0, (0.0, 3.0)),    # s to blend into the crouch (0: at once)
    "crouch_at": (0.0, (0.0, 0.5)),       # m from the mattress edge the robot steps to before it crouches (0: where
                                          # it is); reposition then brings the pillow to it
    "reposition": (0, (0, 1)),            # lift: 1 = first move the pillow (10 cm drags, a new hold each) until the
                                          # take point is want_dx ahead of the base and want_dy to the side
    "want_dx": (0.42, (0.3, 0.55)),       # where the passing runs had the take point: 0.39-0.47 ahead,
    "want_dy": (0.2, (0.0, 0.35)),        # 0.19-0.22 to the side (approached events, 2026-11-06)
    "repos_steps": (4, (1, 8)),
    "pillow_contact": (0.03, (0.0, 0.1)), # m: the hand must be this close to the pillow (through the case) to hold it
    "take_at": ("middle", ["middle", "near_corner"]),   # lift: where on the closed end the hand takes the case
    "corner_in": (0.06, (0.0, 0.15)),     # near_corner: m in from the corner along the seam
    "hands_up": (0.35, (0.2, 0.6)),       # approach: m above the mattress the hands are held while stepping
    "base_dx": (0.42, (0.3, 0.55)),       # approach: m from the robot's base back to the closed-end grip point (x)
    "base_dy": (0.2, (0.0, 0.35)),        # approach: m from the base sideways to it (toward the closed end)
    "adapt": (0, (0, 1)),                 # lift: 1 = closed loop: while the hand is still short of the cloth after a
                                          # try, crouch 2 cm lower (to 0.50 m) and lean 0.05 rad more (to 0.35);
                                          # a fixed crouch 0.52 / lean 0.3 passed 6/7 at 15 cm from the bed and 1/12
                                          # at 13, 18 or 22 cm (2026-11-06)
    "crouch": (0.74, (0.5, 0.74)),        # lift: GR00T base height (m) while the hand goes down to the case
    "lean": (0.0, (-0.5, 0.5)),           # lift: GR00T torso pitch command (rad) meanwhile
    "seed": (0, (0, 10 ** 6)),            # > 0: domain randomization with this seed (_randomize; 0: the fixed scene)
    "rand_scale": (1.0, (0.0, 2.0)),      # scales every randomization range (not the pillow's turn)
    "yaw_range": (180.0, (0.0, 180.0)),   # deg: the pillow (with its cases) lies turned anywhere in +-this (the user:
                                          # "pillow angle can be +- 180"); the first seeded runs used +-10
    "frame_inset": (-0.04, (-0.04, 0.2)), # m the bed frame sits in under the mattress (-0.04: 4 cm proud, the old bed)
    "swap_gap": (0.12, (0.0, 0.4)),
    "carry_pillow": (0, (0, 1)),          # pillow_swap: before the put-on, carry the pillow to the clean case's opening
    "carry_gap": (0.05, (0.0, 0.2)),      # m between the pillow's end and the opening after carrying
    "carry_steps": (10, (1, 20)),
    "swap_side": ("head", ["head", "foot"]),  # pillow_swap: where the clean case lies
    "off_shift": (0.0, (0.0, 0.6)),       # m the cased pillow (and the robot) sit further toward the head: at the default
                                          # spot a clean case at the foot hung over the bed's foot end, its opening
                                          # off the mattress, 0.55-0.64 m out of reach (2026-11-07)       # pillow_swap: m between the dirty case's closed end and the clean case
    "on_strokes": (20, (1, 30)),          # pillow_swap: strokes for the put-on (strokes: the take-off's)
    "linen": ("default", ["default", "foam", "fluffy"]),  # the pillow and case: linen.S (a 6 x 8 case grid, ~10 cm
                                          # between points: a pinch caught 0-5 of them, measured on the dynamic G1),
                                          # or the teleop scene's memory-foam / fluffy pillow in the fine 11 x 16 case
                                          # (linen.FOAM / FLUFFY, cotton friction 0.5, as sim/teleop/scene.py)
}
_DEFAULT_SPEC = L.S


def _layers():
    """The case's two layers' vertex indices (top, bottom) for the active spec."""
    _, _, top, bot = bags.bag_points((1.0, 1.0), L.S.case_count, 0.01)
    return [sorted(set(top.ravel().tolist())), sorted(set(bot.ravel().tolist()) - set(top.ravel().tolist()))]


GAP = 0.03          # m between the pillow's end and the case's opening (pillow_on)


def P(sim: Sim, name: str):
    return sim.params.get(name, PARAMS[name][0])


CASE_MARGIN = 0.02    # m a flat case's edge stays in from the mattress edge (scene param case_margin; cloth bulges past its size)


def _case_dx(in_x: float, dy: float, clamp: bool = True) -> float:
    """How far in from the pillow a flat case lying dy along the bed must lie to stay on the mattress, 2 cm clear of
    the edge. Its offset and its corners turn with the pillow: a turn of +5.5 to +9.5 deg swung it over the edge and it
    was on the floor before the robot moved, every positive turn in batch 102 (4 of 4), no negative one (0 of 2)."""
    a = float(L.PILLOW_YAW) if L.CASE_TURNS else 0.0
    c, s = np.cos(a), np.sin(a)
    w, l = L.S.case_size
    dx = (CASE_MARGIN - in_x + dy * s + 0.5 * w * c + 0.5 * l * abs(s)) / c
    return max(0.0, dx) if clamp else dx


def _layout(params: dict, apart: bool):
    """Pillow centre, robot spot (x, y, yaw) and the case's offset from the pillow (None: over it)."""
    lay = SMALL
    cx, cy = lay.bed_center
    west = cx - lay.bed_size[0] / 2
    hy = L.S.pillow_half[1]
    g = lambda k: params.get(k, PARAMS[k][0])
    y0 = cy - 0.3                                             # clear of the bedside table at the head
    if apart:                                                 # pillow then case, the robot square to the junction
        y0 += g("on_shift")
        pillow = (west + g("in_x"), y0 - GAP / 2 - hy + g("test_dy"))
        robot_y = y0 + g("on_dy")       # at the junction the pillow's middle was 0.57 m to the side: out of reach
        # the case no nearer the mattress edge than its own half width + 2 cm (with the pillow at the edge, in_x 0.18,
        # the 0.40 m case overhung it and slid off: the mouth 0.55 m from the hand, batch 79)
        off = (_case_dx(g("in_x"), 2 * hy + GAP), 2 * hy + GAP - g("test_dy"))     # (the case stays where it was)
    else:
        if g("off_mode") == "reach_in":
            y0 += g("pillow_dy")
        y0 += g("off_shift")     # the swap with the clean case at the foot: room for it on the bed
        pillow = (west + g("in_x"), y0 + params.get("_rand_pillow_dy", 0.0))
        robot_y = y0 + (g("lift_dy") if g("off_mode") == "lift" else 0.0)
        off = None
    return lay, pillow, (west - g("stand_back"), robot_y + params.get("_rand_robot_dy", 0.0), 0.0), off


def _randomize(prm: dict) -> tuple[dict, dict]:
    """Domain randomization (docs/sim-variation-research.md): with params seed > 0, each run draws where the pillow and
    the robot are, the pillow's turn, the cloth's and pillow's friction, the pillow's mass, the case's size and the arm
    gains, scaled by rand_scale. Returns the params to build with and the draws (logged). Ranges: positions a few cm,
    yaw +-yaw_range (default 180 deg: any way round), friction x0.7-1.3, mass x0.7-1.25, case +-2-3 cm, arm gains x0.75-1.5 (Isaac Gym's P-gain range)."""
    seed = int(prm.get("seed", 0) or 0)
    if seed <= 0:
        return dict(prm), {}
    rng = np.random.default_rng(seed)
    k = float(prm.get("rand_scale", PARAMS["rand_scale"][0]))
    u = lambda lo, hi: float(rng.uniform(lo, hi))
    logu = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    yr = float(prm.get("yaw_range", PARAMS["yaw_range"][0]))
    d = {"pillow_dx": k * u(-0.03, 0.05), "pillow_dy": k * u(-0.08, 0.08), "pillow_yaw_deg": u(-yr, yr),
         "robot_dx": k * u(-0.04, 0.04), "robot_dy": k * u(-0.05, 0.05),
         "case_friction_x": logu(0.7, 1.3) ** k, "pillow_friction_x": logu(0.7, 1.3) ** k,
         "pillow_mass_x": logu(0.7, 1.25) ** k, "case_size_d": k * u(-0.02, 0.03), "arm_gain_x": logu(0.75, 1.5) ** k}
    p = dict(prm)
    p["in_x"] = prm.get("in_x", PARAMS["in_x"][0]) + d["pillow_dx"]
    p["stand_back"] = prm.get("stand_back", PARAMS["stand_back"][0]) + d["robot_dx"]
    p["_rand_pillow_dy"], p["_rand_robot_dy"] = d["pillow_dy"], d["robot_dy"]
    return p, {kk: round(v, 4) for kk, v in d.items()}


def _scene(opts, apart, swap: bool = False, prepared: bool = False):
    prm, draws = _randomize(opts.get("params") or {})
    kind = prm.get("linen", "default")
    mu = float(prm["case_mu"]) if "case_mu" in prm else 0.5      # given explicitly, case_mu reaches the fine case too
    L.S = {"default": _DEFAULT_SPEC, "foam": dataclasses.replace(L.FOAM, case_friction=mu),
           "fluffy": dataclasses.replace(L.FLUFFY, case_friction=mu)}[kind]
    if prm.get("case_w_d") or prm.get("case_l_d"):
        L.S = dataclasses.replace(L.S, case_size=(L.S.case_size[0] + float(prm.get("case_w_d", 0.0)),
                                                  L.S.case_size[1] + float(prm.get("case_l_d", 0.0))))
    if prm.get("started_frac"):
        L.S = dataclasses.replace(L.S, case_started=float(prm["started_frac"]))
    if draws:
        S = L.S
        L.S = dataclasses.replace(S, case_friction=(S.case_friction or mu) * draws["case_friction_x"],
                                  pillow_friction=S.pillow_friction * draws["pillow_friction_x"],
                                  pillow_mass=S.pillow_mass * draws["pillow_mass_x"],
                                  case_size=(S.case_size[0] + draws["case_size_d"], S.case_size[1] + draws["case_size_d"]))
        import g1 as _g1
        _g1.ARM_GAIN = float(os.environ.get("R1AI_ARM_GAIN", "1.0")) * draws["arm_gain_x"]
    L.PILLOW_YAW = np.radians(draws.get("pillow_yaw_deg", prm.get("test_yaw", 0.0)))
    L.CASE_TURNS = bool(prm.get("case_turn", PARAMS["case_turn"][0]))
    global CASE_MARGIN
    CASE_MARGIN = float(prm.get("case_margin", PARAMS["case_margin"][0]))
    L.PILLOW_LINKS = (float(prm["pillow_k"]), float(prm.get("pillow_b", PARAMS["pillow_b"][0]))) if prm.get("pillow_k") else None
    lay, pillow, start, off = _layout(prm, apart)
    # the user's call (2026-11-07): move the bed edge closer: a frame tucked under the mattress, so the G1 can crouch
    # nearer (with the frame 4 cm proud its knees met it and it had to crouch 0.38 m out)
    lay = dataclasses.replace(lay, bed_frame_inset=float(prm.get("frame_inset", PARAMS["frame_inset"][0])))
    global ON_CASE
    ON_CASE = "case1"
    # the swap: the clean case lies flat beyond the dirty one's closed end (toward the head), its opening toward the
    # pillow, swap_gap between the two cases
    d2 = L.S.case_size[1] + prm.get("swap_gap", PARAMS["swap_gap"][0])
    # the clean case kept on the mattress when the pillow lies near the edge (at in_x 0.17 it overhung and slid off:
    # case_on_bed False, the mouth 0.33-0.75 m from the hand, batch 94)
    # (measured from the pillow's start, so a deeper start must not push the case out of reach: at in_x 0.30 the mouth
    # went to x 1.51, batch 121; negative: the case lies nearer the edge than the pillow)
    cdx = _case_dx(float(prm.get("in_x", PARAMS["in_x"][0])), d2, clamp=False) if swap else _case_dx(float(prm.get("in_x", PARAMS["in_x"][0])), d2)
    if swap and prm.get("swap_side", PARAMS["swap_side"][0]) == "foot":
        # at the foot, turned round so its opening faces the pillow: the take-off slides the pillow out of the dirty
        # case's opening toward the foot, toward this one (at the head it ended 0.3-0.4 m beyond the pillow's end)
        L.EXTRA_CASE = (cdx, -d2, np.pi)
    else:
        L.EXTRA_CASE = (cdx, d2) if swap else None
    L.CASE_ONE = True
    L.CASE_APART = off
    L.PILLOW_XY = pillow
    L.CASE_FRICTION = (opts.get("params") or {}).get("case_mu", PARAMS["case_mu"][0])
    bags.EDGE_SOLREF = (opts.get("params") or {}).get("edge_tc", PARAMS["edge_tc"][0])
    o = {k: v for k, v in opts.items() if k not in ("layout", "start", "skip_routes")}
    sim = Sim(**o, layout=lay, start=start, skip_routes=True, linen=("case",), cloths=(), tools=("pillow1",),
              static_sheet=True, prepared=prepared)
    # the video: from the bed's foot, a little to the east, onto the robot and the pillow (the follow camera stands
    # behind the robot, and here that is in the bedroom's west wall, 1 m behind it)
    if draws:
        sim.event("randomized", seed=int(prm.get("seed")), **draws)
    cr = (opts.get("params") or {}).get("contact_r", PARAMS["contact_r"][0])
    sim.pinch.contact_r = float(cr) if cr else None
    sim.view = {"lookat": [(start[0] + pillow[0]) / 2 + 0.1, pillow[1] + 0.1, lay.mattress_top + 0.15],
                "distance": 2.4, "elevation": -24.0, "azimuth": 115.0}
    return sim


ON_CASE = "case1"     # the case the strokes work on (the swap: case1 off, then case2 on)
DRAPE_DIR = -1        # drape: the mouth is carried along -y (case beyond the pillow's +y end; left hand) or +y (right)


def inside(sim, case: str | None = None) -> float:
    """Share of the pillow's length the case encloses (bags.enclosed: in the pillow's own frame)."""
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    return bags.enclosed(sim.cloth_xyz(case or ON_CASE), sim.d.xpos[b], sim.d.xmat[b], L.S.pillow_half)


def cover(sim, case: str | None = None) -> float:
    """The put-on's measure: the share of a 5 x 12 grid over the pillow's top with case cloth both above and below it
    (bags.area_enclosed). inside() counts a length slice with cloth above and below anywhere across the width: a case
    crumpled over the pillow's far end with the pillow resting on part of it read 100 % (the drape "passes" of
    2026-11-07, seen in their video), so it is kept for the take-off only."""
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    return bags.area_enclosed(sim.cloth_xyz(case or ON_CASE), sim.d.xpos[b], sim.d.xmat[b], L.S.pillow_half)


def bare_end(sim, case: str | None = None) -> float:
    """The longest bare stretch of the pillow at either end (m): along its length, from the end to the outermost case
    point lying over its top. cover()'s grid counts cloth within 0.11 m of a cell, so a case 10 cm short of the mouth
    end read 1.0 (the first put-on pass, 2026-11-07: the pillow's end face showed in the video)."""
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    hx, hy, hz = L.S.pillow_half
    Q = (sim.cloth_xyz(case or ON_CASE) - sim.d.xpos[b]) @ sim.d.xmat[b].reshape(3, 3)
    top = Q[(np.abs(Q[:, 0]) < hx) & (Q[:, 2] > hz - 0.04)]
    if not len(top):
        return round(2 * hy, 3)
    return round(float(max(0.0, hy - top[:, 1].max(), hy + top[:, 1].min())), 3)


def on_bed(sim) -> bool:
    lay = sim.layout
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    p = sim.body_pos("pillow1")
    return bool(abs(p[0] - cx) < bw / 2 + 0.05 and abs(p[1] - cy) < bl / 2 + 0.05 and p[2] > lay.mattress_top)


def _withdraw(sim, sides=("left", "right")):
    """Hands straight up off the bed, then home: swung home directly they swept through the pillow and knocked it
    0.35 m away from the robot, out of reach for the next stroke (measured)."""
    sim.reach({s: sim.grasp_point(s) + np.array([0.0, 0.0, 0.15]) for s in sides}, 0.5, waist=True)
    sim.arms_home(0.6)


def _stroke_apart(sim, result: dict):
    """pillow_off, one stroke: the hands move apart along the pillow. The case's opening faces the foot (-y), so the
    case has to go toward the head relative to the pillow: the left (head-side) hand takes the case near its closed
    end and draws it toward the head, the right holds the pillow near the opening and draws it toward the foot.
    (Pulling the opening toward the foot, the first try, only pushed the case further on: 1.0 -> 0.86 in five
    strokes with ten points held, measured.) Each hold is taken within reach of where the robot stands."""
    half = L.S.pillow_half
    by = sim.r.base_pos(sim.d)[1]
    p = sim.body_pos("pillow1")
    C = sim.cloth_xyz("case1")
    closed = C[bags.closed_end(L.S.case_count)].mean(axis=0)
    take = np.array([closed[0], min(closed[1] - P(sim, "take_in"), by + P(sim, "reach_dy")), C[:, 2].max() + 0.01])
    hold = np.array([p[0], max(p[1] - half[1] + P(sim, "hold_in"), by - P(sim, "reach_dy")), p[2] + half[2] + 0.01])
    sim.reach_over({"left": take, "right": hold}, 1.2, waist=True, clear=0.05)
    # both layers, an even share each: a fistful of the top layer alone only sheared it over the bottom one, which
    # the pillow's weight keeps on the bed, and the case rode along with the pillow (100 % on after five strokes)
    n = sim.grab("left", cloths=("case1",), radius=P(sim, "grip_r"), max_pts=int(P(sim, "max_pts")), groups=_layers())
    sim.grip("pillow1", "right")
    result.setdefault("pinched", []).append(n)
    lift = np.array([0, 0, P(sim, "lift")])
    sim.reach({"left": sim.grasp_point("left") + np.array([0.0, P(sim, "pull"), 0.0]) + lift,
               "right": sim.grasp_point("right") + np.array([0.0, -P(sim, "push"), 0.0])}, 1.2, waist=True)
    sim.release("left")
    sim.grip("pillow1", "right", on=False)
    _withdraw(sim)


def _finish(sim, result, summary):
    pk = sorted(getattr(sim, "grip_peaks", []))
    if pk:
        result["grip_peak_n"] = {"max": pk[-1], "p90": pk[int(0.9 * (len(pk) - 1))], "median": pk[len(pk) // 2], "holds": len(pk)}
        tk = sorted(getattr(sim, "grip_taus", []))
        result["grip_peak_nm"] = {"max": tk[-1], "p90": tk[int(0.9 * (len(tk) - 1))], "median": tk[len(tk) // 2]}
    result["case_inside"] = inside(sim)
    result["case_cover"] = cover(sim)
    result["case_bare_m"] = bare_end(sim)
    result["pillow_on_bed"] = on_bed(sim)
    result["case_on_bed"] = bool(np.mean(sim.cloth_xyz("case1")[:, 2] > sim.layout.mattress_top - 0.05) > 0.5)
    return sim.close(summary, **result)


def _stroke_reach_in(sim, result: dict):
    """pillow_off, reach_in: the left hand takes both layers near the closed end and holds the case; the right takes
    the pillow deep inside it and draws it out toward the foot in one long stroke, the left drawing the case a
    little toward the head meanwhile."""
    half = L.S.pillow_half
    by = sim.r.base_pos(sim.d)[1]
    p = sim.body_pos("pillow1")
    C = sim.cloth_xyz("case1")
    closed = C[bags.closed_end(L.S.case_count)].mean(axis=0)
    take = np.array([closed[0], min(closed[1] - P(sim, "take_in"), by + P(sim, "reach_dy") + 0.1), C[:, 2].max() + 0.01])
    deep = np.array([p[0], min(p[1] + P(sim, "deep"), by + P(sim, "reach_dy")), p[2] + half[2] + 0.01])
    sim.reach_over({"left": take, "right": deep}, 1.2, waist=True, clear=0.05)
    n = sim.grab("left", cloths=("case1",), radius=P(sim, "grip_r"), max_pts=int(P(sim, "max_pts")), groups=_layers())
    result.setdefault("pinched", []).append(n)
    sim.grip("pillow1", "right")
    sim.caption = f"pull the pillow out ({inside(sim):.0%} still in)"
    out = deep + np.array([0.0, -P(sim, "pull_out"), 0.03])
    sim.reach({"right": out, "left": sim.grasp_point("left") + np.array([0.0, P(sim, "hold_case"), 0.0])}, 2.0,
              waist=True)
    sim.grip("pillow1", "right", on=False)
    sim.release("left")
    _withdraw(sim)


def _take_point(sim, C, closed_i, ax):
    """Where the hand takes the case on its closed end: past the seam's middle, or its near corner (take_at)."""
    take = C[closed_i].mean(axis=0) + 0.05 * ax + np.array([0.0, 0.0, 0.01])
    take[2] = C[closed_i][:, 2].max() + 0.01
    if P(sim, "take_at") == "near_corner":
        # the closed end's corner on the robot's side, a few cm in along the seam (a person takes the near corner;
        # the middle of the end was 0.47-0.55 m from a robot that cannot step nearer the bed than ~0.22 m without its
        # knee hitting the frame, measured)
        fwd = np.array([np.cos(sim.r.yaw(sim.d)), np.sin(sim.r.yaw(sim.d)), 0.0])
        ce = C[closed_i]
        near = ce[np.argmin(ce @ fwd)]
        take = near + P(sim, "corner_in") * fwd + 0.05 * ax
        take[2] = ce[:, 2].max() + 0.01
    return take


def _reposition(sim, result: dict, side: str, closed_i, ax) -> bool:
    """The user's rule: a pillow out of reach is picked up and moved. The hand on the closed end's side presses on
    the cased pillow between its middle and the closed end (honest: the hand within pillow_contact of the pillow,
    through the case), holds it and drags it at most 10 cm, lets go, takes a new hold, again, until the take point is
    where the passing runs had it (want_dx ahead of the base, want_dy to the side). The pillow stays on the bed.
    Returns whether it moved."""
    edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
    sgn = 1.0 if side == "left" else -1.0
    base = sim.r.base_pos(sim.d)[:2].copy()      # (base_pos is a view into qpos)
    moved = False
    for k in range(int(P(sim, "repos_steps"))):
        C = sim.cloth_xyz("case1")
        take = _take_point(sim, C, closed_i, ax)
        want = np.array([base[0] + P(sim, "want_dx"), base[1] + sgn * P(sim, "want_dy")])
        delta = want - take[:2]
        pc = sim.body_pos("pillow1")
        delta[0] = max(delta[0], edge + L.S.pillow_half[0] + 0.03 - pc[0])     # stays on the bed
        dist = float(np.linalg.norm(delta))
        if dist < 0.04:
            break
        stepv = delta * min(1.0, 0.10 / dist)
        hold = pc + 0.08 * ax
        top = C[:, 2].max()
        sim.caption = f"move the pillow nearer ({dist:.2f} m to go)"
        sim.reach_over({side: np.array([hold[0], hold[1], top + 0.01])}, 1.0, waist=True, clear=0.06)
        sim.reach({side: np.array([hold[0], hold[1], top - 0.02])}, 0.5, waist=True)
        gap = sim.hand_gap(side, "pillow1")
        if gap > P(sim, "pillow_contact"):
            sim.event("reposition no contact", gap_m=round(gap, 3))
            break
        sim.grip("pillow1", side)
        g = sim.grasp_point(side)
        sim.reach({side: g + np.array([stepv[0], stepv[1], 0.01])}, 0.8, waist=True)
        sim.grip("pillow1", side, on=False)
        sim.reach({side: sim.grasp_point(side) + np.array([0.0, 0.0, 0.06])}, 0.4, waist=True)
        b = sim.r.base_pos(sim.d)[:2]
        t2 = _take_point(sim, sim.cloth_xyz("case1"), closed_i, ax)
        sim.event("repositioned", step_m=[round(float(v), 3) for v in stepv], gap_m=round(gap, 3), left_m=round(dist, 3),
                  base_moved_m=[round(float(v), 3) for v in (b - base)], edge_m=round(float(edge - b[0]), 3),
                  take_dx=round(float(t2[0] - b[0]), 3), take_dy=round(float(sgn * (t2[1] - b[1])), 3),
                  pillow_moved_m=[round(float(v), 3) for v in (sim.body_pos("pillow1") - pc)[:2]])
        moved = True
    result.setdefault("repositioned", []).append(moved)
    return moved


def _stroke_lift(sim, result: dict):
    """pillow_off, lift: the user's gravity method, the take-off that worked in the teleop pillow scene (24/24 random
    rooms, posed arms). The hand on the closed end's side takes the case past its seam (case cloth only: the closed
    end's points, never the pillow) and lifts it 10 cm a step, so the pillow slides out of the opening by its own
    weight; 20 cm up the other hand takes the case beside it (in the air the cloth there is free of the pillow) and
    both lift on; a shake; the case carried off the bed's edge on the robot's side and dropped."""
    C = sim.cloth_xyz("case1")
    closed_i = bags.closed_end(L.S.case_count)
    open_i = bags.opening(L.S.case_count)
    cl, op = C[closed_i].mean(axis=0), C[open_i].mean(axis=0)
    ax = (cl - op)[:2] / (np.linalg.norm((cl - op)[:2]) or 1.0)
    ax = np.r_[ax, 0.0]
    side = "left" if ax[1] > 0 else "right"               # left is +y (the head)
    other = "right" if side == "left" else "left"
    take = _take_point(sim, C, closed_i, ax)
    if P(sim, "approach"):
        edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
        sgn = 1.0 if side == "left" else -1.0
        gx = min(take[0] - P(sim, "base_dx"), edge - 0.145)
        gy = take[1] - sgn * P(sim, "base_dy")
        here = sim.r.base_pos(sim.d)[:2].copy()
        sim.caption = f"step to the closed end ({np.hypot(gx - here[0], gy - here[1]):.2f} m)"
        if np.hypot(gx - here[0], gy - here[1]) > 0.04:
            # hands up and in first: held out front at hip height, the little finger caught on the mattress and the
            # pillow and the robot stalled 0.24 m from the edge, 5-8 cm short (step short events, 2026-11-06)
            sim.posture(height=0.74, pitch=0.0)
            yaw = float(sim.r.yaw(sim.d))
            fwd, lft = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
            b = np.r_[here, 0.0]
            up = sim.layout.mattress_top + P(sim, "hands_up")
            sim.reach({"left": b + 0.12 * fwd + 0.22 * lft + [0, 0, up], "right": b + 0.12 * fwd - 0.22 * lft + [0, 0, up]},
                      0.8)
            sim.step_to(gx, gy, tol=0.04, timeout=12.0)
            sim.hold(0.5)
        p = sim.r.base_pos(sim.d)[:2]
        sim.event("approached", dx=round(float(take[0] - p[0]), 3), dy=round(float(sgn * (take[1] - p[1])), 3),
                  edge=round(float(edge - p[0]), 3))
    # (adapt: start from the posture the last stroke ended its press with)
    crouch, pitch = getattr(sim, "_lift_posture", None) or (P(sim, "crouch"), P(sim, "lean"))
    if (crouch < 0.74 or pitch) and P(sim, "crouch_at") > 0:
        # crouching near the bed drives the knees into the frame, which shoves the robot back (0.24 m from the
        # mattress: 0.41-0.42 m back at once, 0.19 m with a 2 s ramp; 0.34 m: 0.05 m; measured 2026-11-07): step
        # (standing) to crouch_at from the mattress first, then crouch
        edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
        here = sim.r.base_pos(sim.d)[:2].copy()
        if abs((edge - here[0]) - P(sim, "crouch_at")) > 0.03:
            sim.posture(height=0.74, pitch=0.0, ramp=0.5)
            sim.step_to(edge - P(sim, "crouch_at"), here[1], tol=0.03, timeout=10.0)
            sim.hold(0.5)
    if crouch < 0.74 or pitch:
        b0 = sim.r.base_pos(sim.d)[:2].copy()
        sim.posture(height=crouch, pitch=pitch, ramp=P(sim, "posture_ramp"))
        sim.hold(1.0)
        b = sim.r.base_pos(sim.d)[:2]
        edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
        sim.event("crouched", drift_m=[round(float(v), 3) for v in (b - b0)], edge_m=round(float(edge - b[0]), 3))
    if P(sim, "reposition") and _reposition(sim, result, side, closed_i, ax):
        take = _take_point(sim, sim.cloth_xyz("case1"), closed_i, ax)
    sim.reach_over({side: take}, 1.2, waist=True, clear=0.06)
    # down onto the cloth: the hand goes to the nearest closed-end point itself, a little lower each try, until the
    # fingers touch it (with contact_r a grip takes only what they touch)
    for k in range(int(P(sim, "press_tries"))):
        near = sim.pinch.nearest(sim.d, side, ("case1",), {"case1": closed_i}, 1)
        if not near or sim.pinch.contact_r is None or near[0][0] <= 0.7 * sim.pinch.contact_r:
            break
        if P(sim, "adapt") and k > 0:
            crouch, pitch = max(0.50, crouch - 0.02), min(0.35, pitch + 0.05)
            sim.posture(height=crouch, pitch=pitch)
            sim.hold(0.5)
        v = sim.cloth_xyz("case1")[near[0][2]]
        sim.reach({side: v - np.array([0.0, 0.0, 0.01 * k])}, 0.6, waist=True)
    if P(sim, "adapt"):
        sim._lift_posture = (crouch, pitch)
    n = sim.grab(side, cloths=("case1",), verts={"case1": closed_i}, radius=P(sim, "grip_r"),
                 max_pts=int(P(sim, "max_pts")))
    result.setdefault("pinched", []).append(n)
    top = sim.layout.mattress_top + P(sim, "lift_to")
    hands = [side]
    lean = bool(P(sim, "lift_waist"))
    for k in range(8):
        if crouch < 0.74 or pitch:      # stand back up over the first lift steps
            f = min(1.0, (k + 1) / 3)
            sim.posture(height=crouch + (0.74 - crouch) * f, pitch=pitch * (1 - f))
        g = {h: sim.grasp_point(h) for h in hands}
        sim.reach({h: np.array([g[h][0] - P(sim, "lift_toward"), g[h][1], min(top, g[h][2] + 0.10)]) for h in hands},
                  0.7, waist=lean)
        sim.caption = f"lift the case by its closed end ({inside(sim):.0%} still on)"
        if k == 1 and other not in hands and P(sim, "lift_second"):
            gs = sim.grasp_point(side)
            beside = gs + np.array([0.0, -0.12 if side == "left" else 0.12, -0.04])
            sim.reach({other: beside}, 0.8, waist=True)
            m = sim.grab(other, cloths=("case1",), radius=0.08, max_pts=int(P(sim, "max_pts")))
            result.setdefault("pinched_second", []).append(m)
            if m:
                hands.append(other)
        if all(sim.grasp_point(h)[2] >= top - 0.02 for h in hands):
            break
    for _ in range(3):                                      # a shake: down-up 3 cm
        sim.reach({h: sim.grasp_point(h) - np.array([0, 0, 0.03]) for h in hands}, 0.15, waist=True, settle=0.0)
        sim.reach({h: sim.grasp_point(h) + np.array([0, 0, 0.03]) for h in hands}, 0.15, waist=True, settle=0.0)
    sim.hold(0.6)
    result.setdefault("lifted", []).append(round(float(inside(sim)), 3))
    # off the bed on the robot's side, then let go
    edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
    sim.reach({h: np.array([edge - 0.12, sim.grasp_point(h)[1], sim.grasp_point(h)[2] - 0.1]) for h in hands}, 1.2,
              waist=True)
    for h in hands:
        sim.release(h)
    _withdraw(sim)


def run_off(opts: dict, summary) -> dict:
    sim = _scene(opts, apart=False)
    sim.tint("case1", DIRTY)
    result = {"task": "pillow_off", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    try:
        sim.caption = "a pillow in a dirty pillowcase"
        sim.hold(1.5)
        sim.event("start touching", touching=sim.touching())     # a start inside the bed frame shows here
        result["case_start"] = inside(sim)
        for s in range(int(P(sim, "strokes"))):
            if inside(sim) <= 0.08:
                break
            sim.caption = f"hold the pillow, draw the case off ({inside(sim):.0%} still on)"
            if P(sim, "off_mode") == "lift":
                _stroke_lift(sim, result)
            elif P(sim, "off_mode") == "reach_in":
                _stroke_reach_in(sim, result)
            else:
                _stroke_apart(sim, result)
            result.setdefault("case_after_stroke", []).append(inside(sim))
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    return _finish(sim, result, summary)


def _lift_pull(sim, result: dict, top_edge):
    """pillow_on as in the tracked hotel video (docs/pillowcase-hands.md): one hand lifts the pillow so its entering
    end is in the air, the other pinches only the top layer of the flat case's opening, lifts it into a mouth over the
    pillow's end and pulls it along the pillow's axis in one stroke; nothing is dragged along the bed. Then the pillow
    is set down."""
    half = L.S.pillow_half
    p = sim.body_pos("pillow1")
    hold = p + np.array([0.0, P(sim, "hold_dy"), half[2] + 0.01])
    E = sim.cloth_xyz("case1")[top_edge]
    g = E.mean(axis=0) + np.array([0, 0, P(sim, "above")])
    # both hands to their holds together while still empty (reaching over with a loaded hand in the goals carried
    # it up by the clearance: the pillow rose to 0.89 m and fell off the bed, measured)
    sim.reach_over({"left": hold, "right": g}, 1.4, waist=True, clear=P(sim, "clear"))
    sim.grip("pillow1", "left")
    n = sim.grab("right", cloths=("case1",), verts={"case1": top_edge}, radius=P(sim, "grip_r"),
                 max_pts=int(P(sim, "max_pts")))
    result.setdefault("pinched", []).append(n)
    top = sim.layout.mattress_top
    gp, lp = sim.grasp_point("right"), sim.grasp_point("left")
    # the pillow's end up a little, the case's mouth up high, together
    sim.reach({"right": np.array([gp[0], gp[1], top + P(sim, "mouth")]),
               "left": lp + np.array([0.0, 0.0, P(sim, "raise")])}, 0.8, waist=True)
    sim.reach({"right": sim.grasp_point("right") + np.array([0.0, -P(sim, "pull"), 0.0]),
               "left": sim.grasp_point("left")}, 0.9, waist=True)
    # set the pillow down with the case's mouth still held over it, then let go of both
    sim.reach({"left": sim.grasp_point("left") - np.array([0.0, 0.0, P(sim, "raise")]),
               "right": sim.grasp_point("right") - np.array([0.0, 0.0, P(sim, "raise")])}, 0.6, waist=True)
    sim.grip("pillow1", "left", on=False)
    sim.release("right")
    _withdraw(sim)


def _crouch(sim):
    """The take-off's measured recipe (2026-11-07): stand back to crouch_at from the mattress, then crouch (crouching
    nearer drives the knees into the bed frame, which shoves the robot back)."""
    crouch, pitch = P(sim, "crouch"), P(sim, "lean")
    if not (crouch < 0.74 or pitch):
        return
    edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
    if P(sim, "crouch_at") > 0:
        here = sim.r.base_pos(sim.d)[:2].copy()
        if abs((edge - here[0]) - P(sim, "crouch_at")) > 0.03:
            sim.posture(height=0.74, pitch=0.0, ramp=0.5)
            sim.step_to(edge - P(sim, "crouch_at"), here[1], tol=0.03, timeout=10.0)
            sim.hold(0.5)
    b0 = sim.r.base_pos(sim.d)[:2].copy()
    sim.posture(height=crouch, pitch=pitch, ramp=P(sim, "posture_ramp"))
    sim.hold(1.0)
    b = sim.r.base_pos(sim.d)[:2]
    sim.event("crouched", drift_m=[round(float(v), 3) for v in (b - b0)], edge_m=round(float(edge - b[0]), 3))


def _press_grab(sim, side: str, idx, target, clear: float = 0.06) -> int:
    """Over and down to `target`, then onto the nearest of the case's points `idx` until the fingers touch (a grip
    takes only what they touch, contact_r), and close."""
    sim.reach_over({side: target}, 1.2, waist=True, clear=clear)
    for k in range(int(P(sim, "press_tries"))):
        near = sim.pinch.nearest(sim.d, side, (ON_CASE,), {ON_CASE: idx}, 1)
        if not near or sim.pinch.contact_r is None or near[0][0] <= 0.7 * sim.pinch.contact_r:
            break
        v = sim.cloth_xyz(ON_CASE)[near[0][2]]
        sim.reach({side: v - np.array([0.0, 0.0, 0.01 * k])}, 0.6, waist=True)
    mb = P(sim, "mouth_box")
    box = (mb, 0.03, 0.05) if mb else None      # a strip of the edge one hand wide (the edge runs along x); 5 cm deep: the grasp site sits ~3.5 cm above the cloth
    return sim.grab(side, cloths=(ON_CASE,), verts={ON_CASE: idx}, radius=P(sim, "grip_r"), max_pts=int(P(sim, "max_pts")),
                    box=box)


def _hold_pillow(sim, side: str, at) -> bool:
    """Press on the pillow at `at` (its top) and hold it, only if the hand is really on it (hand_gap within
    pillow_contact: grip() alone welds at any distance)."""
    sim.reach_over({side: np.asarray(at) + [0.0, 0.0, 0.01]}, 1.0, waist=True, clear=0.06)
    sim.reach({side: np.asarray(at) - [0.0, 0.0, 0.02]}, 0.5, waist=True)
    gap = sim.hand_gap(side, "pillow1")
    if gap > P(sim, "pillow_contact"):
        sim.event("pillow no contact", side=side, gap_m=round(gap, 3))
        return False
    if P(sim, "ease_press"):
        # ease off the press before closing: welded while pressed 2 cm into the pillow (and it into the mattress),
        # the first move after the hold met 189 N, over the 80 N slip limit, and the pillow was thrown 1.1 m
        # (2026-11-07 put-on try 12)
        sim.reach({side: sim.grasp_point(side) + np.array([0.0, 0.0, P(sim, "ease_press")])}, 0.4, waist=True)
    sim.grip("pillow1", side)
    if P(sim, "keep_heading"):
        # hold the pillow's long axis where it points now: welded to the hand, the pillow follows the wrist, and in
        # the turned stance the arm's motion swung it ~90 deg crosswise (try 11); reach(keep_orient) holds this axis
        Rh = sim.d.site_xmat[sim.pinch.site[side]].reshape(3, 3)
        Rt = sim.d.xmat[mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")].reshape(3, 3)
        sim.grip_R[side] = (Rh.T @ Rt[:, 1], Rt[:, 1].copy())
    sim.event("pillow held", side=side, gap_m=round(gap, 3))
    return True


def _on_bring_near(sim, result: dict, top_edge):
    """The user's rule for put-on: things out of reach are moved first. The right hand drags the bare pillow toward
    the robot (10 cm holds, the hand on the pillow by hand_gap) until its centre is want_px ahead of the base (no
    nearer the mattress edge than its half width + 3 cm) and want_py to the side; then the left hand draws the case's
    opening by the same amount (10 cm moves, contact grips on its top layer), so it stays at the pillow's end.
    Measured before: the right hand stopped 0.20-0.23 m short of the pillow (reach limited) on every first try."""
    half = L.S.pillow_half
    edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
    base = sim.r.base_pos(sim.d)[:2].copy()
    p0 = sim.body_pos("pillow1")[:2].copy()
    want = np.array([max(edge + P(sim, "pillow_margin"), base[0] + P(sim, "want_px")),
                     base[1] + P(sim, "want_py") if P(sim, "bring_y") else p0[1]])
    for k in range(int(P(sim, "repos_steps"))):
        pc = sim.body_pos("pillow1")
        delta = want - pc[:2]
        dist = float(np.linalg.norm(delta))
        if dist < 0.03:
            break
        stepv = delta * min(1.0, 0.10 / dist)
        sim.caption = f"bring the pillow near ({dist:.2f} m to go)"
        if not _hold_pillow(sim, "right", pc + np.array([0.0, 0.0, half[2] + 0.01])):
            break
        sim.reach({"right": sim.grasp_point("right") + np.array([stepv[0], stepv[1], 0.01])}, 0.8, waist=True)
        sim.grip("pillow1", "right", on=False)
        sim.reach({"right": sim.grasp_point("right") + np.array([0.0, 0.0, 0.06])}, 0.4, waist=True)
    moved = sim.body_pos("pillow1")[:2] - p0
    sim.event("pillow brought", moved_m=[round(float(v), 3) for v in moved],
              pillow_dx=round(float(sim.body_pos("pillow1")[0] - base[0]), 3))
    done = 0.0
    total = float(np.linalg.norm(moved))
    while done < total - 0.02:
        E = sim.cloth_xyz("case1")[top_edge]
        if not _press_grab(sim, "left", top_edge, E.mean(axis=0) + np.array([0.0, 0.0, 0.01])):
            break
        stepv = moved / total * min(0.10, total - done)
        sim.reach({"left": sim.grasp_point("left") + np.array([stepv[0], stepv[1], 0.01])}, 0.7, waist=True)
        sim.release("left")
        done += float(np.linalg.norm(stepv))
    E = sim.cloth_xyz("case1")[top_edge]
    sim.event("case brought", moved_m=round(done, 3), opening_dx=round(float(E[:, 0].mean() - base[0]), 3))
    result["brought_near"] = {"pillow_m": round(total, 3), "case_m": round(done, 3)}


def _stroke_on_honest(sim, result: dict, top_edge):
    """pillow_on with honest holds and the user's short moves. Crouch (stood back), then per move: the left hand takes
    the top layer of the case's opening by contact and lifts it into a mouth; only then the right hand holds the
    bare pillow near its end toward the case (a pillow held while the other arm reached across dragged it off the
    bed: 14/19, 2026-11-07); one move of on_step (push: the pillow into the held mouth; pull: the mouth over the held
    pillow); both let go; again."""
    half = L.S.pillow_half
    _crouch(sim)
    if P(sim, "on_bring") and not getattr(sim, "_on_brought", False):
        sim._on_brought = True
        _on_bring_near(sim, result, top_edge)
    base = sim.r.base_pos(sim.d)[:2].copy()
    E = sim.cloth_xyz("case1")[top_edge]
    sim.event("on layout", opening_dx=round(float(E[:, 0].mean() - base[0]), 3),
              opening_dy=round(float(E[:, 1].mean() - base[1]), 3),
              pillow_dx=round(float(sim.body_pos("pillow1")[0] - base[0]), 3))
    total, top = 0.0, sim.layout.mattress_top
    while total < P(sim, "pull_total") - 1e-6:
        E = sim.cloth_xyz("case1")[top_edge]
        n = _press_grab(sim, "left", top_edge, E.mean(axis=0) + np.array([0.0, 0.0, 0.01]))
        result.setdefault("pinched", []).append(n)
        if not n:
            break
        gl = sim.grasp_point("left")
        sim.reach({"left": np.array([gl[0], gl[1], max(gl[2], top + P(sim, "on_lift"))])}, 0.5, waist=True)
        p = sim.body_pos("pillow1")
        if not _hold_pillow(sim, "right", p + np.array([0.0, P(sim, "hold_dy"), half[2] + 0.01])):
            sim.release("left")
            break
        if P(sim, "raise"):
            sim.reach({"right": sim.grasp_point("right") + np.array([0.0, 0.0, P(sim, "raise")]),
                       "left": sim.grasp_point("left")}, 0.5, waist=True)
        step = min(P(sim, "on_step"), P(sim, "pull_total") - total)
        if P(sim, "on_dir") == "push":     # the user's video: hold the mouth, drive the held pillow into it
            sim.reach({"right": sim.grasp_point("right") + np.array([0.0, step, 0.0]), "left": sim.grasp_point("left")},
                      0.7, waist=True)
        else:
            sim.reach({"left": sim.grasp_point("left") + np.array([0.0, -step, 0.0]), "right": sim.grasp_point("right")},
                      0.7, waist=True)
        if P(sim, "raise"):
            sim.reach({"right": sim.grasp_point("right") - np.array([0.0, 0.0, P(sim, "raise")]),
                       "left": sim.grasp_point("left")}, 0.4, waist=True)
        sim.grip("pillow1", "right", on=False)
        sim.release("left")
        total += step
        sim.caption = f"draw the case over the pillow ({inside(sim):.0%} in)"
        sim.event("pulled", total_m=round(total, 3), inside=round(float(inside(sim)), 3),
                  pillow_on_bed=bool(on_bed(sim)))
    _withdraw(sim)


def _pillow_axis(sim, phase: str):
    """Log the pillow's long axis (deg from the bed's length) and centre: which step turns it (try 12)."""
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    R = sim.d.xmat[b].reshape(3, 3)
    sim.event("pillow axis", phase=phase, deg=round(float(np.degrees(np.arctan2(R[0, 1], R[1, 1]))), 1),
              at=[round(float(v), 3) for v in sim.d.xpos[b]])


def _stroke_on_human(sim, result: dict, top_edge):
    """pillow_on as in the user's and the housekeeper's videos (docs/human-demos.md, docs/pillowcase-hands.md): one
    hand pinches only the top layer of the flat case's opening and lifts it into a mouth above the pillow's height;
    the other holds the pillow at its far end (away from the case) and lifts it just off the mattress, so its leading
    end can pass between the layers; then the hands come together along the pillow's axis in 10 cm steps (the user's
    rule) without letting go (letting go between moves let the top layer spring back off the pillow: tries 2-7), the
    case drawn over the pillow and the pillow into the case at once; the pillow is set down before the case is let
    go."""
    half = L.S.pillow_half
    if P(sim, "on_bring") and not getattr(sim, "_on_brought", False):
        _crouch(sim)
        sim._on_brought = True
        _on_bring_near(sim, result, top_edge)
    if P(sim, "face_yaw") and not getattr(sim, "_faced", False):
        # face partly along the bed (toward the head, where the case lies): the hands then come together along the
        # pillow's axis by moving forward and back, the G1's strong directions (across the body an arm moved 1 cm per
        # 10 cm commanded; converging along the bed, 11 cm in 50: measured 2026-11-07)
        sim._faced = True
        sim.posture(height=0.74, pitch=0.0, ramp=0.5)
        sim.turn_to(P(sim, "face_yaw"), tol=0.05, timeout=10.0)
        sim.hold(0.5)
        sim.event("faced", yaw=round(float(sim.r.yaw(sim.d)), 3))
    _pillow_axis(sim, "start")
    _crouch(sim)
    _pillow_axis(sim, "crouched")
    top = sim.layout.mattress_top
    E = sim.cloth_xyz("case1")[top_edge]
    n = _press_grab(sim, "left", top_edge, E.mean(axis=0) + np.array([0.0, 0.0, 0.01]))
    result.setdefault("pinched", []).append(n)
    _pillow_axis(sim, "opening taken")
    if not n:
        _withdraw(sim)
        return
    gl = sim.grasp_point("left")
    sim.reach({"left": np.array([gl[0], gl[1], max(gl[2], top + P(sim, "on_lift"))])}, 0.5, waist=True)
    _pillow_axis(sim, "mouth lifted")
    p = sim.body_pos("pillow1")
    if not _hold_pillow(sim, "right", p + np.array([0.0, P(sim, "hold_dy"), half[2] + 0.01])):
        sim.release("left")
        _withdraw(sim)
        return
    ko = bool(P(sim, "keep_heading"))
    sim.reach({"right": sim.grasp_point("right") + np.array([0.0, 0.0, P(sim, "raise")]),
               "left": sim.grasp_point("left")}, 0.6, waist=True, keep_orient=ko)
    _pillow_axis(sim, "held and raised")
    moved = 0.0
    while moved < P(sim, "pull_total") - 1e-6:
        if sim.tool_held.get("right") != "pillow1":       # slipped (over the tool's force limit): stop this stroke
            sim.event("pillow lost", moved_m=round(moved, 3))
            break
        step = min(P(sim, "on_step"), P(sim, "pull_total") - moved)
        share = P(sim, "pillow_share")          # of each step: the pillow toward the case, the rest the case over it
        sim.reach({"right": sim.grasp_point("right") + np.array([0.0, step * share, 0.0]),
                   "left": sim.grasp_point("left") - np.array([0.0, step * (1 - share), 0.0])}, 0.8, waist=True,
                  keep_orient=ko)
        moved += step
        yawp = float(np.degrees(np.arctan2(*sim.d.xmat[mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")].reshape(3, 3)[[0, 1], 1])))
        sim.caption = f"case over the pillow, hands together ({inside(sim):.0%} in)"
        sim.event("pulled", total_m=round(moved, 3), inside=round(float(inside(sim)), 3),
                  hands_apart_m=round(float(np.linalg.norm(sim.grasp_point("left") - sim.grasp_point("right"))), 3),
                  pillow_axis_deg=round(yawp, 1))
        if np.linalg.norm(sim.grasp_point("left") - sim.grasp_point("right")) < 0.12:
            break
    sim.reach({"right": sim.grasp_point("right") - np.array([0.0, 0.0, P(sim, "raise")]),
               "left": sim.grasp_point("left")}, 0.5, waist=True, keep_orient=ko)
    sim.grip("pillow1", "right", on=False)
    sim.release("left")
    sim.event("on after release", inside=round(float(inside(sim)), 3))
    _withdraw(sim)


def _stroke_on_liftdrop(sim, result: dict, top_edge):
    """pillow_on as in YouTube how-tos (AMXcY-TLuNE "the easy way", mV_LghqhtWg Carol Fitzgerald; analysed
    2026-11-07, docs/g1-whole-body-control.md): the case's closed end over the pillow's end, the pillow's corners
    gripped through it, the pillow lifted by that end so the case slides down over it, shaken, the mouth tugged down,
    laid back down. Nobody slides a pillow along the bed. Here: one hand (the pillow hand) holds the pillow's covered
    end and the case's closed end together (the pillow by hand_gap through the case, the case points the fingers touch
    pinned), lifts that end in 10 cm steps (the far end stays on the bed: the pillow tilts up), shakes; the other hand
    tugs the mouth's top layer down along the pillow 10 cm at a time with new grips; then the pillow is laid down."""
    half = L.S.pillow_half
    ch, ph = ("left", "right") if DRAPE_DIR < 0 else ("right", "left")
    _crouch(sim)
    p = sim.body_pos("pillow1")
    C = sim.cloth_xyz(ON_CASE)
    closed_i = bags.closed_end(L.S.case_count)
    cl = C[closed_i].mean(axis=0)
    ax = cl - p
    ax[2] = 0.0
    ax /= (np.linalg.norm(ax) or 1.0)                     # from the pillow's middle toward the covered end
    hold = p + ax * (half[1] - P(sim, "ld_back")) + np.array([0.0, 0.0, half[2] + 0.01])
    sim.reach_over({ph: hold + [0.0, 0.0, 0.02]}, 1.0, waist=True, clear=0.05)
    sim.reach({ph: hold - [0.0, 0.0, 0.02]}, 0.5, waist=True)
    gap = sim.hand_gap(ph, "pillow1")
    if gap > P(sim, "pillow_contact"):
        sim.event("pillow no contact", side=ph, gap_m=round(gap, 3))
        _withdraw(sim)
        return
    if P(sim, "ease_press"):
        sim.reach({ph: sim.grasp_point(ph) + np.array([0.0, 0.0, P(sim, "ease_press")])}, 0.4, waist=True)
    sim.grip("pillow1", ph)
    n = sim.grab(ph, cloths=(ON_CASE,), radius=P(sim, "grip_r"), max_pts=int(P(sim, "max_pts")))   # the case with it
    top = sim.layout.mattress_top
    lift_to = top + P(sim, "ld_lift")
    for k in range(8):                                    # up 10 cm a step, a little toward the robot
        g = sim.grasp_point(ph)
        if g[2] >= lift_to - 0.02:
            break
        sim.reach({ph: np.array([g[0] - 0.02, g[1], min(lift_to, g[2] + 0.10)])}, 0.7, waist=True)
    for _ in range(int(P(sim, "ld_shakes"))):
        sim.reach({ph: sim.grasp_point(ph) - [0.0, 0.0, 0.03]}, 0.15, waist=True, settle=0.0)
        sim.reach({ph: sim.grasp_point(ph) + [0.0, 0.0, 0.03]}, 0.15, waist=True, settle=0.0)
    sim.hold(0.5)
    tugs = 0
    for k in range(int(P(sim, "ld_tugs"))):              # the other hand tugs the mouth down along the pillow
        E = sim.cloth_xyz(ON_CASE)[top_edge]
        m = _press_grab(sim, ch, top_edge, E.mean(axis=0) + np.array([0.0, 0.0, 0.01]))
        if not m:
            break
        pc = sim.body_pos("pillow1")
        down = pc - sim.grasp_point(ph)                   # from the held end toward the far end
        down /= (np.linalg.norm(down) or 1.0)
        sim.reach({ch: sim.grasp_point(ch) + 0.10 * down, ph: sim.grasp_point(ph)}, 0.7, waist=True)
        sim.release(ch)
        tugs += 1
    sim.event("lifted", cover=round(float(cover(sim)), 3), case_points=int(n), tugs=tugs,
              end_z=round(float(sim.grasp_point(ph)[2] - top), 3))
    g = sim.grasp_point(ph)
    sim.reach({ph: np.array([g[0], g[1], top + half[2] + 0.04])}, 1.2, waist=True)   # lay it down
    sim.release(ph)
    sim.grip("pillow1", ph, on=False)
    sim.event("laid down", cover=round(float(cover(sim)), 3), bare_m=bare_end(sim))
    _withdraw(sim)


def _square_pillow(sim, result: dict) -> bool:
    """The user's rule, a pillow out of reach is moved: move the (cased) pillow toward a goal pose, square to the bed's
    edge (its length along y), centred on the robot, as near the edge as the bed allows. Both hands hold it, one on
    each half (honest holds: hand_gap; each also takes the case under the palm), and move together at most 10 cm,
    the two hold points to where they belong in the goal pose; let go; again. (One hand dragging an off-centre point
    turned the pillow away from square, 0 -> 50 deg, batch 64: the far end lagged on the mattress.)"""
    half = L.S.pillow_half
    edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    bx = P(sim, "ld_box") or 0.06
    moved = False
    for k in range(int(P(sim, "ld_square"))):
        base = sim.r.base_pos(sim.d)[:2].copy()
        pc = sim.d.xpos[b].copy()
        u = sim.d.xmat[b].reshape(3, 3)[:, 1].copy()
        u[2] = 0.0
        u /= (np.linalg.norm(u) or 1.0)
        ug = np.array([0.0, 1.0 if u[1] >= 0 else -1.0, 0.0])
        cg = np.array([max(edge + half[0] + 0.04, min(pc[0], base[0] + 0.75)), base[1], pc[2]])
        g = 0.5
        q = {f: pc + f * g * half[1] * u for f in (1.0, -1.0)}
        qg = {f: cg + f * g * half[1] * ug for f in (1.0, -1.0)}
        err = max(float(np.linalg.norm((q[f] - qg[f])[:2])) for f in q)
        if err < 0.04:
            break
        # each hold point to the hand on its side
        fl = 1.0 if (q[1.0] - q[-1.0]) @ np.array([-np.sin(sim.r.yaw(sim.d)), np.cos(sim.r.yaw(sim.d)), 0.0]) > 0 else -1.0
        hold = {"left": q[fl], "right": q[-fl]}
        goal = {"left": qg[fl], "right": qg[-fl]}
        dmax = max(float(np.linalg.norm((goal[h] - hold[h])[:2])) for h in hold)
        sc = min(1.0, 0.10 / max(dmax, 1e-6))
        top = pc[2] + half[2] + 0.01
        sim.reach_over({h: np.array([v[0], v[1], top + 0.01]) for h, v in hold.items()}, 1.0, waist=True, clear=0.06)
        sim.reach({h: np.array([v[0], v[1], top - 0.02]) for h, v in hold.items()}, 0.5, waist=True)
        gaps = {h: sim.hand_gap(h, "pillow1") for h in hold}
        if max(gaps.values()) > P(sim, "pillow_contact"):
            sim.event("square no contact", gaps_m={h: round(v, 3) for h, v in gaps.items()})
            break
        nc = {}
        for h in hold:
            sim.grip("pillow1", h)
            nc[h] = int(sim.grab(h, cloths=(ON_CASE,), box=(bx, bx, 0.06)))
        g0 = {h: sim.grasp_point(h) for h in hold}
        sim.reach({h: g0[h] + np.r_[(goal[h] - hold[h])[:2] * sc, 0.01] for h in hold}, 1.0, waist=True)
        for h in hold:
            sim.grip("pillow1", h, on=False)
            sim.pinch.open(sim.d, h)
        sim.reach({h: sim.grasp_point(h) + np.array([0.0, 0.0, 0.06]) for h in hold}, 0.4, waist=True)
        sim.event("squared", case_points=nc, err_m=round(err, 3),
                  yaw_off_deg=round(float(np.degrees(np.arccos(min(1.0, abs(u[1]))))), 1),
                  cover=round(float(cover(sim)), 3))
        moved = True
    _withdraw(sim)
    result.setdefault("squared", []).append(moved)
    return moved


def _pgrip(sim, h: str):
    if P(sim, "place_friction"):      # no weld at all: only the contact between the pressed hand and the pillow drags it
        sim.hand(h, 0.7)
        return
    sim.grip("pillow1", h, at=sim.grasp_point(h) if P(sim, "place_anchor") else None, torque_scale=P(sim, "place_ts"))
    if P(sim, "place_flat"):
        _flat_hook(sim, h)


def _flat_hook(sim, side: str):
    """place_flat: the weld's rotation is re-aimed every tick at the pillow lying flat under its present heading: it
    cannot tip about the hand (a top-anchored soft grip tipped it instead of sliding it, batch 104), and it may twist
    under the palm (the rigid lock copied the forearm's swing onto it). As a palm pressed on something soft lying on a bed."""
    if getattr(sim, "_flat_sides", None) is not None:
        sim._flat_sides.add(side)
        return
    sim._flat_sides = {side}
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")

    def fn(sm):
        y = sm.d.xmat[b].reshape(3, 3)[:, 1]
        a = float(np.arctan2(-y[0], y[1]))
        qt = np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])
        for side, tool in list(sm.tool_held.items()):
            if tool != "pillow1" or side not in sm._flat_sides:
                continue
            e = mujoco.mj_name2id(sm.m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grip_{side}_pillow1")
            w = mujoco.mj_name2id(sm.m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")
            inv, q = np.zeros(4), np.zeros(4)
            mujoco.mju_negQuat(inv, sm.d.xquat[w])
            mujoco.mju_mulQuat(q, inv, qt)
            sm.m.eq_data[e, 6:10] = q
    sim.on_tick.append(fn)


def _prelease(sim, h: str):
    if P(sim, "place_friction"):
        sim.hand(h, 0.0)
        return
    if getattr(sim, "_flat_sides", None) is not None:
        sim._flat_sides.discard(h)
    sim.grip("pillow1", h, on=False)
    sim.pinch.open(sim.d, h)


def _pseen(sim, pc, u):
    """The pillow as the robot would see it: ground truth plus place_noise_xy (m) and place_noise_yaw (deg) of
    estimation error (a pale, soft pillow on a pale bed has no sharp corners). 0: ground truth."""
    nxy, ny = P(sim, "place_noise_xy"), P(sim, "place_noise_yaw")
    if not (nxy or ny):
        return pc, u
    rng = sim.__dict__.setdefault("_place_rng", np.random.default_rng(int(P(sim, "seed")) + 77))
    a = np.radians(float(rng.normal(0.0, ny))) if ny else 0.0
    c, s = np.cos(a), np.sin(a)
    return pc + np.r_[rng.normal(0.0, nxy, 2), 0.0] if nxy else pc, np.array([c * u[0] - s * u[1], s * u[0] + c * u[1], 0.0])


def _place_hold(sim, pc, u, gx: float, gy: float) -> bool:
    """One continuous hold, both hands: over and onto the pillow, lift it place_lift, move it rigidly (turn and shift
    together, at most 8 cm a waypoint) to its pose, set it down, let go."""
    half = L.S.pillow_half
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    yaw = float(sim.r.yaw(sim.d))
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    g = P(sim, "place_g2") * half[1]
    near = np.array([-P(sim, "place_near2"), 0.0, 0.0])
    fl = 1.0 if u @ left > 0 else -1.0
    hold = {"left": pc + fl * g * u + near, "right": pc - fl * g * u + near}
    top = pc[2] + half[2] + 0.01
    sim.reach_over({h: np.array([v[0], v[1], top + 0.01]) for h, v in hold.items()}, 1.0, waist=True, clear=P(sim, "place_clear"))
    sim.reach({h: np.array([v[0], v[1], top - P(sim, "place_press")]) for h, v in hold.items()}, 0.5, waist=True)
    contact = P(sim, "pillow_contact")
    gaps = {h: sim.hand_gap(h, "pillow1") for h in hold}
    for t in range(3):
        if max(gaps.values()) <= contact:
            break
        sim.reach({h: sim.grasp_point(h) - np.array([0.0, 0.0, 0.015 if gaps[h] > contact else 0.0]) for h in hold},
                  0.4, waist=True)
        gaps = {h: sim.hand_gap(h, "pillow1") for h in hold}
    rg = {h: round(float(v), 3) for h, v in gaps.items()}
    if max(gaps.values()) > contact:
        sim.event("place miss", phase=4, pillow=[round(float(v), 3) for v in sim.d.xpos[b][:2]], gaps_m=rg,
                  hands={h: [round(float(v), 3) for v in sim.grasp_point(h)] for h in hold},
                  targets={h: [round(float(x), 3) for x in v] for h, v in hold.items()},
                  base=[round(float(v), 3) for v in sim.r.base_pos(sim.d)[:2]], yaw_deg=round(float(np.degrees(sim.r.yaw(sim.d))), 1))
        sim.reach({h: sim.grasp_point(h) + np.array([0.0, 0.0, 0.08]) for h in hold}, 0.4, waist=True)
        return False
    p0 = sim.d.xpos[b].copy()
    g0 = {h: sim.grasp_point(h) for h in hold}
    for h in hold:
        _pgrip(sim, h)
    ug = np.array([0.0, 1.0 if u[1] >= 0 else -1.0, 0.0])
    da = float(np.arctan2(u[0] * ug[1] - u[1] * ug[0], u @ ug))
    lift = np.array([0.0, 0.0, P(sim, "place_lift")])
    cg = np.array([gx, gy, p0[2]])
    if P(sim, "place_lift"):
        sim.reach({h: g0[h] + lift for h in hold}, 0.8, waist=True)
    far = max(float(np.linalg.norm((cg - p0)[:2])), abs(da) * g)
    n = max(1, int(np.ceil(far / 0.08)))
    for k in range(1, n + 1):
        f = k / n
        c, s = np.cos(f * da), np.sin(f * da)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        sim.reach({h: p0 + f * (cg - p0) + R @ (g0[h] - p0) + lift for h in hold}, 0.8, waist=True)
    held = [round(float(v), 3) for v in sim.d.xpos[b]]
    if P(sim, "place_lift"):
        c, s = np.cos(da), np.sin(da)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        sim.reach({h: cg + R @ (g0[h] - p0) + np.array([0.0, 0.0, 0.01]) for h in hold}, 0.8, waist=True)
    for h in hold:
        _prelease(sim, h)
    sim.reach({h: sim.grasp_point(h) + np.array([0.0, 0.0, 0.08]) for h in hold}, 0.5, waist=True)
    sim.event("place hold", start=[round(float(v), 3) for v in p0[:2]], turn_deg=round(float(np.degrees(da)), 1), waypoints=n,
              held=held, pillow=[round(float(v), 3) for v in sim.d.xpos[b][:2]], gaps_m=rg)
    return True


def _hands_clear(sim, stand: bool = True):
    """Both hands straight up, the body up, then the arms home: nothing sweeps across the pillow on the way out."""
    h = P(sim, "hands_clear")
    if not h:
        return False
    sides = ("left", "right")
    sim.reach({s_: sim.grasp_point(s_) + np.array([0.0, 0.0, h]) for s_ in sides}, 0.8, waist=True)
    if stand:
        sim.posture(height=0.74, pitch=0.0, ramp=0.8)
        sim.hold(0.3)
    sim.arms_home(0.8)
    return True


def _go_place(sim, result: dict, edge: float, gx: float, gy: float):
    """Stand near enough (no full crouch: the drag holds no weight) and place the pillow."""
    sim.posture(height=0.74, pitch=0.0, ramp=0.5)
    py = float(sim.body_pos("pillow1")[1])
    sim.step_to(edge - P(sim, "place_at"), py + P(sim, "place_mid") * (gy - py), tol=0.04, timeout=10.0)
    sim.posture(height=P(sim, "place_h"), pitch=P(sim, "lean"), ramp=0.5)
    sim.hold(0.5)
    _place_pillow(sim, result, gx, gy - DRAPE_DIR * P(sim, "place_bias"))
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    u = sim.d.xmat[b].reshape(3, 3)[:, 1]
    p = sim.body_pos("pillow1")
    result["placed_yaw_deg"] = round(float(np.degrees(np.arctan2(abs(u[0]), abs(u[1])))), 1)
    result["placed_err_m"] = round(float(np.hypot(p[0] - gx, p[1] - gy)), 3)
    result["placed_dx_m"] = round(float(p[0] - gx), 3)
    result["placed_z"] = round(float(p[2]), 3)
    sim.event("pillow placed", pillow=[round(float(v), 3) for v in p], goal=[round(gx, 3), round(gy, 3)],
              err_m=result["placed_err_m"], yaw_deg=result["placed_yaw_deg"])


def run_place(opts: dict, summary) -> dict:
    """The swap's hand-off alone, about a minute a run: the bare pillow starts as the take-off leaves it (from_dx,
    from_dy, from_yaw from its goal; with seed > 0 randomized around that), the clean case flat at its place."""
    sim = _scene(opts, apart=True)
    sim.tint("case1", CLEAN)
    result = {"task": "pillow_place", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    global DRAPE_DIR
    DRAPE_DIR = -1
    op = bags.opening(L.S.case_count)
    nx = L.S.case_count[0]
    edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    ja = sim.m.jnt_qposadr[sim.m.body_jntadr[b]]
    E = sim.cloth_xyz("case1")[op[:nx]]
    mouth = E.mean(axis=0)
    gy = float(mouth[1] + DRAPE_DIR * (L.S.pillow_half[1] + GAP))
    gx = float(edge + P(sim, "in_x"))
    rng = np.random.default_rng(int(P(sim, "seed")) + 1000)
    k = 1.0 if P(sim, "seed") else 0.0
    yaw = np.radians(P(sim, "from_yaw") + k * rng.uniform(-25.0, 25.0))
    sim.d.qpos[ja:ja + 2] = [gx + P(sim, "from_dx") + k * rng.uniform(-0.08, 0.08), gy + P(sim, "from_dy") + k * rng.uniform(-0.12, 0.12)]
    sim.d.qpos[ja + 3:ja + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    mujoco.mj_forward(sim.m, sim.d)
    sim.hold(1.0)
    try:
        _go_place(sim, result, edge, gx, gy)
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    return _finish(sim, result, summary)


def _place_pillow(sim, result: dict, gx: float, gy: float):
    """The swap's hand-off: the take-off leaves the bare pillow about 0.2 m too deep and 31 deg off square. Drag it to
    the put-on's start in three kinds of move, each an honest hold (hand_gap), at most 10 cm, let go, again:
    1. both hands, close together in line with its centre, straight toward or away from the robot: its heading stays
       (batch 99);
    2. one hand on an end, the deep one pulled in or the near one pushed out: it pivots square (wide two-handed holds
       turned it further off, 33 -> 74 deg: each hand coming down on an end shoved it 6-8 cm, batch 99);
    3. one hand on its centre line, towed along the bed."""
    half = L.S.pillow_half
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    pp = lambda: [round(float(v), 3) for v in sim.d.xpos[b][:2]]
    contact = P(sim, "pillow_contact")
    misses = 0
    last = 0
    best, stale = 1e9, 0
    for k in range(int(P(sim, "place_steps"))):
        pc = sim.d.xpos[b].copy()
        u = sim.d.xmat[b].reshape(3, 3)[:, 1].copy()
        u[2] = 0.0
        u /= (np.linalg.norm(u) or 1.0)
        pc, u = _pseen(sim, pc, u)
        off = float(np.degrees(np.arctan2(abs(u[0]), abs(u[1]))))
        dx, dy = float(pc[0] - gx), float(gy - pc[1])
        # no longer improving: stop (a goal past the mouth can't be reached, the pillow meets the case: 20 holds at 1 cm)
        score = abs(dx) + abs(dy) + np.radians(off) * half[1]
        if score < best - 0.01:
            best, stale = score, 0
        else:
            stale += 1
            if stale >= 3:
                sim.event("place stale", score=round(float(score), 3))
                break
        if P(sim, "place_restep"):
            # stand over the pillow again before a new hold: left behind 20-30 cm to one side, the far hand stopped 7-13
            # cm above it, reaching across the body, three misses and no placement (batch 127)
            want = float(pc[1] + P(sim, "place_mid") * (gy - pc[1]))
            if abs(float(sim.r.base_pos(sim.d)[1]) - want) > P(sim, "place_restep"):
                edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
                if not _hands_clear(sim):
                    _withdraw(sim)
                last = 0
                sim.posture(height=0.74, pitch=0.0, ramp=0.5)
                sim.step_to(edge - P(sim, "place_at"), want, tol=0.04, timeout=8.0)
                sim.posture(height=P(sim, "place_h"), pitch=P(sim, "lean"), ramp=0.5)
                sim.hold(0.5)
                pc = sim.d.xpos[b].copy()
        yaw = float(sim.r.yaw(sim.d))
        left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        turn = off > P(sim, "place_yaw")
        if P(sim, "place_mode") == "hold" and dx <= P(sim, "place_x1") and (turn or abs(dx) > P(sim, "place_x2") or abs(dy) > 0.04):
            if last:
                _withdraw(sim)
            last = 0
            if _place_hold(sim, pc, u, gx, gy):
                misses = 0
            else:
                misses += 1
                if misses >= 3:
                    break
            continue
        if dx > P(sim, "place_x1") or (not turn and abs(dx) > P(sim, "place_x2")):
            phase = 1
            near = np.array([-P(sim, "place_near"), 0.0, 0.0])
            ends = {1.0: pc + P(sim, "place_g") * half[1] * u + near, -1.0: pc - P(sim, "place_g") * half[1] * u + near}
            fl = 1.0 if u @ left > 0 else -1.0
            hold = {"left": ends[fl], "right": ends[-fl]}
            lim = dx - P(sim, "place_x1") if turn else dx
            move = {h: np.array([-float(np.clip(lim, -0.10, 0.10)), 0.0]) for h in hold}
        elif turn:
            # still too deep: the deep end comes in; at or past the goal's depth: the near end goes out (same turn)
            # (only pulling the deep end took the centre 0.21 m in over the pivot, past the mattress edge: batch 100)
            phase = 2
            f = 1.0 if u[0] > 0 else -1.0
            sg = 1.0 if dx > 0 else -1.0
            side = "left" if sg * f * (u @ left) > 0 else "right"
            arm = P(sim, "place_pivot_g") * half[1]
            hold = {side: pc + sg * f * arm * u + np.array([-0.02, 0.0, 0.0])}
            move = {side: np.array([-sg * min(0.10, arm * abs(u[0])), 0.0])}
        elif abs(dy) > 0.04:
            phase = 3
            side = "left" if dy * (left[1]) > 0 else "right"
            hold = {side: pc + np.array([-0.05, 0.0, 0.0])}
            move = {side: np.array([0.0, float(np.clip(dy, -0.10, 0.10))])}
        else:
            break
        if phase != last and last:      # the free arm off the pillow before a one-handed move
            _withdraw(sim)
        last = phase
        top = pc[2] + half[2] + 0.01
        sim.reach_over({h: np.array([v[0], v[1], top + 0.01]) for h, v in hold.items()}, 1.0, waist=True, clear=P(sim, "place_clear"))
        sim.reach({h: np.array([v[0], v[1], top - P(sim, "place_press")]) for h, v in hold.items()}, 0.5, waist=True)
        gaps = {h: sim.hand_gap(h, "pillow1") for h in hold}
        for t in range(3):
            if max(gaps.values()) <= contact:
                break
            sim.reach({h: sim.grasp_point(h) - np.array([0.0, 0.0, 0.015 if gaps[h] > contact else 0.0]) for h in hold},
                      0.4, waist=True)
            gaps = {h: sim.hand_gap(h, "pillow1") for h in hold}
        before = pp()
        rgaps = {h: round(float(v), 3) for h, v in gaps.items()}
        if max(gaps.values()) > contact:
            sim.event("place miss", phase=phase, pillow=before, gaps_m=rgaps, top=round(float(top), 3),
                      hands={h: [round(float(v), 3) for v in sim.grasp_point(h)] for h in hold},
                      targets={h: [round(float(x), 3) for x in v[:2]] for h, v in hold.items()},
                      base=[round(float(v), 3) for v in sim.r.base_pos(sim.d)[:2]], yaw_deg=round(float(np.degrees(sim.r.yaw(sim.d))), 1))
            misses += 1
            if misses >= 3:
                break
            sim.reach({h: sim.grasp_point(h) + np.array([0.0, 0.0, 0.08]) for h in hold}, 0.4, waist=True)
            continue
        misses = 0
        g0 = {h: sim.grasp_point(h) for h in hold}
        for h in hold:
            if phase == 1 and P(sim, "place_pull_rigid"):
                # the straight pull with the old lock to the wrist: 12 cm a pull, its heading kept (batch 99); under
                # the flat grip it stalled and went deeper (batches 109, 110). The flat grip is for the final hold
                sim.grip("pillow1", h)
            else:
                _pgrip(sim, h)
        sim.reach({h: g0[h] + np.r_[move[h], 0.01] for h in hold}, 1.0, waist=True)
        for h in hold:
            _prelease(sim, h)
        sim.reach({h: sim.grasp_point(h) + np.array([0.0, 0.0, 0.06]) for h in hold}, 0.4, waist=True)
        sim.event("place move", phase=phase, start=[round(float(v), 3) for v in pc[:2]], held_at=before, pillow=pp(),
                  yaw_off_deg=round(off, 1), gaps_m=rgaps)
    before = pp()
    if not _hands_clear(sim):
        _withdraw(sim)
    sim.event("place withdrawn", pillow_before=before, pillow=pp())


REACH_G1 = 0.62     # m, shoulder to a hold point, horizontal (sim.REACH 0.53 straight + waist and lean)


def _push_home(sim, result: dict):
    half = L.S.pillow_half
    _crouch(sim)
    if P(sim, "ld_square"):
        _square_pillow(sim, result)
    for k in range(int(P(sim, "ld_push"))):
        bare = bare_end(sim)
        if bare <= 0.03:
            break
        p = sim.body_pos("pillow1")
        C = sim.cloth_xyz(ON_CASE)
        ax = C[bags.closed_end(L.S.case_count)].mean(axis=0) - p
        ax[2] = 0.0
        ax /= (np.linalg.norm(ax) or 1.0)
        yaw = float(sim.r.yaw(sim.d))
        left_dir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        ch = "left" if ax @ left_dir > 0 else "right"           # the case hand on the closed end's side
        ph = "right" if ch == "left" else "left"
        top = p[2] + half[2] + 0.01
        closed = p + ax * (half[1] - P(sim, "ld_back"))
        closed[2] = top
        bare_pt = p - ax * (half[1] - min(bare, 0.1) / 2 - 0.02)
        bare_pt[2] = top
        mid = (closed + bare_pt) / 2
        here = sim.r.base_pos(sim.d)[:2].copy()
        if abs(mid[1] - here[1]) > 0.05:      # side-step so each hand has its end in front of it (the right hand
            # missed the bare end by 0.16-0.36 m, the robot left of the pillow: batch 59)
            sim.posture(height=0.74, pitch=0.0, ramp=0.5)
            sim.step_to(here[0], mid[1], tol=0.03, timeout=8.0)
            sim.hold(0.3)
            sim.event("push side-step", dy=round(float(mid[1] - here[1]), 3))
            _crouch(sim)
        sim.reach_over({ch: closed + [0.0, 0.0, 0.02]}, 1.0, waist=True, clear=0.05)
        sim.reach({ch: closed - [0.0, 0.0, 0.02]}, 0.5, waist=True)
        bx = P(sim, "ld_box") or 0.06
        n = int(sim.grab(ch, cloths=(ON_CASE,), box=(bx, bx, 0.06)))
        held = _hold_pillow(sim, ph, bare_pt)
        sim.event("push grip", case_hand=ch, case_points=n, pillow_held=bool(held), bare_m=bare,
                  target=[round(float(v), 3) for v in bare_pt],
                  hand=[round(float(v), 3) for v in sim.grasp_point(ph)],
                  base=[round(float(v), 3) for v in sim.r.base_pos(sim.d)[:2]],
                  pillow=[round(float(v), 3) for v in sim.body_pos("pillow1")])
        if held:
            sim.reach({ph: sim.grasp_point(ph) + ax * P(sim, "ld_push_step"), ch: sim.grasp_point(ch)}, 0.8,
                      waist=True)
            sim.grip("pillow1", ph, on=False)
            sim.release(ph)
        sim.release(ch)
        sim.event("pushed", bare_m=bare_end(sim), cover=round(float(cover(sim)), 3))
        result.setdefault("push_bare", []).append(bare_end(sim))
        _withdraw(sim)
        if not held:
            break


def _tuck_mouth(sim, result: dict, top_edge):
    """The last 5-10 cm: the pillow lies in the case with its mouth end bare (cover() 1.0, bare_end 0.1 m: the first
    pass's video). The hand nearer the mouth takes the mouth's top edge (by contact) and tugs it ld_tuck_step out
    along the pillow, a little up so it rides over the end; the other holds the pillow still; let go; again."""
    half = L.S.pillow_half
    _crouch(sim)
    for k in range(int(P(sim, "ld_tuck"))):
        bare = bare_end(sim)
        if bare <= 0.03:
            break
        p = sim.body_pos("pillow1")
        C = sim.cloth_xyz(ON_CASE)
        ax = C[bags.closed_end(L.S.case_count)].mean(axis=0) - p
        ax[2] = 0.0
        ax /= (np.linalg.norm(ax) or 1.0)
        out = -ax                                            # toward the mouth end
        E = C[top_edge]
        yaw = float(sim.r.yaw(sim.d))
        left_dir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        th = "left" if out @ left_dir > 0 else "right"       # the tugging hand on the mouth's side
        hh = "right" if th == "left" else "left"
        held = _hold_pillow(sim, hh, p + ax * 0.12 + np.array([0.0, 0.0, half[2] + 0.01]))
        n = _press_grab(sim, th, top_edge, E.mean(axis=0) + np.array([0.0, 0.0, 0.01]))
        sim.event("tuck grip", hand=th, points=int(n), pillow_held=bool(held), bare_m=bare)
        if n:
            g = sim.grasp_point(th)
            sim.reach({th: g + out * P(sim, "ld_tuck_step") + np.array([0.0, 0.0, 0.02])}, 0.8, waist=True)
            sim.release(th)
        if held:
            sim.grip("pillow1", hh, on=False)
            sim.release(hh)
        sim.event("tucked", bare_m=bare_end(sim), cover=round(float(cover(sim)), 3))
        result.setdefault("tuck_bare", []).append(bare_end(sim))
        _withdraw(sim)
        if not n:
            break


def _shake(sim, hs):
    """Both hands in phase, down then up, ld_shake_amp each way (the human tug: arm_targets.py)."""
    a = P(sim, "ld_shake_amp")
    for _ in range(int(P(sim, "ld_shakes"))):
        sim.reach({h: sim.grasp_point(h) - [0.0, 0.0, a] for h in hs}, P(sim, "ld_shake_down_s"), waist=True,
                  settle=0.0)
        sim.reach({h: sim.grasp_point(h) + [0.0, 0.0, a] for h in hs}, P(sim, "ld_shake_up_s"), waist=True,
                  settle=0.0)


def _stroke_on_liftdrop2(sim, result: dict, top_edge):
    """liftdrop with both hands at the pillow's covered end's two corners (as in every YouTube how-to: the hands in the
    case's corners, the pillow's corners through it): each hand holds the pillow (hand_gap through the case) and the
    case under its palm (a palm-sized box grip: the case's closed end lies on the pillow just under the palm, out of
    the fingertip radius: one hand took 0 points, 2026-11-07); both lift 10 cm a step (one arm raised the 0.9 kg
    pillow only 0.16-0.21 m), shake, lay it down."""
    half = L.S.pillow_half
    _crouch(sim)
    if P(sim, "ld_square") and P(sim, "ld_square_each"):   # also before each lift (the lift-drop turns it 34 deg)
        _square_pillow(sim, result)
    p = sim.body_pos("pillow1")
    C = sim.cloth_xyz(ON_CASE)
    closed_i = bags.closed_end(L.S.case_count)
    ax = C[closed_i].mean(axis=0) - p
    ax[2] = 0.0
    ax /= (np.linalg.norm(ax) or 1.0)
    side_v = np.array([-ax[1], ax[0], 0.0])               # across the pillow
    end = p + ax * (half[1] - P(sim, "ld_back")) + np.array([0.0, 0.0, half[2] + 0.01])
    if P(sim, "ld_follow"):
        here = sim.r.base_pos(sim.d)[:2].copy()
        if abs(end[1] - here[1]) > P(sim, "ld_follow"):
            sim.posture(height=0.74, pitch=0.0, ramp=0.5)
            sim.step_to(here[0], float(end[1] - np.sign(end[1] - here[1]) * 0.08), tol=0.04, timeout=10.0)
            sim.hold(0.3)
            sim.event("ld side-step", dy=round(float(end[1] - here[1]), 3))
            _crouch(sim)
            p = sim.body_pos("pillow1")
            end = p + ax * (half[1] - P(sim, "ld_back")) + np.array([0.0, 0.0, half[2] + 0.01])
    w = half[0] - 0.05
    # which hand takes which corner: the one on its own side of the robot
    yaw = float(sim.r.yaw(sim.d))
    left_dir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    a, b = end + w * side_v, end - w * side_v
    holds = {"left": a, "right": b} if (a - b) @ left_dir > 0 else {"left": b, "right": a}
    if str(P(sim, "ld_hands")) in ("left", "right"):
        holds = {str(P(sim, "ld_hands")): holds[str(P(sim, "ld_hands"))]}
    sim.reach_over({h: q + [0.0, 0.0, 0.02] for h, q in holds.items()}, 1.2, waist=True, clear=0.05)
    sim.reach({h: q - [0.0, 0.0, 0.02] for h, q in holds.items()}, 0.5, waist=True)
    held = []
    for h in holds:
        gap = sim.hand_gap(h, "pillow1")
        if gap > P(sim, "pillow_contact"):
            sim.event("pillow no contact", side=h, gap_m=round(gap, 3))
            continue
        bx = P(sim, "ld_box")
        n = sim.grab(h, cloths=(ON_CASE,), box=(bx, bx, 0.06)) if bx else 0
        sim.grip("pillow1", h)
        held.append((h, n))
    sim.event("corners held", held=[[h, int(n)] for h, n in held])
    if not held:
        _withdraw(sim)
        return
    top = sim.layout.mattress_top
    lift_to = top + P(sim, "ld_lift")
    hs = [h for h, _ in held]
    for k in range(8):
        g = {h: sim.grasp_point(h) for h in hs}
        if min(v[2] for v in g.values()) >= lift_to - 0.02:
            break
        sim.reach({h: np.array([v[0] - 0.02, v[1], min(lift_to, v[2] + 0.10)]) for h, v in g.items()}, 0.7,
                  waist=True)
    if P(sim, "ld_stand") > 0:
        sim.posture(height=P(sim, "ld_stand"), pitch=P(sim, "ld_stand_pitch"), ramp=2.0)
        sim.hold(0.5)
        for k in range(4):           # and on up in 10 cm steps, standing, to ld_lift above the mattress
            g = {h: sim.grasp_point(h) for h in hs}
            if min(v[2] for v in g.values()) >= lift_to - 0.02:
                break
            sim.reach({h: np.array([v[0], v[1], min(lift_to, v[2] + 0.10)]) for h, v in g.items()}, 0.7,
                      waist=True)
        sim.event("stood up", end_z=round(float(min(sim.grasp_point(h)[2] for h in hs) - top), 3),
                  cover=round(float(cover(sim)), 3))
    _shake(sim, hs)
    sim.hold(0.6)
    sim.event("lifted", cover=round(float(cover(sim)), 3),
              end_z=round(float(min(sim.grasp_point(h)[2] for h in hs) - top), 3))
    if P(sim, "ld_free_case") and cover(sim) >= P(sim, "ld_free_min"):
        # let go of the case, keep the pillow: its closed end rests on the raised end and gravity takes it further
        # down (laid down with the case still pinned, the coverage fell from 0.45-0.70 in the air to 0-0.27: the
        # held closed end dragged it back as the pillow came down, 2026-11-07)
        for h in hs:
            sim.pinch.open(sim.d, h)
        _shake(sim, hs)
        sim.hold(0.6)
        sim.event("case freed", cover=round(float(cover(sim)), 3), bare_m=bare_end(sim))
    if P(sim, "ld_relatch") and P(sim, "ld_free_case"):
        bx = P(sim, "ld_box") or 0.06
        n = {h: int(sim.grab(h, cloths=(ON_CASE,), box=(bx, bx, 0.06))) for h in hs}
        sim.event("case relatched", points=n, cover=round(float(cover(sim)), 3))
    if P(sim, "ld_stand") > 0:      # back down to the crouch before laying it on the bed
        sim.posture(height=P(sim, "crouch"), pitch=P(sim, "lean"), ramp=2.0)
    if P(sim, "ld_lay_arc"):
        b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
        u = sim.d.xmat[b].reshape(3, 3)[:, 1]               # the pillow's length axis
        pc = sim.d.xpos[b].copy()
        ends = [pc + u * half[1], pc - u * half[1]]
        B = min(ends, key=lambda e: e[2])                    # the end resting on the mattress: the pivot
        g0 = {h: sim.grasp_point(h) for h in hs}
        goal_z = top + half[2] + 0.04
        n = 4
        for k in range(1, n + 1):                            # in steps: each hand on its circle round B
            way = {}
            for h, g in g0.items():
                r = g - B
                R = float(np.linalg.norm(r))
                z = g[2] + (goal_z - g[2]) * k / n
                dz = z - B[2]
                hor = r.copy()
                hor[2] = 0.0
                hor /= (np.linalg.norm(hor) or 1.0)
                way[h] = B + hor * np.sqrt(max(R * R - dz * dz, 0.0)) + np.array([0.0, 0.0, dz])
            sim.reach(way, P(sim, "ld_lay_s") / n, waist=True)
        sim.event("arc laid", pivot=[round(float(v), 3) for v in B], moved_m=round(float(np.linalg.norm(
            sim.body_pos("pillow1")[:2] - pc[:2])), 3))
    sim.reach({h: np.array([sim.grasp_point(h)[0], sim.grasp_point(h)[1], top + half[2] + 0.04]) for h in hs},
              P(sim, "ld_lay_s") if not P(sim, "ld_lay_arc") else 0.5, waist=True)
    for h in hs:
        sim.release(h)
        sim.grip("pillow1", h, on=False)
    sim.event("laid down", cover=round(float(cover(sim)), 3), bare_m=bare_end(sim))
    _withdraw(sim)


def _stroke_on_stuff(sim, result: dict, top_edge):
    """pillow_on by stuffing (the user, 2026-11-07: "stuff the pillow into the case, not push it in"; his put-on
    videos, docs/human-demos.md: one hand lifts the top layer of the mouth, the other takes the pillow's end, presses it
    down a little and feeds it in under the lifted layer, the hands close together). Per stroke: the case hand takes
    the mouth's top layer by contact and lifts it just above the pillow; the pillow hand presses on the pillow
    stuff_back behind its entering end (squeezing it), eases, holds, and feeds it stuff_step in while the case hand
    holds the mouth still; both let go. Strokes repeat with new holds (the user's 10 cm rule)."""
    half = L.S.pillow_half
    ch, ph = ("left", "right") if DRAPE_DIR < 0 else ("right", "left")   # case hand, pillow hand
    _crouch(sim)
    if P(sim, "on_bring") and not getattr(sim, "_on_brought", False):
        sim._on_brought = True       # the pillow and the case's mouth dragged near first (0.6-0.7 m: out of reach)
        _on_bring_near(sim, result, top_edge)
    top = sim.layout.mattress_top
    E = sim.cloth_xyz(ON_CASE)[top_edge]
    n = _press_grab(sim, ch, top_edge, E.mean(axis=0) + np.array([0.0, 0.0, 0.01]))
    result.setdefault("pinched", []).append(n)
    if not n:
        _withdraw(sim)
        return
    p = sim.body_pos("pillow1")
    pillow_top = p[2] + half[2]
    gl = sim.grasp_point(ch)
    sim.reach({ch: np.array([gl[0], gl[1], max(gl[2], pillow_top + P(sim, "stuff_mouth"))])}, 0.5, waist=True)
    # the pillow's entering end points at the case: -DRAPE_DIR along y from the pillow's middle is its far end;
    # stuff_hold exposed: hold it by its bare end instead and push from behind (the case started over the other end)
    sgn = DRAPE_DIR if P(sim, "stuff_hold") == "exposed" else -DRAPE_DIR
    ent = p + np.array([0.0, sgn * (half[1] - P(sim, "stuff_back")), half[2] + 0.01])
    sim.reach_over({ph: ent + [0.0, 0.0, 0.02]}, 1.0, waist=True, clear=0.05)
    sim.reach({ph: ent - [0.0, 0.0, P(sim, "stuff_squeeze")]}, 0.5, waist=True)     # press it down a little
    gap = sim.hand_gap(ph, "pillow1")
    if gap > P(sim, "pillow_contact"):
        sim.event("pillow no contact", side=ph, gap_m=round(gap, 3))
        sim.release(ch)
        _withdraw(sim)
        return
    if P(sim, "ease_press"):     # (welded mid-press, the first move had thrown the pillow: 189 N, try 12)
        sim.reach({ph: sim.grasp_point(ph) + np.array([0.0, 0.0, P(sim, "ease_press")])}, 0.4, waist=True)
    sim.grip("pillow1", ph)
    step = P(sim, "stuff_step")
    gp = sim.grasp_point(ph)
    # feed it in: toward the case (-DRAPE_DIR along y), slightly up so its end rides under the lifted top layer
    sim.reach({ph: gp + np.array([0.0, -DRAPE_DIR * step, 0.01]), ch: sim.grasp_point(ch)}, 0.8, waist=True)
    sim.grip("pillow1", ph, on=False)
    sim.release(ch)
    sim.event("stuffed", inside=round(float(inside(sim)), 3), cover=round(float(cover(sim)), 3),
              hands_apart_m=round(float(np.linalg.norm(sim.grasp_point(ch) - sim.grasp_point(ph))), 3))
    _withdraw(sim)


def _stroke_on_drape(sim, result: dict, top_edge):
    """pillow_on by draping (found 2026-11-07: with the mouth lifted 0.30-0.36 m and let go, the case came 50 % onto the
    pillow, cloth above and below it, though the pillow was never held): the left hand takes the top layer of the
    opening, lifts it high (a tall mouth), carries it drape_dy along the pillow over its end, lowers it onto the
    pillow and lets go; the right hand meanwhile presses on the pillow's far end (a press, no hold) so the pillow
    stays put and its near end lifts a little for the bottom layer. One stroke per 10-20 cm, a new hold each."""
    half = L.S.pillow_half
    _crouch(sim)
    top = sim.layout.mattress_top
    ch, ph = ("left", "right") if DRAPE_DIR < 0 else ("right", "left")   # case hand, press hand
    E = sim.cloth_xyz(ON_CASE)[top_edge]
    n = _press_grab(sim, ch, top_edge, E.mean(axis=0) + np.array([0.0, 0.0, 0.01]))
    result.setdefault("pinched", []).append(n)
    if not n:
        _withdraw(sim)
        return
    gl = sim.grasp_point(ch)
    lift = top + P(sim, "on_lift")
    now = inside(sim)
    if P(sim, "drape_low_after") and now >= P(sim, "drape_low_after"):
        # partly on: lift the mouth just clear of the pillow's top and slide it on; lifting it 0.3 m again peeled it
        # back off (inside zig-zagged 75 -> 25 -> 75 %, 2026-11-07)
        lift = sim.body_pos("pillow1")[2] + half[2] + P(sim, "drape_low")
    sim.reach({ch: np.array([gl[0], gl[1], lift])}, 0.6, waist=True)
    if P(sim, "drape_press"):
        p = sim.body_pos("pillow1")
        far = p + np.array([0.0, DRAPE_DIR * (half[1] - 0.08), half[2]])
        sim.reach_over({ph: far + [0.0, 0.0, 0.01]}, 1.0, waist=True, clear=0.06)
        sim.reach({ph: far - [0.0, 0.0, P(sim, "drape_press")]}, 0.5, waist=True)
    gl = sim.grasp_point(ch)
    sim.reach({ch: gl + np.array([0.0, DRAPE_DIR * P(sim, "drape_dy"), 0.0])}, 0.8, waist=True)
    pt = sim.body_pos("pillow1")[2] + half[2] + 0.03
    gl = sim.grasp_point(ch)
    sim.reach({ch: np.array([gl[0], gl[1], max(pt, top + 0.05)])}, 0.6, waist=True)
    sim.release(ch)
    sim.event("draped", inside=round(float(inside(sim)), 3), cover=round(float(cover(sim)), 3))
    _withdraw(sim)


def _stroke_on_start(sim, result: dict, top_edge):
    """Start the flat case on the pillow (start_mode "lift"): the case hand takes the mouth's top layer first (by
    contact; holding the pillow first left it 0 points every time, the shared waist pulls the free hand back:
    batch 69) and lifts it; then the pillow hand holds the pillow behind its middle (honest hold) and lifts it level
    st_raise off the mattress; the case hand carries the mouth over the pillow's near end, st_over onto it in at most
    10 cm moves, lowers it on the pillow and lets go; the pillow is set down on the case's bottom layer."""
    half = L.S.pillow_half
    _crouch(sim)
    top = sim.layout.mattress_top
    ch, ph = ("left", "right") if DRAPE_DIR < 0 else ("right", "left")
    E = sim.cloth_xyz(ON_CASE)[top_edge]
    n = _press_grab(sim, ch, top_edge, E.mean(axis=0) + np.array([0.0, 0.0, 0.01]))
    result.setdefault("pinched", []).append(n)
    if not n:
        sim.event("started", points=0, inside=round(float(inside(sim)), 3), cover=round(float(cover(sim)), 3))
        _withdraw(sim)
        return
    g = sim.grasp_point(ch)
    sim.reach({ch: np.array([g[0], g[1], top + 2 * half[2] + P(sim, "st_raise") + 0.08])}, 0.6, waist=True)
    p = sim.body_pos("pillow1")
    hold = p + np.array([0.0, DRAPE_DIR * 0.08, half[2] + 0.01])
    keep = sim.grasp_point(ch)
    held = False
    sim.reach_over({ph: hold + [0.0, 0.0, 0.01]}, 1.0, waist=True, clear=0.06)
    sim.reach({ph: hold - [0.0, 0.0, 0.02], ch: keep}, 0.5, waist=True)
    if sim.hand_gap(ph, "pillow1") <= P(sim, "pillow_contact"):
        sim.grip("pillow1", ph)
        held = True
        raise_to = sim.grasp_point(ph)[2] + P(sim, "st_raise")
        for k in range(3):
            g = sim.grasp_point(ph)
            if g[2] >= raise_to - 0.01:
                break
            sim.reach({ph: np.array([g[0], g[1], min(raise_to, g[2] + 0.10)]), ch: sim.grasp_point(ch)}, 0.7,
                      waist=True)
    near_end = sim.body_pos("pillow1")[1] - DRAPE_DIR * half[1]
    goal_y = near_end + DRAPE_DIR * P(sim, "st_over")
    for k in range(6):
        g = sim.grasp_point(ch)
        dy = goal_y - g[1]
        if dy * DRAPE_DIR <= 0.01:
            break
        hold_ph = {ph: sim.grasp_point(ph)} if held else {}
        sim.reach({ch: g + np.array([0.0, np.sign(dy) * min(abs(dy), 0.10), 0.0]), **hold_ph}, 0.7, waist=True)
    g = sim.grasp_point(ch)
    sim.reach({ch: np.array([g[0], g[1], sim.body_pos("pillow1")[2] + half[2] + 0.02])}, 0.5, waist=True)
    sim.release(ch)
    if held:
        g = sim.grasp_point(ph)
        sim.reach({ph: np.array([g[0], g[1], top + 2 * half[2] + 0.01])}, 1.0, waist=True)
        sim.grip("pillow1", ph, on=False)
        sim.release(ph)
    sim.event("started", points=int(n), pillow_held=held, inside=round(float(inside(sim)), 3),
              cover=round(float(cover(sim)), 3))
    _withdraw(sim)


def _stroke_on_corner_start(sim, result: dict, top_edge):
    """Start the flat case with the user's own grip (docs/human-demos.md: "fingers under the top layer with the pillow
    corner", "pinch the case edge together with the pillow corner through it"): each hand pinches a point of the
    mouth's top edge (the two reachable points furthest apart: the far corner is ~1 m from the base), carries it to the
    pillow's near end, above the same spot across the pillow, lowers it there and holds the pillow through it (honest:
    hand_gap). Holding cloth and pillow, both hands lift the end 8 cm and carry it cs_carry over the case's bottom
    layer (10 cm moves), lower it and let go: the end lies between the layers."""
    half = L.S.pillow_half
    _crouch(sim)
    C = sim.cloth_xyz(ON_CASE)
    E = C[top_edge]
    sh = {h: sim.d.xpos[sim._shoulder[h]] for h in ("left", "right")}
    reach = [min(np.linalg.norm((E[i] - sh[h])[:2]) for h in sh) < REACH_G1 + 0.05 for i in range(len(E))]
    ok = [i for i in range(len(E)) if reach[i]]
    if len(ok) < 2:
        sim.event("corner start out of reach", reachable=len(ok))
        result.setdefault("pinched", []).append(0)
        _withdraw(sim)
        return
    i0 = min(ok, key=lambda i: E[i][0])                  # nearest the robot
    i1 = max(ok, key=lambda i: np.linalg.norm(E[i][:2] - E[i0][:2]))
    pts = {}
    yaw = float(sim.r.yaw(sim.d))
    left_dir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    # left hand to the point further to the robot's left
    a, b = (i0, i1) if (E[i0] - E[i1]) @ left_dir > 0 else (i1, i0)
    pts = {"left": a, "right": b}
    n = {}
    for h, i in pts.items():
        # any point of the top edge may be taken (limited to the 3 around the target, 0-1 points: batch 72)
        n[h] = int(_press_grab(sim, h, top_edge, E[i] + np.array([0.0, 0.0, 0.01])))
    sim.event("corner pinch", points=n)
    hs = [h for h in n if n[h]]
    if not hs:
        _withdraw(sim)
        return
    p = sim.body_pos("pillow1")
    end_y = p[1] - DRAPE_DIR * (half[1] - 0.04)
    top = p[2] + half[2]
    goal = {}
    for h in hs:
        g = sim.grasp_point(h)
        x = float(np.clip(g[0], p[0] - half[0] + 0.04, p[0] + half[0] - 0.04))
        goal[h] = np.array([x, end_y, top + 0.01])
    sim.reach({h: sim.grasp_point(h) + np.array([0.0, 0.0, 0.08]) for h in hs}, 0.5, waist=True)
    for k in range(6):                                   # over to the pillow's end, 10 cm moves
        g = {h: sim.grasp_point(h) for h in hs}
        d = {h: (goal[h] + [0.0, 0.0, 0.07]) - g[h] for h in hs}
        m = max(float(np.linalg.norm(v[:2])) for v in d.values())
        if m < 0.02:
            break
        sc = min(1.0, 0.10 / m)
        sim.reach({h: g[h] + np.r_[d[h][:2] * sc, d[h][2]] for h in hs}, 0.7, waist=True)
    sim.reach({h: goal[h] - np.array([0.0, 0.0, 0.02]) for h in hs}, 0.5, waist=True)
    held = [h for h in hs if sim.hand_gap(h, "pillow1") <= P(sim, "pillow_contact")]
    for h in held:
        sim.grip("pillow1", h)
    sim.event("corner hold", pillow_held=held, cover=round(float(cover(sim)), 3))
    if held:
        sim.reach({h: sim.grasp_point(h) + np.array([0.0, 0.0, 0.08]) for h in held}, 0.6, waist=True)
        left = P(sim, "cs_carry")
        while left > 0.005:
            st = min(0.10, left)
            sim.reach({h: sim.grasp_point(h) + np.array([0.0, -DRAPE_DIR * st, 0.0]) for h in held}, 0.8, waist=True)
            left -= st
        sim.reach({h: sim.grasp_point(h) - np.array([0.0, 0.0, 0.08]) for h in held}, 0.6, waist=True)
    for h in hs:
        if h in held:
            sim.grip("pillow1", h, on=False)
        sim.release(h)
    sim.event("started", points=int(sum(n.values())), pillow_held=bool(held), inside=round(float(inside(sim)), 3),
              cover=round(float(cover(sim)), 3))
    _withdraw(sim)


def _case_marks(sim) -> dict:
    """Where the case's parts are along the bed: its open edge's top and bottom layer and its closed end (y means)."""
    C = sim.cloth_xyz(ON_CASE)
    op = bags.opening(L.S.case_count)
    nx = L.S.case_count[0]
    return {"top_y": round(float(C[op[:nx], 1].mean()), 3), "bot_y": round(float(C[op[nx:], 1].mean()), 3),
            "closed_y": round(float(C[bags.closed_end(L.S.case_count), 1].mean()), 3),
            "top_z": round(float(C[op[:nx], 2].mean()), 3), "bot_z": round(float(C[op[nx:], 2].mean()), 3)}


def _tent_shove(sim, ch: str, ph: str, mouth_at):
    """The feed by contact alone: the pillow hand goes behind the pillow's back end and pushes it toward the mouth in
    10 cm steps, no hold given. Batch 134: every feed that went well had the hand dragging or shoving the pillow
    between holds, up to 7 cm with the hand behind its end; the tidy holds on failing seeds moved it 5-8 cm a feed."""
    half = L.S.pillow_half
    b = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    def axis():
        u = sim.d.xmat[b].reshape(3, 3)[:, 1].copy()
        return u if u[1] * -DRAPE_DIR > 0 else -u
    back = half[1] + P(sim, "tent_shove_gap")
    p = sim.body_pos("pillow1")
    z = p[2] + P(sim, "tent_shove_z")
    dxr = np.array([-P(sim, "tent_shove_dx"), 0.0, 0.0])
    start = p - back * axis() + dxr
    start[2] = z
    # the back of the hand: the fingers curl toward +y in the right hand's grasp frame and -y in the left's (measured),
    # so its back is -y (right) or +y (left); it faces the push direction, along the bed toward the mouth
    face = np.array([0.0, -1.0 if ph == "right" else 1.0, 0.0])
    if P(sim, "tent_shove_edge"):
        face = np.array([0.0, 0.0, -1.0])
    pdir = np.array([0.0, -DRAPE_DIR, 0.0])
    ok = {"orient": {ph: (face, pdir)}, "w_rot": P(sim, "tent_shove_w")} if P(sim, "tent_shove_back") else {}
    pre = start - P(sim, "tent_shove_pre") * pdir
    late = bool(P(sim, "tent_shove_late"))
    sim.reach_over({ph: pre}, 1.0, waist=True, clear=P(sim, "tent_clear"), **({} if late else ok))
    if P(sim, "tent_shove_pre") or late:
        sim.reach({ph: pre}, 0.8, waist=True, **ok)      # turned (if late) where it came down, clear of the pillow
        sim.reach({ph: start}, 0.6, waist=True, **ok)
    if P(sim, "tent_shove_settle"):
        sim.reach({ph: start}, P(sim, "tent_shove_settle"), waist=True, **ok)
    R = sim.d.site_xmat[sim.ik.site[ph]].reshape(3, 3)
    sim.event("tent shove face", angle_deg=round(float(np.degrees(np.arccos(np.clip(R @ face @ pdir, -1, 1)))), 1),
              err_m=round(float(np.linalg.norm(sim.grasp_point(ph) - start)), 3))
    sim.event("tent shove", pillow=[round(float(v), 3) for v in sim.body_pos("pillow1")],
              hand=[round(float(v), 3) for v in sim.grasp_point(ph)], target=[round(float(v), 3) for v in start],
              gap_m=round(sim.hand_gap(ph, "pillow1"), 3))
    y, fed, covered = float(start[1]), 0.0, None
    for k in range(int(P(sim, "tent_pushes"))):
        Cm = sim.cloth_xyz(ON_CASE)[bags.opening(L.S.case_count)].mean(axis=0)
        p = sim.body_pos("pillow1")
        u = axis()
        sx = -P(sim, "tent_steer") * float(np.clip(p[0] - Cm[0], -0.05, 0.05))
        draw = 0.0 if covered is not None else P(sim, "tent_draw")
        mouth_at = mouth_at + np.array([0.0, DRAPE_DIR * draw, 0.0])
        y += -DRAPE_DIR * 0.10
        goal = np.array([p[0] - back * u[0] + sx + dxr[0], y, z])     # y as commanded: the hand lags 5 cm, re-reading it would lose that
        sim.reach({ph: goal, ch: mouth_at}, 0.8, waist=True, **ok)
        fed += 0.10
        C = sim.cloth_xyz(ON_CASE)
        sim.event("tent fed", fed_m=round(fed, 2), cover=round(float(cover(sim)), 3), inside=round(float(inside(sim)), 3),
                  pillow=[round(float(v), 3) for v in sim.body_pos("pillow1")],
                  mouth=[round(float(v), 3) for v in C[bags.opening(L.S.case_count)].mean(axis=0)],
                  case_hand=[round(float(v), 3) for v in sim.grasp_point(ch)],
                  pillow_hand=[round(float(v), 3) for v in sim.grasp_point(ph)], marks=_case_marks(sim),
                  gap_m=round(sim.hand_gap(ph, "pillow1"), 3))
        if P(sim, "tent_shove_deep"):
            if cover(sim) >= 0.85 and bare_end(sim) <= 0.04:
                break
            continue
        if P(sim, "tent_stop") and covered is None and cover(sim) >= P(sim, "tent_stop"):
            covered = k
        if covered is not None and k >= covered + 2:
            break
    sim.reach({ph: sim.grasp_point(ph) + np.array([0.0, 0.0, 0.14]), ch: mouth_at}, 0.6, waist=True)


def _stroke_on_tent(sim, result: dict, top_edge):
    """Start the flat case (start_mode "tent", the user's "fingers under the top layer" and "the other hand slides the
    pillow's end in"): the case hand takes the mouth's top layer (by contact, any edge point) and holds it up just
    above the pillow's top, a tent over the bottom layer; the pillow hand holds the pillow (honest hold) behind its
    middle, lifts it tent_lift off the bed and feeds it 10 cm toward and into the mouth, sets it down, lets go and takes
    a new hold, tent_pushes times; then the case hand lets go."""
    half = L.S.pillow_half
    pp = lambda: [round(float(v), 3) for v in sim.body_pos("pillow1")]

    def where():    # where the case lies: it slid off the mattress on some random scenes (batch 98)
        C = sim.cloth_xyz(ON_CASE)
        return {"mouth": [round(float(v), 3) for v in C[top_edge].mean(axis=0)],
                "lo": [round(float(v), 3) for v in C.min(axis=0)], "hi": [round(float(v), 3) for v in C.max(axis=0)]}
    sim.event("tent phase", phase="before crouch", pillow=pp(), case=where())
    if P(sim, "tent_stand_dy"):
        here = sim.r.base_pos(sim.d)[:2].copy()
        sim.posture(height=0.74, pitch=0.0, ramp=0.5)
        sim.step_to(here[0], here[1] + DRAPE_DIR * P(sim, "tent_stand_dy"), tol=0.03, timeout=8.0)
        sim.hold(0.5)
        sim.event("tent phase", phase="stood", base=[round(float(v), 3) for v in sim.r.base_pos(sim.d)[:2]])
    _crouch(sim)
    sim.event("tent phase", phase="crouched", pillow=pp(), case=where())
    ch, ph = ("left", "right") if DRAPE_DIR < 0 else ("right", "left")
    if P(sim, "tent_park"):
        g = sim.grasp_point(ph)
        sim.reach({ph: np.array([g[0], g[1], sim.body_pos("pillow1")[2] + half[2] + P(sim, "tent_park")])}, 0.8)
        sim.event("tent phase", phase="parked", pillow=pp(), hand=[round(float(v), 3) for v in sim.grasp_point(ph)])
    E = sim.cloth_xyz(ON_CASE)[top_edge]
    near = np.array([-P(sim, "tent_near"), 0.0, 0.0])
    n = _press_grab(sim, ch, top_edge, E.mean(axis=0) + near + np.array([0.0, 0.0, 0.01]), clear=P(sim, "tent_clear"))
    result.setdefault("pinched", []).append(n)
    sim.event("tent phase", phase="mouth pinched", pillow=pp(), points=int(n),
              free_hand=[round(float(v), 3) for v in sim.grasp_point(ph)])
    if not n:
        sim.event("tent", points=0, cover=round(float(cover(sim)), 3))
        _withdraw(sim)
        return
    g = sim.grasp_point(ch)
    pz = sim.body_pos("pillow1")[2] + half[2]
    mouth_at = np.array([g[0], g[1], pz + P(sim, "tent_mouth_h")])
    sim.reach({ch: mouth_at}, 0.6, waist=True)
    fed = 0.0
    covered = None      # the feed at which the pillow was covered (tent_stop)
    rnd = result.get("tent_rounds", 0)
    result["tent_rounds"] = rnd + 1
    later = bool(P(sim, "tent_first")) and rnd > 0
    draw0 = 0.0 if later else P(sim, "tent_draw")
    stop0 = 0.0 if later else P(sim, "tent_stop")
    if P(sim, "tent_shove"):
        _tent_shove(sim, ch, ph, mouth_at)
    for k in range(0 if P(sim, "tent_shove") else int(P(sim, "tent_pushes"))):
        p = sim.body_pos("pillow1")
        hold = p + near + np.array([0.0, DRAPE_DIR * P(sim, "tent_back"), half[2] + 0.01])
        keep = mouth_at          # the commanded point, not where the hand sagged to (re-reading it sank the mouth
        kp = {ch: keep}          # 5 cm a feed, below the pillow's top: batch 88) if P(sim, "tent_keep") else {}
        sim.reach_over({ph: hold + [0.0, 0.0, 0.01]}, 1.0, waist=True, clear=P(sim, "tent_clear"))
        sim.reach({ph: hold - [0.0, 0.0, 0.02], **kp}, 0.5, waist=True)
        sim.event("tent phase", phase="pillow hand down", pillow=pp(), hand=[round(float(v), 3) for v in sim.grasp_point(ph)],
                  target=[round(float(v), 3) for v in hold])
        if sim.hand_gap(ph, "pillow1") > P(sim, "pillow_contact"):
            sim.event("tent no pillow", gap_m=round(sim.hand_gap(ph, "pillow1"), 3))
            break
        if P(sim, "tent_flat"):
            sim.grip("pillow1", ph, at=sim.grasp_point(ph))
            _flat_hook(sim, ph)
        else:
            sim.grip("pillow1", ph)
        p_before = sim.body_pos("pillow1").copy()
        g = sim.grasp_point(ph)
        ko = bool(P(sim, "tent_ko"))
        sim.reach({ph: g + np.array([0.0, 0.0, P(sim, "tent_lift")]), **kp}, 0.5, waist=True, keep_orient=ko)
        g = sim.grasp_point(ph)
        # steer: toward where the mouth is now, not straight along the bed (it drifts toward the robot; every failing
        # run left the pillow up to 0.25 m beside it, every pass stayed within 0.04 at the first feed: batch 103)
        Cm = sim.cloth_xyz(ON_CASE)[bags.opening(L.S.case_count)].mean(axis=0)
        sx = -P(sim, "tent_steer") * float(np.clip(sim.body_pos("pillow1")[0] - Cm[0], -0.05, 0.05))
        # draw: a person's two hands mostly move together here, one rarely stays still (Vision Pro takes 2026-11-09, unlabelled)
        # center: on failing seeds the mouth slid 10-20 cm toward the robot while the pillow stayed (batch 134)
        draw = 0.0 if covered is not None else draw0
        mx = P(sim, "tent_center") * float(np.clip(sim.body_pos("pillow1")[0] - Cm[0], -0.03, 0.03))
        mouth_at = mouth_at + np.array([mx, DRAPE_DIR * draw, 0.0])
        kp = {ch: mouth_at}
        sim.reach({ph: g + np.array([sx, -DRAPE_DIR * 0.10, 0.0]), **kp}, 0.8, waist=True, keep_orient=ko)
        # the pillow, not the hand, has to go 10 cm: passes advanced it 9.3 cm on the second feed, failures 6.0 (batch 108)
        for t in range(int(P(sim, "tent_track"))):
            short = 0.10 - float(-DRAPE_DIR * (sim.body_pos("pillow1")[1] - p_before[1]))
            if short < 0.02:
                break
            g = sim.grasp_point(ph)
            sim.reach({ph: g + np.array([0.0, -DRAPE_DIR * min(short, 0.06), 0.0]), **kp}, 0.5, waist=True, keep_orient=ko)
        g = sim.grasp_point(ph)
        sim.reach({ph: g - np.array([0.0, 0.0, P(sim, "tent_lift")]), **kp}, 0.5, waist=True, keep_orient=ko)
        sim.grip("pillow1", ph, on=False)
        if getattr(sim, "_flat_sides", None) is not None:
            sim._flat_sides.discard(ph)
        sim.release(ph)
        sim.reach({ph: sim.grasp_point(ph) + np.array([0.0, 0.0, 0.06]), **kp}, 0.4, waist=True)
        fed += 0.10
        C = sim.cloth_xyz(ON_CASE)
        sim.event("tent fed", fed_m=round(fed, 2), cover=round(float(cover(sim)), 3), inside=round(float(inside(sim)), 3),
                  pillow=[round(float(v), 3) for v in sim.body_pos("pillow1")],
                  mouth=[round(float(v), 3) for v in C[bags.opening(L.S.case_count)].mean(axis=0)],
                  case_hand=[round(float(v), 3) for v in sim.grasp_point(ch)],
                  pillow_hand=[round(float(v), 3) for v in sim.grasp_point(ph)], marks=_case_marks(sim))
        if stop0 and covered is None and cover(sim) >= stop0:
            covered = k
        if covered is not None and k >= covered + 2:
            break
        adv = float(-DRAPE_DIR * (sim.body_pos("pillow1")[1] - p_before[1]))
        after, stall = int(P(sim, "tent_shove_after")), P(sim, "tent_shove_stall")
        if covered is None and (after and k + 1 >= after or stall and k >= 1 and adv < stall):
            sim.event("tent switch to push", feed=k + 1, advanced_m=round(adv, 3), cover=round(float(cover(sim)), 3))
            _tent_shove(sim, ch, ph, mouth_at)
            break
    g = sim.grasp_point(ch)
    sim.reach({ch: np.array([g[0], g[1], sim.body_pos("pillow1")[2] + half[2] + 0.02])}, 0.5, waist=True)
    sim.release(ch)
    sim.event("tent", points=int(n), cover=round(float(cover(sim)), 3), inside=round(float(inside(sim)), 3))
    _withdraw(sim)


def _stroke_on_finish(sim, result: dict, top_edge=None):
    """pillow_on, the last part (the user's video: once the end is in, the pillow is worked further in): the left
    hand holds the case's closed end still (the take-off's closed-end grip, by contact), the right holds the
    pillow's bare far end (honest hold) and pushes it finish_step deeper into the case; both let go; again. Drape
    alone zig-zagged at 60-75 %."""
    half = L.S.pillow_half
    _crouch(sim)
    C = sim.cloth_xyz(ON_CASE)
    if P(sim, "finish_hold") == "mouth" and top_edge is not None:
        # the opening's top layer, by now lying on the pillow within reach (the closed end beyond it was not:
        # 0 points, 2026-11-07); held still, the pushed pillow slides in under it
        idx = top_edge
    else:
        idx = bags.closed_end(L.S.case_count)
    pts = C[idx]
    take = pts.mean(axis=0) + np.array([0.0, 0.0, 0.01])
    take[2] = pts[:, 2].max() + 0.01
    n = _press_grab(sim, "left", idx, take)
    result.setdefault("finish_pinched", []).append(n)
    sim.event("finish grip", points=int(n))
    if not n:
        _withdraw(sim)
        return
    p = sim.body_pos("pillow1")
    if not _hold_pillow(sim, "right", p + np.array([0.0, P(sim, "finish_hold_dy"), half[2] + 0.01])):
        sim.release("left")
        _withdraw(sim)
        return
    sim.reach({"right": sim.grasp_point("right") + np.array([0.0, P(sim, "finish_step"), 0.0]),
               "left": sim.grasp_point("left")}, 0.8, waist=True)
    sim.grip("pillow1", "right", on=False)
    sim.release("left")
    sim.event("finished", inside=round(float(inside(sim)), 3))
    _withdraw(sim)


def _carry_pillow_to_case(sim, result: dict, E, edge):
    """After the take-off the pillow lies where the drags left it (0.5-0.7 m from the clean case's opening along the
    bed, measured); the arms barely move it along the bed (across the body), so the legs do: hold the pillow (honest,
    hand_gap), side-step at most 10 cm, let go, take a new hold, again (the user's rule), until its end is carry_gap
    from the opening; then square it to the bed's length with the same holds if it lies turned."""
    half = L.S.pillow_half
    for k in range(int(P(sim, "carry_steps"))):
        p = sim.body_pos("pillow1")
        end_y = p[1] - DRAPE_DIR * half[1]                  # the pillow's end toward the clean case
        want = float(E[:, 1].mean()) + DRAPE_DIR * P(sim, "carry_gap")
        dy = want - end_y
        if abs(dy) < 0.03:
            break
        step = float(np.clip(dy, -0.10, 0.10))
        _crouch(sim)
        # the hand on the pillow's side of the robot, on the pillow's long edge nearest the robot (the middle of the
        # pillow, with the hand chosen by the carry direction, failed the contact test every time: 2026-11-07)
        b = sim.r.base_pos(sim.d)[:2]
        hand = "left" if p[1] > b[1] else "right"
        hold = p + np.array([-(half[0] - 0.06), 0.0, half[2] + 0.01])
        if not _hold_pillow(sim, hand, hold):
            break
        here = sim.r.base_pos(sim.d)[:2].copy()
        sim.step_to(here[0], here[1] + step, tol=0.02, timeout=6.0, keep_waist=True)
        sim.hold(0.3)
        for s_ in ("left", "right"):
            if sim.tool_held.get(s_) == "pillow1":
                sim.grip("pillow1", s_, on=False)
        _withdraw(sim)
        q = sim.body_pos("pillow1")
        sim.event("carried", step_m=round(step, 3), pillow_moved_m=round(float(q[1] - p[1]), 3),
                  left_m=round(float(want - (q[1] - DRAPE_DIR * half[1])), 3))
    result["carried_to"] = [round(float(v), 3) for v in sim.body_pos("pillow1")[:2]]


def run_swap(opts: dict, summary) -> dict:
    """The whole job in one run: the take-off (lift: crouch_at, drag the pillow near, lift the dirty case by its
    closed end), then the robot steps to where the pillow's end meets the clean case's opening and drapes the clean
    case on (lift the mouth high, carry it over the pillow's end 10 cm, lower, let go, again)."""
    global ON_CASE, DRAPE_DIR
    DRAPE_DIR = -1
    sim = _scene(opts, apart=False, swap=True)
    if getattr(sim, "view", None):      # both cases in frame: the robot steps to the clean case for the put-on
        sgn = -1.0 if P(sim, "swap_side") == "foot" else 1.0
        sim.view = dict(sim.view, lookat=[sim.view["lookat"][0], sim.view["lookat"][1] + sgn * 0.35, sim.view["lookat"][2]],
                        distance=3.0)
    sim.tint("case1", DIRTY)
    sim.tint("case2", CLEAN)
    result = {"task": "pillow_swap", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    op = bags.opening(L.S.case_count)
    nx = L.S.case_count[0]
    try:
        sim.caption = "a pillow in a dirty pillowcase, a clean one beside it"
        sim.hold(1.5)
        ON_CASE = "case1"
        for s in range(int(P(sim, "strokes"))):
            if inside(sim) <= 0.08:
                break
            sim.caption = f"take the dirty case off ({inside(sim):.0%} still on)"
            _stroke_lift(sim, result)
        result["dirty_after"] = inside(sim, "case1")
        sim.event("dirty case off", inside=round(float(result["dirty_after"]), 3))
        ON_CASE = "case2"
        DRAPE_DIR = +1 if P(sim, "swap_side") == "foot" else -1
        # step to where the pillow's end meets the clean case's opening (the put-on stood there)
        edge = sim.layout.bed_center[0] - sim.layout.bed_size[0] / 2
        E = sim.cloth_xyz("case2")[op[:nx]]
        pe = sim.body_pos("pillow1")[1] - DRAPE_DIR * L.S.pillow_half[1]
        jy = 0.5 * (pe + float(E[:, 1].mean()))
        if P(sim, "swap_place"):
            mouth = E.mean(axis=0)
            gy = float(mouth[1] + DRAPE_DIR * (L.S.pillow_half[1] + GAP))
            gx = float(edge + (P(sim, "place_in_x") or P(sim, "in_x")))
            if P(sim, "swap_teleport"):     # TEST ONLY: is the rest of the swap sound if the pillow lands right? Never a pass
                pb = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
                ja = sim.m.jnt_qposadr[sim.m.body_jntadr[pb]]
                sim.d.qpos[ja:ja + 2] = [gx, gy]
                sim.d.qpos[ja + 3:ja + 7] = [1.0, 0.0, 0.0, 0.0]
                sim.d.qvel[sim.m.jnt_dofadr[sim.m.body_jntadr[pb]]:sim.m.jnt_dofadr[sim.m.body_jntadr[pb]] + 6] = 0.0
                mujoco.mj_forward(sim.m, sim.d)
                result["teleported"] = True
                sim.event("TELEPORTED (test only)", goal=[round(gx, 3), round(gy, 3)])
                sim.hold(1.0)
            else:
                _go_place(sim, result, edge, gx, gy)
            E = sim.cloth_xyz("case2")[op[:nx]]
            pe = sim.body_pos("pillow1")[1] - DRAPE_DIR * L.S.pillow_half[1]
            jy = 0.5 * (pe + float(E[:, 1].mean()))
        elif P(sim, "carry_pillow"):
            _carry_pillow_to_case(sim, result, E, edge)
            E = sim.cloth_xyz("case2")[op[:nx]]
            pe = sim.body_pos("pillow1")[1] - DRAPE_DIR * L.S.pillow_half[1]
            jy = 0.5 * (pe + float(E[:, 1].mean()))
        sim.posture(height=0.74, pitch=0.0, ramp=0.5)
        sim.step_to(edge - (P(sim, "crouch_at") or 0.38), jy - DRAPE_DIR * P(sim, "on_dy"), tol=0.04, timeout=12.0)
        sim.hold(0.5)
        sim.event("to the clean case", junction_y=round(jy, 3))
        for s in range(int(P(sim, "on_strokes"))):
            if cover(sim) >= 0.85 and (P(sim, "on_mode") != "liftdrop2" or bare_end(sim) <= 0.04):
                break
            sim.caption = f"put the clean case on ({cover(sim):.0%} covered)"
            if P(sim, "on_mode") == "stuff":
                _stroke_on_stuff(sim, result, op[:nx])
            elif P(sim, "on_mode") == "liftdrop2" and P(sim, "start_mode") == "tent" and P(sim, "tent_finish"):
                _stroke_on_tent(sim, result, op[:nx])
            elif P(sim, "on_mode") == "liftdrop2" and cover(sim) >= P(sim, "drape_until"):
                _stroke_on_liftdrop2(sim, result, op[:nx])
            elif P(sim, "on_mode") == "liftdrop2" and P(sim, "start_mode") == "tent":
                _stroke_on_tent(sim, result, op[:nx])
            elif P(sim, "on_mode") == "liftdrop2" and P(sim, "start_mode") == "corner":
                _stroke_on_corner_start(sim, result, op[:nx])
            elif P(sim, "on_mode") == "liftdrop2" and P(sim, "start_mode") == "lift":
                _stroke_on_start(sim, result, op[:nx])
            else:
                _stroke_on_drape(sim, result, op[:nx])
            result.setdefault("on_after_stroke", []).append(cover(sim))
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    result["dirty_inside"] = inside(sim, "case1")
    return _finish(sim, result, summary)


def run_on(opts: dict, summary) -> dict:
    # on_started: the case already started over the pillow (linen.prepare's "started" state: the user's videos do the
    # put-on in two phases, insert the end, then work it on; this tests the second alone)
    started = bool((opts.get("params") or {}).get("on_started", 0))
    sim = _scene(opts, apart=not started, prepared=started)
    sim.tint("case1", CLEAN)
    result = {"task": "pillow_on", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    op = bags.opening(L.S.case_count)
    nx = L.S.case_count[0]
    half = L.S.pillow_half
    try:
        sim.caption = "a bare pillow and a clean pillowcase"
        sim.hold(1.5)
        result["case_start"] = inside(sim)
        for s in range(int(P(sim, "strokes"))):
            # liftdrop2 goes on until the case reaches both ends too: a second lift-drop is the only move that ever
            # closed the bare end (fixed scene 0.11 -> 0.0); stopping at cover 0.85 left randomized runs 8-15 cm bare
            if cover(sim) >= 0.85 and (P(sim, "on_mode") != "liftdrop2" or bare_end(sim) <= 0.04):
                break
            sim.caption = f"open the case, push the pillow in ({inside(sim):.0%} in)"
            if P(sim, "on_mode") == "stuff":
                _stroke_on_stuff(sim, result, op[:nx])
                result.setdefault("case_after_stroke", []).append(cover(sim))
                continue
            if P(sim, "on_mode") == "liftdrop2" and (cover(sim) < P(sim, "drape_until") or
                                                       (P(sim, "start_mode") == "tent" and P(sim, "tent_finish"))):
                if P(sim, "start_mode") == "tent":
                    _stroke_on_tent(sim, result, op[:nx])
                elif P(sim, "start_mode") == "corner":
                    _stroke_on_corner_start(sim, result, op[:nx])
                elif P(sim, "start_mode") == "lift":            # start the case first
                    _stroke_on_start(sim, result, op[:nx])
                else:
                    _stroke_on_drape(sim, result, op[:nx])
                result.setdefault("case_after_stroke", []).append(cover(sim))
                continue
            if P(sim, "on_mode") == "liftdrop2":
                _stroke_on_liftdrop2(sim, result, op[:nx])
                result.setdefault("case_after_stroke", []).append(cover(sim))
                if cover(sim) >= 0.85 and P(sim, "ld_tuck") and bare_end(sim) > 0.03 and not result.get("tuck_bare"):
                    _tuck_mouth(sim, result, op[:nx])
                if cover(sim) >= 0.85 and P(sim, "ld_push") and bare_end(sim) > 0.03 and not result.get("push_bare"):
                    _push_home(sim, result)
                continue
            if P(sim, "on_mode") == "liftdrop":
                _stroke_on_liftdrop(sim, result, op[:nx])
                result.setdefault("case_after_stroke", []).append(cover(sim))
                continue
            if P(sim, "on_mode") == "drape":
                if P(sim, "finish_at") and inside(sim) >= P(sim, "finish_at"):
                    _stroke_on_finish(sim, result, op[:nx])
                else:
                    _stroke_on_drape(sim, result, op[:nx])
                result.setdefault("case_after_stroke", []).append(inside(sim))
                continue
            if P(sim, "on_mode") == "human":
                _stroke_on_human(sim, result, op[:nx])
                result.setdefault("case_after_stroke", []).append(inside(sim))
                continue
            if P(sim, "on_mode") == "honest_pull":
                _stroke_on_honest(sim, result, op[:nx])
                result.setdefault("case_after_stroke", []).append(inside(sim))
                continue
            if P(sim, "on_mode") == "lift_pull":
                _lift_pull(sim, result, op[:nx])
                result.setdefault("case_after_stroke", []).append(inside(sim))
                continue
            E = sim.cloth_xyz("case1")[op[:nx]]                    # the top layer of the opening
            g = E.mean(axis=0) + np.array([0, 0, P(sim, "above")])
            p = sim.body_pos("pillow1")
            push = p + np.array([0.0, P(sim, "hold_dy"), half[2] + 0.01])
            sim.reach_over({"right": g, "left": push}, 1.2, waist=True, clear=0.05)
            n = sim.grab("right", cloths=("case1",), verts={"case1": op[:nx]}, radius=P(sim, "grip_r"),
                         max_pts=int(P(sim, "max_pts")))
            result.setdefault("pinched", []).append(n)
            sim.reach({"right": sim.grasp_point("right") + np.array([0, 0, P(sim, "lift")]),
                       "left": sim.grasp_point("left")}, 0.6, waist=True)          # open it
            sim.grip("pillow1", "left")
            if P(sim, "on_mode") == "pull_over":     # the open mouth drawn over the held pillow's end
                sim.reach({"left": sim.grasp_point("left"),
                           "right": sim.grasp_point("right") + np.array([0.0, -P(sim, "pull"), 0.0])}, 1.2, waist=True)
            else:
                sim.reach({"left": sim.grasp_point("left") + np.array([0.0, P(sim, "pull"), 0.0]),
                           "right": sim.grasp_point("right")}, 1.2, waist=True)
            sim.grip("pillow1", "left", on=False)
            sim.release("right")
            _withdraw(sim)
            result.setdefault("case_after_stroke", []).append(inside(sim))
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    return _finish(sim, result, summary)
