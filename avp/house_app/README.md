# G1 House

A native visionOS app: walk, at full size, through the simulator's apartment (`sim/household/apartment.py`, `avp/mac/house.py`) with a G1 standing still beside the bed. No Mac, network, physics or robot at runtime.

    avp/house_app/build.sh test                       # the logic, and the parser on the real asset, on this Mac
    avp/house_app/build.sh preview /tmp/house hall    # pictures through the app's own RealityKit code, offscreen
    TEAM=T47M9TK97G avp/house_app/build.sh            # sign and install; it never launches: open it from the home view
    EXPORT=1 ... build.sh                             # rebuild the asset from the simulator

The asset (`G1House/Generated/house.g1h`, gitignored) holds Unitree's and SimReady's geometry: `export_house.py` makes it, and it never goes in git.

## Be the robot

**Be the robot** in the window: the G1 in the apartment, simulated on the headset by G1 Sim's stack (MuJoCo, GR00T's balance and walk policies, the same Mapper and IK), with `avp/mac`'s house on top: `walk.py`'s clearance and `house.py`'s grips. `G1House/SimCore` is `avp/native/G1Sim/Core` pinned at c324323, because that is being reworked into Robot World; this app should move onto it when it settles.

- **Your hands are its hands.** Its grip goes where your pinch is in the house, not where its body says. Pinch near something and it's held; open your fingers and it drops.
- **It walks where you walk.** GR00T's Walk policy through its velocity command, never a teleport, stopping at what it can't go through (`walk.py`'s clearance grid). Your eyes are at its head: your shoulders on its shoulders, which sets the house's floor above your real one by what you're taller than it.
- **Further than your room:** Rooms jumps it and you, with a fade. Walk there, then a pinch on the floor, sends it through the doors by itself (A* on the same grid) and brings you to it. Walk off through a wall it can't pass, and you're brought back to it after a second.
- **Chores,** checked from where things really are: the sheet off the bed, the pillow in the basket, the crumbs off the counter, the laundry on the stairs.

    avp/house_app/robot_check/build.sh                # a scripted person doing all of it on the Mac, in the real model
    ~/.cache/g1house-swiftpm/house-robot-check avp/house_app/G1House/Generated/Robot [take.tracks.avp]
    ~/.cache/g1house-swiftpm/house-robot-check avp/house_app/G1House/Generated/Robot render <dir>      # what you see, offscreen

`Documents/g1house.log` on the headset has every step, and the simulation's numbers each 5 s:

    xcrun devicectl device copy from --device <udid> --domain-type appDataContainer --domain-identifier ai.proptonomy.g1house --source Documents/g1house.log --destination g1house.log

## Why a `.mixed` space, and what that costs

The system's protection, which fades content about 1.5 m from where you started, applies to full and progressive immersion. An Apple forum reply says a `.mixed` space with occluding content doesn't get it. We still use `.mixed`:

- **Only there can the app give way to the room itself.** Lower the house's opacity and the room is what's left. A progressive or full space has no such way to show passthrough on demand.
- **The system's boundary isn't what's needed anyway.** It stops a walk about 1.5 m from the start and knows nothing about the chair inside that circle. It would make a 1:1 walk through a 9.6 m flat a matter of a step or two, and still not see the chair.

So all of the protection is ours, in `Logic/Safety.swift` and `Logic/ObstacleMap.swift`, tested only off the headset so far (`Tests/`).

## What the safety does

**Off by default since 2026-11-09, at the owner's request:** "Fade near real objects" (a switch on the panel and in the window) controls the first, fourth and fifth rows below. On the first real run it read 0.12-0.25 m to the nearest surface wherever the person stood, and the house never appeared; why is still open: a real object beside them, or the mesh catching their own body. With it off, nothing warns of real objects.

Fail open: nothing is drawn unless every input is good.

| Condition | What happens |
|---|---|
| Real surface within 0.7 m, level from the head's column, from 12 cm above the floor to 20 cm over the head | Fades; gone at 0.4 m. Also taken 0.25 s ahead along your motion |
| Faster than 1.3 m/s | Fades; gone at 2.0 m/s |
| Backing up faster than 0.35 m/s | Fades; gone at 0.85 m/s |
| Ground around you the headset hasn't seen | Fades |
| Room not looked round yet (6 of 8 directions, 3 m² seen) | No house |
| Tracking lost or limited, no pose, or a NaN | Gone in one frame, stays away 1.5 s after it's back |
| A frame loop gap over 0.5 s | Same |
| Surroundings permission denied, a provider stopped, ARKit failed | No house |
| "Show my room" (panel and window), or a pinch held 1 s on anything | Gone in a fifth of a second, until you ask for the house back |

Out at about 0.17 s for the whole range, back in over 1.25 s. Hands are always visible (`upperLimbVisibility`). Back through any fade, the house is in the same place.

**What it can't do:** see things under 12 cm above the floor (cables, thresholds); see things that move before ARKit's mesh catches up (people, pets); see a drop it hasn't been shown, though ground it hasn't seen does fade the house. Nothing protects you if the app's main thread hangs: the frame gap check runs on that thread. A person in a narrow room will often have the house faded, because everything within 0.7 m counts, the bed included.

## Getting around

Walk, 1:1. Pinch the floor to jump there, with a short fade through your real room; a jump through a wall is refused. Rooms are on the panel and in the window. The jump moves the house, never you, so your real position stays where it is and speed checks aren't fooled. There's no upper floor: the stairs and the landing are real in the model and go nowhere, and the app says so when you stand there.
