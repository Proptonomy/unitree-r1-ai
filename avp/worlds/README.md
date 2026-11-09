# Robot World's worlds

Real buildings as worlds for the simulated G1: real walls and openings, furniture where the plan has it, colliders, chores, baked daylight. Simulation only.
The package they make, and what goes in it, is [FORMAT.md](FORMAT.md).

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/worlds/build_world.py <id> [<id> ...]
    ... --all             everything in sources.json
    ... --no-physics      skip the robot model and the stand test: for looking at it
    BAKE_SPP=256 ...      a quicker, noisier light bake (default 4096)
    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/worlds/check_chores.py [<id> ...]     # after a build: the scripted player on every chore; a build clears its results

First time: the two extra packages in `deps.py`, `avp/house_app/bake/build.sh` (the bake runs on the Mac's GPU), and for pictures `swift build --scratch-path ~/.cache/avpworlds-swiftpm -c debug` in `preview/`.

**Nothing from a real building goes in git, a Drive, a public page or the GPU PC:** plans and worlds live in `~/.cache/r1ai/avp_worlds/`, and `sources.json` there is the only place a name or a path is written down. A clone of this repo builds nothing until that file and `_src/` exist.

## From a plan to a world

| Step | File | What it does |
|---|---|---|
| Plan | `plan_dxf.py` | A Polycam DXF: walls and openings as drawn, rooms and their CSV areas and heights, and objects recovered from loose lines by file runs, space and template line counts |
| | `plan_raster.py` | No DXF, only a plan's picture: walls by colour, the rest hand-traced in a small private file |
| | `office.py` | A scan already reduced to a simulator scene (`src/r1ai/simworld/scenes/`) |
| Building | `shell.py` | Walls extruded with real openings, lintels, sills, frames, glass, floors, ceilings, skirting, door leaves. Closes outlines the scan left open, and says so |
| Furniture | `furnish.py`, `pieces.py`, `simlib.py` | Every piece at its footprint. SimReady's sofa, which holds up; everything else generated, because their decimated chairs, toilets, wash-stands and appliances came out torn |
| Chores | `chores.py`, `check_chores.py` | `avp/training/tasks.py`'s chores with their props built into the world, wherever they fit within a standing robot's reach; a chore that fits nowhere isn't there and `notes` says why. `check_chores.py` runs the scripted player on each and records the result in `checks.chores` |
| Physics | `physics.py` | Box colliders, `scene.xml`, `physics/g1.mjb` through `avp/training/scene.py`'s robot and grips, and the stand test |
| Light | `avp/house_app/bake` | Path-traced daylight and bounce into the textures. Sun direction is chosen, not measured |
| Checks | `build_world.py` | Scale against the plan, built walls against the plan's own picture (`plan_match`, IoU), outline closed, who fits through which door, what cuts a room off, that free bodies stay put when left alone, stand test and tick time |

`preview/` renders a package through the app's own `HouseBuilder` and RealityKit, offscreen; its `Logic` and `Scene` are symlinks to the app's folders.

## How far to trust a world

Every world's `notes` say what's assumed. Across them all:

- **From the source:** wall footprints, opening positions and widths, room polygons and areas, room heights (CSV volume over area), furniture footprints and positions.
- **Assumed:** door and window heights unless a size note gives them, wall thickness (Polycam draws 0.1 m), furniture heights, which way a door swings, a stair's direction.
- **Sloping ceilings are fitted, not scanned:** the CSV's volumes over areas give each room's mean height, and a gable that explains them to 2 cm is drawn; a looser fit only where `sources.json` says so, because photos show slopes. Where nothing fits, a room's ceiling is flat at its mean height.
- **Invented:** wall cabinets, rugs, curtains, pictures, plants, panel heaters, kettles, wet-room panels, a sink where a kitchen run shows none, the side tables, baskets and bins chores need, the view out of the window, the sun's direction.
- **Moved:** chairs pushed in up to 0.22 m when they alone cut a room off; a piece named in `sources.json`'s `nudges`. Both noted.
- Polycam's room names stay as labels, however odd. `kind` comes from what's in the room.

`previews/_reach.png` shows where the robot can walk: a colour per connected floor, doors green if it fits and red if not, orange an exterior door that stays shut. Tick times in `checks` are from whatever else the machine was doing at build time: time one alone to quote it.

Object types come from Polycam's template line counts, measured over the plans we have rather than from any spec of theirs: a new plan's `unknown` objects are dropped, so look at `previews/` and `_reach.png`.
