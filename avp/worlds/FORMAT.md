# World package, version 1

The contract between the parts of Robot World: world generators (`avp/worlds/`, `avp/splats/`), the task and training tools (`avp/training/`) and the
visionOS app (`avp/native/`, `avp/house_app/`). Change it only by editing this file and telling the others.

**Generated worlds never go in git, a Drive, a public page or the GPU PC:** they come from company floor plans whose access is limited to Heimfond's
members. They live in `~/.cache/r1ai/avp_worlds/<world_id>/`. Code in this repo must not contain street addresses, owners' names or plan
contents: names and source paths come from `~/.cache/r1ai/avp_worlds/sources.json`, on this machine only.

    <world_id>/
      world.json          this file's schema
      visual.g1h          what's drawn: avp/house_app/export_house.py's format (world only, no robot)
      splat.spz           optional: a Gaussian splat in world coordinates, drawn instead of or over the visual
      scene.xml           MJCF fragment: colliders and free bodies, no robot
      physics/<robot>.mjb scene.xml with that robot, compiled on the Mac by MuJoCo 3.17.0: the app has no compiler
      physics/<robot>.json  its numbers: robot, hash, mb, nq, nv, nbody, ngeom, nflex, neq, timestep
      physics/clearance.bin how far each spot on the floor is from anything: export_house.py's form, for the walking law
      previews/*.png      renders, for people

Units are metres. Coordinates are MuJoCo's: z up, floor of the entry level at z = 0.

## world.json

    {"format": 1, "id": "b11_301", "name": "...", "kind": "floorplan | scan | splat | synthetic",
     "scale_check": {"rooms": [{"name": "Kitchen", "plan_m2": 11.0, "built_m2": 10.9}], "worst_pct": 3.1},
     "floors": [{"z": 0.0, "height": 2.4}],
     "rooms": [{"id": "kitchen", "label": "Kitchen", "kind": "kitchen | bedroom | bathroom | living | hall | laundry | dining | stairs | other",
                "polygon": [[x, y], ...], "floor": 0}],
     "spawns": [{"id": "kitchen", "label": "Kitchen", "x": 0.0, "y": 0.0, "yaw": 0.0}],     # optional per spawn: "chore": true (a task's start), "arms_down": true (start the robot with its arms at its sides, or it knocks the task's things over)     # optional per spawn: "chore": true (a task's start), "arms_down": true (start the robot with its arms at its sides, or it knocks the task's things over)
     "movables": ["pillow", "sponge"],     # what a hand can grip: each has grip constraints in the model
     "loose": ["crumb0", "dirt3"],         # optional: other free bodies, for chores to clear
     "tasks": [Task],
     "notes": ["..."],       # optional: what's assumed or invented, in words. A reader's first stop: a door swing, a guessed fridge, a sun put where it looks good
     "checks": {...},        # optional: what the build measured (walls closed, who stands where, tick time, which doors the robot fits through)
     "source": {"licence", "holder", "commercial": bool, "use", "attribution", "url", "scene", "mj_from_source"},     # optional: a world from public data (avp/splats/public_world.py). "commercial": false means "use": "internal research only"
     "splat": {"file": "splat.spz", "bytes", "trained"},     # optional: says splat.spz is there and how it was made
     "anchors": {room_id: {"kind", "stand", "facing_yaw", "surface", "bed", "side", "shelf", "basket", "bin", "sink_xy", "sink_basin", "walk_to"}}}     # optional: for_room's vocabulary (avp/training/tasks.py)

## visual.g1h

What's drawn. Parsed by `avp/house_app/G1House/Logic/HouseAsset.swift`, drawn by `Scene/HouseBuilder.swift`; both apps compile those. Coordinates here are RealityKit's: metres, x east, y up, z = -north (MuJoCo x, y, z -> x, z, -y). Plans in the header stay in MuJoCo's x, y.

    "G1HS" | u32 version | u32 header bytes | JSON header, space padded to 4 bytes | groups | textures (version 2)
    a group: f32 xyz positions | f32 xyz normals | f32 uv if it has "uv": true | u32 triangles      a texture: its PNG

**Header:** `version`, `groups`, `triangles`, `robotTriangles`, `wallHeight`, `rooms` [{name, x0, x1, y0, y1}], `places` [{id, title, x, y, yaw}], `lamps` [{room, x, y}], `walls`, `blockers` [[x0, x1, y0, y1]], `raised` [[x0, x1, y0, y1, height]], `footprint` [x0, x1, y0, y1], `start`. Optional: `sun` {azimuth_deg from +x towards north, elevation_deg}.
Version 2 adds `baked`, `textures` [{name, width, height, mips, bytes}], `probe` (a texture: the room for reflections), `probeExponent`.

**A group** is one draw call: `name`, `kind`, `rgba`, `roughness`, `metallic`, `vertices`, `triangles`, `lo`, `hi`, optional `material`, optional `body` (a physics body, for what moves). Version 2: `uv`, `texture`, `unlit`, `specular`, `culling`.

**Kinds:**

| kind | what | drawn |
|---|---|---|
| `floor`, `tile` | planks, tiles | PBR and a generated pattern in `rgba`'s colour |
| `wall`, `ceiling` | | PBR, back faces culled |
| `static` | everything else that stays | PBR, both sides |
| `glass` | panes | PBR with alpha from `rgba`, both sides. Light passes through it in the bake |
| `sky` | what's outside: bands of sky, `ground`, `hills_*` | unlit, both sides. A bake replaces groups named `sky*` with its own dome, and paints `ground` and `hills_*` |
| `robot`, `prop` | a statue, things that move when simulated | as `static`. An app with a simulation leaves them out. They don't block light in a bake |

**`material`,** optional, helps a bake: `wood-floor`, `tile`, `paint`, `wood`, `fabric`, `rug`, `art`, `plastic`, `ceramic`, `metal`. Without it, it's guessed from kind, name and colour.

**Baking,** after generating a world (Mac only, takes under a minute):

    avp/house_app/bake/bake_worlds.sh [world ...]

moves a version 1 `visual.g1h` to `visual_raw.g1h` and writes the baked version 2 as `visual.g1h`: daylight and bounce, lightmaps on flat surfaces, per vertex elsewhere, and no live lights at runtime. What helps: real holes in walls for windows with `glass` in them, whole flat quads rather than many small triangles, consistent winding.

## Task

Defined from physics state only, so the same check runs in Python and in Swift.

    {"id": "wipe_counter", "title": "Wipe the kitchen counter", "room": "kitchen", "spawn": "kitchen",
     "needs": ["sponge"], "seconds": 120,
     "success": {"type": "cleared | placed_in | moved_to | covered | all",
                 "bodies": ["crumb0"], "region": {"center": [x, y, z], "half": [hx, hy, hz]}, "fraction": 0.8}}

- `cleared`: at least `fraction` of `bodies` have left `region`.
- `placed_in`: at least `fraction` of `bodies` are inside `region` and at rest.
- `moved_to`: as `placed_in`, for one body.
- `covered`: at least `fraction` of cloth `bodies` lie inside `region`.

## Play recordings, the training data

One folder per attempt: `<recordings>/<world_id>/<task_id>/<utc>/`

    meta.json     world, task, robot, model hash, person or "scripted", success, seconds, app version
    frames.bin    little-endian float32, one row per 50 Hz tick: see `columns` in meta.json
                  t, qpos, qvel, arm joint targets, hand targets, base velocity command, wrist targets, tracked flags
    input.avp     the person's head and hands, as avp/mac/wire.py reads them
