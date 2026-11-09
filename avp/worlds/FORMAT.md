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
      previews/*.png      renders, for people

Units are metres. Coordinates are MuJoCo's: z up, floor of the entry level at z = 0.

## world.json

    {"format": 1, "id": "b11_301", "name": "...", "kind": "floorplan | scan | splat | synthetic",
     "scale_check": {"rooms": [{"name": "Kitchen", "plan_m2": 11.0, "built_m2": 10.9}], "worst_pct": 3.1},
     "floors": [{"z": 0.0, "height": 2.4}],
     "rooms": [{"id": "kitchen", "label": "Kitchen", "kind": "kitchen | bedroom | bathroom | living | hall | laundry | dining | stairs | other",
                "polygon": [[x, y], ...], "floor": 0}],
     "spawns": [{"id": "kitchen", "label": "Kitchen", "x": 0.0, "y": 0.0, "yaw": 0.0}],
     "movables": ["pillow", "sponge"],
     "tasks": [Task]}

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
