# G1 Sim: the simulated G1 on the Vision Pro itself

An installed app with no Mac and no network at runtime, in a mixed immersive space: the person sees their real room, and a simulated Unitree G1 stands in it, copies their arms and walks with them.
You can also have it stay, tap the floor to send it somewhere, face you like a mirror, wave, and push it over with your hand. Simulation only: nothing here talks to a robot. Physics is MuJoCo's C engine, the balance is GR00T's policy, and the Mapper and IK are a port of `avp/mac/retarget.py` and `avp/mac/g1_live.py`.

    avp/native/build_mujoco.sh     # MuJoCo 3.17.0's engine and libccd for xros, xrsimulator and macOS, in ~/.cache/r1ai/avp_native
    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/native/tools/export_assets.py     # G1Assets/: gitignored, nothing from Unitree or NVIDIA goes in git
    avp/native/build.sh            # build, sign, install on the headset. Never launches it: that would take the immersive space from whoever wears it
    avp/native/build.sh report     # fetch bench.json, timing.jsonl and mujoco.log from the headset

Before anyone relies on the app's assets outside our own devices: the GR00T weights' Hugging Face repo states no licence. Menagerie's G1 and Unitree's Dex5 are BSD-3 (their notice is in `G1Assets/LICENSES-assets.txt`).

## Checking the port without a headset

`mac/build.sh` builds `g1sim-check` from the app's own Swift against the macOS engine. `tools/reference.py` runs the Python on a take and writes what it has to match:

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/native/tools/reference.py --tracks <tracks.avp> --name first
    g1sim-check policy G1Assets ~/.cache/r1ai/avp_native/parity/first              # each network against onnxruntime on recorded inputs
    g1sim-check replay G1Assets ~/.cache/r1ai/avp_native/parity/first <tracks.avp>  # the take through the whole stack, against Python's numbers
    g1sim-check loop G1Assets 10 [tracks.avp]                                      # the real-time thread, paced by the clock
    g1sim-check render G1Assets <dir> [tracks.avp seconds]                          # the app's RobotView by RealityKit's offscreen renderer: PNGs from the person's eye, the front and the side

    g1sim-check walk G1Assets        # a scripted person through every walking mode: how far ahead it stays, falls, whether the soles slide
    g1sim-check shove G1Assets       # how often it stays up
    g1sim-check stress G1Assets      # hands on its own body, squats, fast turns; g1sim-check fuzz G1Assets 300 1 [wild] [follow] for random ones, with a Reset and a moving head if wild
    g1sim-check fall G1Assets <file.avp> [follow]   # a fall from the headset's Documents/falls (build.sh report fetches them), second by second, with the contacts
    sim/household/.venv/bin/python avp/native/tools/synth_walk.py synth.avp     # then reference.py --tracks synth.avp --name w --walk and g1sim-check replay ... --walk: the walking law against walk.py

Judge replays on the metrics, not tick by tick. The stack is chaotic: a 1e-12 nudge to the base in Python moves the trajectory by millimetres and light finger joints by tenths of a radian, with the same wrist metrics.
The Mac says nothing about the headset's speed, or how RealityKit looks with a room's light on it.
