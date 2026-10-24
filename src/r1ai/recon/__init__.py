"""3D from the robot's keyframes.

- geometry: the head camera model (fisheye on the R1 AIR, a shifted pinhole in the simulator), rectification
  to a pinhole view, camera poses in the map frame, back-projection, voxel downsampling, PLY files.
- align: a similarity transform (Umeyama) that puts a reconstruction into the map frame.
- session: reading a recorded session folder (~/.r1ai/sessions/<name>/).
- live: rough per-keyframe depth on the laptop (Depth Anything V2 Small), as a separate low-priority process.
- routes: the bridge endpoints and the /map3d page.

Everything except `live` is numpy-only, so the bridge and the tests don't need torch.
"""
