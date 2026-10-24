"""The realistic simulator world: a data-driven venue scene, a fisheye camera renderer and people.

Used by the `r1air` simulator profile (backends/sim_r1air.py). Everything is numpy + Pillow so it runs
without a GPU or OpenCV. Textures and fallback people are generated procedurally (no photos).
"""
