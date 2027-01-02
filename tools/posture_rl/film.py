"""Film one case in our simulator.   .venv/bin/python film.py NET.onnx OUT.mp4|OUT.png [--arms]     png: four postures side by side"""
import sys
import numpy as np, judge as G, posture as P
from PIL import Image
f, out = sys.argv[1:3]; arms = "--arms" in sys.argv; net = P.net(f); show = [(0, 1, -1), (0, -1, -1), (1, 0, 1), (0, 1, .6)]; pics, film = [], []
for want in show:
    w = G.Walk(net); w.arms = G.Arms(5) if arms else None; w.r.frames = film; w.r.every = 2; k = np.zeros(3); ok = True
    for i in range(75 + 75 + 200 + 75 + 25):
        k = k + np.clip((np.array(want) if 75 <= i < 350 else 0) - k, -1 / 75, 1 / 75); ok = ok and w.step(k * P.FULL)
        if not ok: break
        if i == 330: pics.append(film[-1][:, 200:760])
    print(want, "up" if ok else "FELL", "feet above the floor, cm:", (100 * G.sole(w)[0]).round(1))
if out.endswith("png"): Image.fromarray(np.hstack(pics)).save(out)
else:
    from sim import video
    video(out, film, 25)
