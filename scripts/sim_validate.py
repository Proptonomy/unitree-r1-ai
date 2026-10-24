#!/usr/bin/env python3
"""Do our vision paths see the simulator's frames the way they see the real robot's?

    uv run python scripts/sim_validate.py --out /tmp/simval                 # COCO person detector only (free, local)
    uv run python scripts/sim_validate.py --out /tmp/simval --jev --gemini  # + Jev and Gemini (~$0.03 in total)
    uv run python scripts/sim_validate.py --out /tmp/simval --real a.jpg:1.0 b.jpg:none ...

Sim cases are deterministic: one generated person straight ahead at 1, 2 and 4 m (two looks), nobody,
and two views of the full lobby. Real frames are labelled by hand (`path:distance_m`, or `none`).
For each frame it reports: COCO persons (MediaPipe EfficientDet-Lite2, score >= 0.5) and the tallest
person box as a fraction of the image height; Jev's answers to the pilot's own questions (`a person`
visible, person within 1.5 m, path clear); Gemini's auto analysis (people count, nearest person m).

Keys: Jev needs OPENROUTER_API_KEY (else the Keychain item `openrouter-api-key`, else the Proptonomy
appsettings, like scripts/robot.sh); read into this process only. Gemini uses Vertex ADC.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from r1ai.backends.sim_r1air import R1AirSim  # noqa: E402
from r1ai.camera import Camera  # noqa: E402
from r1ai.simworld import scene as sc  # noqa: E402

DETECTOR = Path.home() / ".cache" / "r1ai" / "efficientdet_lite2.tflite"
DETECTOR_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/latest/efficientdet_lite2.tflite"


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class FrameCam(Camera):
    def __init__(self, rgb: np.ndarray) -> None:
        self.rgb = rgb

    def frame(self) -> Optional[np.ndarray]:
        return self.rgb


def sim_frame(scene: sc.Scene, start: Tuple[float, float, float], seed: int = 0) -> np.ndarray:
    c = Clock()
    s = R1AirSim(scene=scene, seed=seed, clock=c, sleep=c.sleep, start_thread=False, start=start)
    f = None
    for _ in range(12):  # let auto exposure settle, as the stream would
        for _ in range(4):
            c.t += 0.02
            s.advance(0.02, c.t)
        f = s.video_frame()
    return f  # type: ignore[return-value]


def sim_cases() -> List[Tuple[str, np.ndarray, Optional[float]]]:
    base = sc.load()
    empty = sc.load()
    empty.people = []
    out = []
    start = (-7.0, 1.0, 0.0)  # open floor, looking east down the lobby
    for look, dists in (("p01", (0.7, 1.0, 1.5, 2.0, 4.0)), ("p12", (1.0, 2.0, 4.0))):
        for d in dists:
            s = sc.load()
            s.people = [sc.Person("t", look, (start[0] + d + 0.0, start[1]), math.pi, sc.look_height(look))]
            out.append(("sim %s at %.1f m" % (look, d), sim_frame(s, start), d))
    out.append(("sim nobody", sim_frame(empty, start), None))
    out.append(("sim lobby view A", sim_frame(base, (-4.8, -0.3, math.radians(10))), -1.0))
    out.append(("sim lobby view B", sim_frame(base, (-8.0, 0.0, 0.0)), -1.0))
    return out


def coco(rgb: np.ndarray) -> Tuple[int, float]:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if not DETECTOR.exists():
        import urllib.request

        DETECTOR.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DETECTOR_URL, DETECTOR)
    global _det
    if "_det" not in globals():
        _det = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(DETECTOR)), score_threshold=0.5, category_allowlist=["person"], max_results=20))
    res = _det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    tallest = max((d.bounding_box.height / rgb.shape[0] for d in res.detections), default=0.0)
    return len(res.detections), tallest


def openrouter_key() -> Optional[str]:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    try:
        k = subprocess.run(["security", "find-generic-password", "-s", "openrouter-api-key", "-w"], capture_output=True, text=True).stdout.strip()
        if k:
            return k
    except OSError:
        pass
    p = Path.home() / "Documents/GitHub/Proptonomy/Proptonomy.Backend/src/appsettings.Development.json"
    if p.exists():
        m = re.search(r'"OpenRouter"\s*:\s*\{[^}]*?"ApiKey"\s*:\s*"([^"]+)', p.read_text(), re.S)
        if m:
            return m.group(1)
    return None


def jev(rgb: np.ndarray, key: str) -> Dict[str, Any]:
    from r1ai.jev import JevLooker, questions

    res = JevLooker(FrameCam(rgb), api_key=key).ask(questions("a person"))
    a = res["answers"]
    p = lambda k: float((a.get(k) or {}).get("noul", float("nan")))
    return {"visible": p("goal_visible"), "close": p("person_close"), "clear": p("path_clear"), "cost": res.get("cost") or 0.0}


def gemini(rgb: np.ndarray) -> Dict[str, Any]:
    from r1ai.vision import MODELS, SceneAnalyzer

    out = SceneAnalyzer(FrameCam(rgb))._run(MODELS["auto"], "auto")
    a = out["analysis"]
    return {"count": a["people_count"], "nearest": a["nearest_person_m"], "clear_m": a["path_ahead_clear_m"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jev", action="store_true")
    ap.add_argument("--gemini", action="store_true")
    ap.add_argument("--real", nargs="*", default=[], help="real frames as path:distance_m (or path:none, path:crowd)")
    ap.add_argument("--no-sim", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases: List[Tuple[str, np.ndarray, Optional[float]]] = [] if args.no_sim else sim_cases()
    for spec in args.real:
        path, _, label = spec.rpartition(":")
        rgb = np.asarray(Image.open(path).convert("RGB").resize((1280, 720)))
        dist = None if label == "none" else (-1.0 if label == "crowd" else float(label))
        cases.append(("real %s" % Path(path).stem, rgb, dist))
    key = openrouter_key() if args.jev else None
    if args.jev and not key:
        sys.exit("no OpenRouter key for Jev")
    rows = []
    spent = 0.0
    for name, rgb, dist in cases:
        Image.fromarray(rgb).save(out / (re.sub(r"[^a-z0-9]+", "_", name.lower()) + ".jpg"), quality=88)
        n, tall = coco(rgb)
        row = {"case": name, "truth": "none" if dist is None else ("crowd" if dist < 0 else "%.1f m" % dist), "coco": n, "tallest": tall}
        if key:
            j = jev(rgb, key)
            spent += j["cost"] or 0.0
            row.update(jev_visible=j["visible"], jev_close=j["close"], jev_clear=j["clear"])
        if args.gemini:
            g = gemini(rgb)
            spent += 0.0013
            row.update(gem_count=g["count"], gem_nearest=g["nearest"])
        rows.append(row)
        print(row, flush=True)
    cols = ["case", "truth", "coco", "tallest"] + (["jev_visible", "jev_close", "jev_clear"] if key else []) + (["gem_count", "gem_nearest"] if args.gemini else [])
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(("%.2f" % r[c]) if isinstance(r.get(c), float) else str(r.get(c)) for c in cols) + " |")
    print("\nAPI spend about $%.4f" % spent)


if __name__ == "__main__":
    main()
