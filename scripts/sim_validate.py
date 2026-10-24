#!/usr/bin/env python3
"""Do our vision paths see the simulator's frames the way they see the real robot's?

    uv run python scripts/sim_validate.py --out /tmp/simval                 # COCO person detector only (free, local)
    uv run python scripts/sim_validate.py --out /tmp/simval --jev --gemini  # + Jev and Gemini (~$0.03 in total)
    uv run python scripts/sim_validate.py --out /tmp/simval --real a.jpg:1.0 b.jpg:none ...
    uv run python scripts/sim_validate.py --out /tmp/simval --outdoor --jev --gemini   # the plaza: people and a dog
    uv run python scripts/sim_validate.py --out /tmp/simval --waves    # MediaPipe pose on the waving people (free)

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
from r1ai.simworld import render as rd  # noqa: E402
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


def render_frame(scene: sc.Scene, start: Tuple[float, float, float], persons=(), animals=()) -> np.ndarray:
    """One camera frame with people and animals exactly where given (no simulation), exposure settled."""
    r = rd.Renderer(scene)
    sensor = rd.Sensor(r, np.random.default_rng(0))
    img = r.to_fisheye(r.panorama(*start, persons, animals)[0])
    f = None
    for _ in range(14):
        f = sensor.develop(img)
    return f  # type: ignore[return-value]


def outdoor_cases() -> List[Tuple[str, np.ndarray, Optional[float], Optional[float]]]:
    """(name, frame, person distance, dog distance) on the empty plaza, looking east along it."""
    v = sc.load()
    v.people, v.animals = [], []
    start = (2.0, 15.0, 0.0)
    out = []
    for d in (1.0, 2.0, 4.0):
        p = rd.PersonView("o01", start[0] + d, start[1], math.pi, sc.look_height("o01"))
        out.append(("plaza: person at %.0f m" % d, render_frame(v, start, [p]), d, None))
    out.append(("plaza: nobody", render_frame(v, start), None, None))
    # a dog on a leash ahead of the robot; its holder further back and to the side
    for dd, hold in ((0.7, (2.4, 0.9)), (2.0, (3.6, 0.9))):
        holder = rd.PersonView("o06", start[0] + hold[0], start[1] + hold[1], math.pi, sc.look_height("o06"))
        dog = rd.AnimalView("dog1", start[0] + dd, start[1], math.pi + 0.4, 0.42, (holder.x - 0.3, holder.y - 0.1))
        out.append(("plaza: dog at %.1f m, holder at %.1f m" % (dd, math.hypot(*hold)), render_frame(v, start, [holder], [dog]), math.hypot(*hold), dd))
    dog = rd.AnimalView("dog1", start[0] + 0.7, start[1], math.pi + 0.4, 0.42, None)
    out.append(("plaza: dog alone at 0.7 m", render_frame(v, start, [], [dog]), None, 0.7))
    return out


DOG_QUESTIONS = {
    "dog_visible": {"type": "noul", "instructions": "Is a dog visible in the robot's camera image?",
                    "criteria": {"true": "a dog is visible", "false": "no dog is visible"}},
    "dog_close": {"type": "noul", "instructions": "Is a dog within about 1 metre of the robot? The camera is a wide fisheye about 1 m above the floor.",
                  "criteria": {"true": "a dog is within about 1 m", "false": "no dog that close"}},
}


def exposure_trace(out: Path) -> List[Tuple[float, float, float]]:
    """Walk out through the open door in the empty venue; (time s, y m, camera gain) per frame."""
    v = sc.load()
    v.people, v.animals = [], []
    c = Clock()
    s = R1AirSim(scene=v, seed=0, clock=c, sleep=c.sleep, start_thread=False, start=(2.7, 3.5, math.pi / 2))
    rows = []
    for k in range(int(9.0 / 0.07)):
        if k % 15 == 0 and s.y < 9.0:
            s.walk(0.3, 0.0, 0.0, 1.0)
        for _ in range(7):
            c.t += 0.01
            s.advance(0.01, c.t)
        f = s.video_frame()
        rows.append((round(c.t, 2), round(s.y, 2), round(s._sensor.gain, 3)))  # type: ignore[union-attr]
        if k in (20, 45, 60, 90):
            Image.fromarray(f).save(out / ("door_t%.1f.jpg" % c.t), quality=88)
    return rows


def wave_check(out: Path) -> List[Dict[str, Any]]:
    """MediaPipe Pose (full model, as `r1ai poses` uses) on sim frames of the waving lobby person, arm down and
    in both wave frames, at several distances: is the right wrist above the right shoulder (and the nose)?"""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    from r1ai.mimic.run import model_path

    lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path("full"))), running_mode=vision.RunningMode.IMAGE, num_poses=2))
    rows = []
    for look, scene_name, start in (("p07", "lobby", (-7.0, 1.0, 0.0)), ("o05", "venue", (2.0, 15.0, 0.0))):
        v = sc.load(scene_name)
        v.people, v.animals = [], []
        for d in (1.5, 2.0, 3.0, 4.0):
            for frame in (None, "wave1", "wave2"):
                p = rd.PersonView(look, start[0] + d, start[1], math.pi, sc.look_height(look), frame)
                rgb = render_frame(v, start, [p])
                if frame and d == 3.0:
                    Image.fromarray(rgb).save(out / ("wave_%s_%s_%.0fm.jpg" % (look, frame, d)), quality=88)
                res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
                row = {"look": look, "dist_m": d, "frame": frame or "arm down", "pose": bool(res.pose_landmarks)}
                if res.pose_landmarks:
                    k = res.pose_landmarks[0]
                    row.update(wrist_above_shoulder=k[16].y < k[12].y, wrist_above_nose=k[16].y < k[0].y,
                               wrist_vis=round(k[16].visibility, 2), dy_shoulder=round(k[12].y - k[16].y, 3))
                rows.append(row)
                print(row, flush=True)
    return rows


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


def jev(rgb: np.ndarray, key: str, dog: bool = False) -> Dict[str, Any]:
    from r1ai.jev import JevLooker, questions

    qs = dict(questions("a person"), **(DOG_QUESTIONS if dog else {}))
    res = JevLooker(FrameCam(rgb), api_key=key).ask(qs)
    a = res["answers"]
    p = lambda k: float((a.get(k) or {}).get("noul", float("nan")))
    out = {"visible": p("goal_visible"), "close": p("person_close"), "clear": p("path_clear"), "cost": res.get("cost") or 0.0}
    if dog:
        out.update(dog_visible=p("dog_visible"), dog_close=p("dog_close"))
    return out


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
    ap.add_argument("--outdoor", action="store_true", help="the plaza cases (people, a dog) and the exposure trace through the door")
    ap.add_argument("--waves", action="store_true", help="only: MediaPipe pose on the waving people")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.waves:
        rows = wave_check(out)
        print("\n| look | distance | frame | pose found | right wrist above shoulder | above nose |\n|---|---|---|---|---|---|")
        for r in rows:
            print("| %s | %.1f m | %s | %s | %s | %s |" % (r["look"], r["dist_m"], r["frame"], r["pose"],
                                                       r.get("wrist_above_shoulder", "-"), r.get("wrist_above_nose", "-")))
        return
    if args.outdoor:
        trace = exposure_trace(out)
        g0, g1 = trace[0][2], trace[-1][2]
        cross = next((t for t, y, g in trace if y > 6.0), None)
        settle = next((t for t, y, g in trace if cross is not None and t > cross and abs(g - g1) < 0.1 * g1), None)
        print("exposure: gain %.2f inside -> %.2f outside; door crossed at t=%s s, settled (10%%) at t=%s s" % (g0, g1, cross, settle))
        (out / "exposure_trace.tsv").write_text("t_s\ty_m\tgain\n" + "\n".join("%s\t%s\t%s" % r for r in trace))
    dogs: Dict[str, Optional[float]] = {}
    cases: List[Tuple[str, np.ndarray, Optional[float]]] = [] if args.no_sim else sim_cases()
    if args.outdoor:
        cases = []
        for name, frame, pd, dd in outdoor_cases():
            cases.append((name, frame, pd))
            dogs[name] = dd
    for spec in args.real:
        path, _, label = spec.rpartition(":")
        if label.startswith("dog"):  # "dog" marks a real frame with a dog in it (distance unknown)
            dogs["real %s" % Path(path).stem] = -1.0
            label = "crowd"
        im = Image.open(path).convert("RGB")
        rgb = np.asarray(im if im.width < im.height else im.resize((1280, 720)))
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
        if args.outdoor or name in dogs:
            row["dog"] = "-" if dogs.get(name) is None else ("yes" if dogs[name] < 0 else "%.1f m" % dogs[name])
        if key:
            j = jev(rgb, key, dog=args.outdoor or name in dogs)
            spent += j["cost"] or 0.0
            row.update(jev_visible=j["visible"], jev_close=j["close"], jev_clear=j["clear"])
            if "dog_close" in j:
                row.update(jev_dog=j["dog_visible"], jev_dog_close=j["dog_close"])
        if args.gemini:
            g = gemini(rgb)
            spent += 0.0013
            row.update(gem_count=g["count"], gem_nearest=g["nearest"])
        rows.append(row)
        print(row, flush=True)
    cols = (["case", "truth"] + (["dog"] if dogs else []) + ["coco", "tallest"] + (["jev_visible", "jev_close", "jev_clear"] if key else [])
            + (["jev_dog", "jev_dog_close"] if key and dogs else []) + (["gem_count", "gem_nearest"] if args.gemini else []))
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(("%.2f" % r[c]) if isinstance(r.get(c), float) else str(r.get(c)) for c in cols) + " |")
    print("\nAPI spend about $%.4f" % spent)


if __name__ == "__main__":
    main()
