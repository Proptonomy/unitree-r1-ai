"""Close-range locating: how far off is each depth model's 3D point for the elevator call button as the robot walks up to
it (framdrift_3etg sim, r1air camera), 2026-10-31.

The reach step needs the button within a few cm (press.reach_box is 6 cm deep). This runs the bridge's own Locator
(floor scaling, the scale carried from the last look with enough floor, the wall normal from the depth patch) on
rendered frames from 1.3 m down to 0.3 m in front of the button, at the offsets and headings the earlier test used. The
box is the button's true projection (no vision model), so the error is the depth model's alone. The task itself doesn't
rely on depth any more (wall from the scan's floor edge + the camera ray, locate.ray_on_plane); this says whether a
better depth model would make depth usable again.

usage (tools/depth_bench/.venv): python close_range.py [moge yolo da3s_504 da3b_504 ... da3metric_l_504_own]  -> out/close_range.json
"""
import json, math, os, sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import warnings

warnings.filterwarnings("ignore")
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent.parent / "src"))
from r1ai.backends.sim_r1air import R1AirSim  # noqa: E402
from r1ai.camera import SimCamera  # noqa: E402
from r1ai.locate import Locator  # noqa: E402
from r1ai.recon.geometry import camera_to_map, r1_fisheye  # noqa: E402
from r1ai.recon.live import Depth  # noqa: E402
from r1ai.simworld import scene as sc  # noqa: E402

POSES = [(1.3, 0.3, 30), (1.0, 0.0, 0), (0.6, -0.1, -15), (0.45, 0.1, 10), (0.3, 0.12, 0)]  # (distance m, left m, heading off deg)
DA3 = {"da3s_504": "DA3-SMALL", "da3b_504": "DA3-BASE", "da3l_504": "DA3-LARGE-1.1", "da3mono_l_504": "DA3MONO-LARGE",
       "da3metric_l_504": "DA3METRIC-LARGE"}


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def da3_fn(repo, metres=False):
    import torch
    from depth_anything_3.api import DepthAnything3

    m = DepthAnything3.from_pretrained(f"depth-anything/{repo}").to("mps").eval()

    from r1ai.recon.geometry import Rectifier
    from r1ai.recon.live import H, W

    f = Rectifier(r1_fisheye(1280, 720), W, H).pinhole.f

    def fn(view):
        d = np.asarray(m.inference([view], process_res=504).depth[0], np.float32)
        if metres:  # DA3METRIC: metres = output * focal (px, at the processed size) / 300
            d = d * (f * d.shape[1] / view.shape[1]) / 300.0
        d = torch.from_numpy(d)[None, None]
        return torch.nn.functional.interpolate(d, size=view.shape[:2], mode="bilinear", align_corners=False)[0, 0].numpy()
    return fn


def frames():
    scene = sc.load("framdrift_3etg")
    b = scene.buttons[0]
    nx, ny = b.normal
    face = math.atan2(-ny, -nx)
    out = []
    for dist, off, dh in POSES:
        heading = face + math.radians(dh)
        lx, ly = -math.sin(face), math.cos(face)
        x, y = b.x + nx * dist + lx * off, b.y + ny * dist + ly * off
        c = Clock()
        s = R1AirSim(scene=scene, seed=3, clock=c, sleep=c.sleep, start_thread=False, start=(x, y, heading), battery_pct=100.0)
        rgb = SimCamera(s, 1280, 720).frame()
        R = np.array([[math.cos(-heading), -math.sin(-heading)], [math.sin(-heading), math.cos(-heading)]])
        truth = np.r_[R @ np.array([b.x - x, b.y - y]), b.z]
        model = r1_fisheye(1280, 720)
        T = camera_to_map(0.0, 0.0, 0.0, model.pitch_deg, model.height_m)
        u, v, ok = model.project((T[:3, :3].T @ (truth - T[:3, 3]))[None])
        box = {"x": float(u[0]) / 1280 - 0.01, "y": float(v[0]) / 720 - 0.01, "w": 0.02, "h": 0.02}
        out.append({"dist": dist, "off": off, "dh": dh, "rgb": rgb, "truth": truth, "box": box,
                    "normal": R @ np.array([nx, ny])})
    return out


def run(name, fs):
    own = name.endswith("_own")  # the metric model's own metres: no floor fit, no carried scale
    if name.removesuffix("_own") in DA3:
        fn, kind = da3_fn(DA3[name.removesuffix("_own")], metres=own), "moge"  # depth up to one scale, fitted on the floor like MoGe's
    else:
        d = Depth(name)
        fn, kind = d, d.kind
    loc = Locator(r1_fisheye(1280, 720), fn, kind)
    if own:
        loc.scale, loc.MIN_FLOOR_INLIERS = 1.0, 2.0  # never refit
    rows = []
    for f in fs:
        p, info = loc.point(f["rgb"], f["box"])
        r = {"dist": f["dist"], "scale_from": info.get("scale_from"), "why": info.get("why")}
        if p is not None:
            e = p - f["truth"]
            r.update(err_cm=[round(100 * float(v), 1) for v in e], err_3d_cm=round(100 * float(np.linalg.norm(e)), 1),
                     depth_err_pct=round(100 * float(np.linalg.norm(p[:2]) / np.linalg.norm(f["truth"][:2]) - 1), 1))
            if "normal_body" in info:
                r["normal_err_deg"] = round(math.degrees(math.acos(min(1.0, float(np.dot(info["normal_body"], f["normal"]))))), 1)
        rows.append(r)
        print(name, json.dumps(r), flush=True)
    return rows


if __name__ == "__main__":
    names = sys.argv[1:] or ["moge", "yolo", *DA3]
    fs = frames()
    path = ROOT / "out" / "close_range.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for n in names:
        res[n] = run(n, fs)
        path.write_text(json.dumps(res, indent=1))
