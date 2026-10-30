"""Sustained, pipelined depth on the robot: grab+rectify (thread 1) -> NPU (thread 2) -> depth+map (thread 3).

Measures real frames/s over DURATION seconds, per-stage times, the controller's CPU share before/during, and temperatures.
Run like robot_bench.py (same env); DURATION=60 by default. Read-only for the robot: no motion, no mode change.
"""
import io, json, os, queue, threading, time

import numpy as np
from PIL import Image

import robot_bench as RB  # grabber, head_depth, DenseGrid, fit_floor, geometry

DURATION = float(os.environ.get("DURATION", "60"))


def proc_cpu(names, dt=3.0):
    """CPU % of processes whose cmdline contains each name, over dt seconds (from /proc)."""
    def ticks():
        out = {}
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
                st = open(f"/proc/{pid}/stat").read().split()
            except OSError:
                continue
            for n in names:
                if n in cmd:
                    out[n] = out.get(n, 0) + int(st[13]) + int(st[14])
        return out
    a = ticks(); time.sleep(dt); b = ticks()
    hz = os.sysconf("SC_CLK_TCK")
    return {n: round(100.0 * (b.get(n, 0) - a.get(n, 0)) / hz / dt, 1) for n in names}


def temps():
    out = {}
    for z in sorted(os.listdir("/sys/class/thermal")):
        if z.startswith("thermal_zone"):
            try:
                out[open(f"/sys/class/thermal/{z}/type").read().strip()] = int(open(f"/sys/class/thermal/{z}/temp").read()) / 1000
            except OSError:
                pass
    return out


def main():
    from rknnlite.api import rknn_runtime
    rknn_runtime.RKNNRuntime._get_rknn_api_lib_path = lambda self, *a, **k: "/usr/lib/aarch64-linux-gnu/librknnrt.so"
    from rknnlite.api import RKNNLite
    watch = ["r1_controller", "state_estimator_service", "basic_service"]
    report = {"duration_s": DURATION, "cpu_before": proc_cpu(watch), "temps_before": temps(), "load_before": os.getloadavg()}
    g = RB.Grabber()
    rgb0 = np.asarray(Image.open(io.BytesIO(g())).convert("RGB"))
    rect = RB.G.Rectifier(RB.G.r1_fisheye(rgb0.shape[1], rgb0.shape[0]), 518, 336)
    rect(rgb0)
    pin = rect.pinhole
    r = RKNNLite(verbose=False)
    assert r.load_rknn("moge2_vits_600_head_fp16.rknn") == 0
    assert r.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) == 0
    q1, q2 = queue.Queue(maxsize=2), queue.Queue(maxsize=2)
    stop = threading.Event()
    t = {"grab": [], "npu": [], "post_map": [], "done_at": []}
    stride = 3
    v, u = np.mgrid[0:pin.height:stride, 0:pin.width:stride]
    rays = np.stack([(u + 0.5 - pin.cx) / pin.f, (v + 0.5 - pin.cy) / pin.f, np.ones_like(u, float)], -1)
    fd = RB.G.floor_depth(pin)[::stride, ::stride]
    rows = (np.arange(pin.height)[::stride] >= pin.height * 0.6)[:, None]
    n_true = RB.G.body_from_camera(pin.pitch_deg).T @ np.array([0.0, 0.0, -1.0])
    T = RB.G.camera_to_map(0.0, 0.0, 0.0)
    grid = RB.DenseGrid()

    def stage_grab():
        while not stop.is_set():
            s = time.perf_counter()
            try:
                jpg = g()
            except TimeoutError:
                t["grab_timeouts"] = t.get("grab_timeouts", 0) + 1
                continue
            rgb = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
            r518, ok = rect(rgb)
            x = np.asarray(Image.fromarray(r518).resize((RB.NET_W, RB.NET_H), Image.BILINEAR, reducing_gap=None))[None]
            t["grab"].append(time.perf_counter() - s)
            q1.put((x, ok))

    def stage_npu():
        while not stop.is_set():
            try:
                x, ok = q1.get(timeout=1)
            except queue.Empty:
                continue
            s = time.perf_counter()
            o = r.inference(inputs=[x], data_format="nhwc")
            t["npu"].append(time.perf_counter() - s)
            q2.put((o, ok))

    def stage_map():
        while not stop.is_set():
            try:
                o, ok = q2.get(timeout=1)
            except queue.Empty:
                continue
            s = time.perf_counter()
            d = RB.head_depth(o[0][0], o[1], pin.f, 518, 336)
            dd = d[::stride, ::stride]
            oo = ok[::stride, ::stride] & np.isfinite(dd) & (dd > 0.3) & (dd < 5)
            Pc = rays[oo] * dd[oo][:, None]
            dist = np.linalg.norm(Pc, axis=1)
            tt = np.arange(int(np.ceil(dist.max() / RB.VOX)))[None, :] * RB.VOX
            Fc = ((Pc / dist[:, None])[:, None, :] * tt[..., None])[tt < (dist[:, None] - 1.5 * RB.VOX)]
            m = oo & rows & np.isfinite(fd) & (fd < 4)
            nrm, h = RB.fit_floor(rays[m] * dd[m][:, None], n_true)
            f = lambda X: np.floor(np.c_[(X @ T[:3, :3].T + T[:3, 3])[:, :2], h - X @ nrm] / RB.VOX).astype(np.int64)
            grid.update(f(Fc), RB.L_FREE)
            grid.update(f(Pc), RB.L_OCC)
            t["post_map"].append(time.perf_counter() - s)
            t["done_at"].append(time.time())

    th = [threading.Thread(target=fn, daemon=True) for fn in (stage_grab, stage_npu, stage_map)]
    t0 = time.time()
    for x in th:
        x.start()
    time.sleep(DURATION / 2)
    report["cpu_during"] = proc_cpu(watch + ["robot_pipeline"])
    time.sleep(max(0.0, DURATION / 2 - 3))
    stop.set()
    for x in th:
        x.join(timeout=5)
    done = [d for d in t["done_at"] if d > t0 + 5]  # skip warm-up
    span = (done[-1] - done[0]) if len(done) > 1 else float("nan")
    report.update({
        "frames_done": len(t["done_at"]), "fps_steady": round((len(done) - 1) / span, 2) if len(done) > 1 else None,
        "ms": {k: round(1000 * float(np.median(v)), 1) for k, v in t.items() if k not in ("done_at", "grab_timeouts") and v},
        "grab_timeouts": t.get("grab_timeouts", 0),
        "temps_after": temps(), "load_after": os.getloadavg(),
    })
    r.release()
    json.dump(report, open("robot_pipeline.json", "w"), indent=1)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
