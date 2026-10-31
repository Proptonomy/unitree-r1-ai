"""Per-stage timing of the depth pipeline on the R1 itself (python3.8, numpy, PIL, rknnlite).

Superseded for the CPU stages by ../pipeline_bench.py, which times the live worker's own code: the map update here is a
30 Oct copy (np.unique per update, a 200-try RANSAC floor fit) that live.py no longer runs, so its map_* figures overstate
today's cost. Keep using this for the frame grab and the NPU networks.

Run: cd /root/r1exp && OPENBLAS_NUM_THREADS=1 PYTHONPATH=/root/r1exp/py:/root/r1exp \
     CYCLONEDDS_URI=file:///unitree/etc/cyclonedds_noshm.xml nice -n 10 python3 robot_bench.py
"""
import io, json, math, os, sys, time

import numpy as np
from PIL import Image

sys.path.insert(0, "/unitree/module/r1_arm_example/lib/python3.8/site-packages")
import geometry as G  # copy of src/r1ai/recon/geometry.py

N = int(os.environ.get("N", "20"))
NET_W, NET_H = 420, 280
VOX, L_OCC, L_FREE, L_MIN, L_MAX = 0.05, 0.85, -0.4, -2.0, 3.5


def timed(fn, n=N, warm=2):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        s = time.perf_counter(); fn(); t.append(time.perf_counter() - s)
    t = np.array(t) * 1000
    return {"median": round(float(np.median(t)), 1), "p90": round(float(np.percentile(t, 90)), 1)}


# ---- frame grab over DDS (videohub api 1001)
class Grabber:
    def __init__(self):
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.topic import Topic
        from cyclonedds.sub import DataReader
        from cyclonedds.pub import DataWriter
        from unitree_dds_wrapper.idl.unitree_api.msg import dds_ as api
        self.api = api
        dp = DomainParticipant(0)
        self.w = DataWriter(dp, Topic(dp, "rt/api/videohub/request", api.Request_))
        self.r = DataReader(dp, Topic(dp, "rt/api/videohub/response", api.Response_))
        time.sleep(2.5)

    def __call__(self):
        rid = time.monotonic_ns()
        q = self.api.Request_(); q.header.identity.id = rid; q.header.identity.api_id = 1001
        self.w.write(q)
        t0 = time.time()
        while time.time() - t0 < 3:
            for s in self.r.take(10):
                if s.header.identity.id == rid:
                    return bytes(s.binary)
            time.sleep(0.002)
        raise TimeoutError("videohub")


# ---- host side of MoGe (same as moge_host.py)
class MogeHost:
    def __init__(self, f_px, src_w, src_h):
        fx, fy = f_px * NET_W / src_w, f_px * NET_H / src_h
        v, u = np.mgrid[0:NET_H, 0:NET_W]
        self.a = ((u + 0.5) - NET_W / 2) / fx
        self.b = ((v + 0.5) - NET_H / 2) / fy
        self.src = (src_w, src_h)

    def __call__(self, P, scale):
        a, b, z = self.a.ravel(), self.b.ravel(), P[..., 2].ravel()
        num = (a * (P[..., 0].ravel() - a * z)).sum() + (b * (P[..., 1].ravel() - b * z)).sum()
        s = num / ((a * a).sum() + (b * b).sum())
        depth = (P[..., 2] + s) * float(np.ravel(scale)[0])
        depth[depth <= 0] = np.nan
        return np.asarray(Image.fromarray(depth.astype(np.float32)).resize(self.src, Image.NEAREST), np.float32)


def head_depth(h, scale, f_px, src_w, src_h):
    """MoGe-2 head output (3,H,W) -> metric z-depth on its own grid (exp remap + linear shift solve); see moge_host.py."""
    _, H, W = h.shape
    z = np.exp(h[2])
    x, y = h[0] * z, h[1] * z
    fx, fy = f_px * W / src_w, f_px * H / src_h
    v, u = np.mgrid[0:H, 0:W]
    a, b = ((u + 0.5) - W / 2) / fx, ((v + 0.5) - H / 2) / fy
    s = ((a * (x - a * z)).sum() + (b * (y - b * z)).sum()) / ((a * a).sum() + (b * b).sum())
    d = (z + s) * float(np.ravel(scale)[0])
    d[d <= 0] = np.nan
    return np.asarray(Image.fromarray(d.astype(np.float32)).resize((src_w, src_h), Image.NEAREST), np.float32)


# ---- map update (same as fuse.py: floor fit, free-space rays, dense log-odds grid)
class DenseGrid:
    def __init__(self, lo=(-10.0, -10.0, -1.0), size_m=(20.0, 20.0, 4.0)):
        self.lo = np.floor(np.array(lo) / VOX).astype(np.int64)
        self.shape = tuple(int(round(v / VOX)) for v in size_m)
        self.a = np.zeros(self.shape, np.float32)

    def update(self, keys, lv):
        k = keys - self.lo
        ok = np.all((k >= 0) & (k < self.shape), axis=1)
        flat = np.unique(np.ravel_multi_index(tuple(k[ok].T), self.shape))
        f = self.a.reshape(-1)
        f[flat] = np.clip(f[flat] + lv, L_MIN, L_MAX)


def fit_floor(P_floor, n_true, rng=np.random.default_rng(0)):
    best = None
    for _ in range(200):
        a, b, c = P_floor[rng.choice(len(P_floor), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        n = n if n @ n_true > 0 else -n
        if n @ n_true < math.cos(math.radians(25)):
            continue
        inl = np.abs(P_floor @ n - n @ a) < 0.03 * max(n @ a, 0.1)
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P_floor[best]
    c = Q.mean(0)
    n = np.linalg.eigh(np.cov((Q - c).T))[1][:, 0]
    n = n if n @ n_true > 0 else -n
    return n, float(n @ c)


def main():
    from rknnlite.api import rknn_runtime
    # the robot keeps librknnrt in /usr/lib/aarch64-linux-gnu; rknnlite only looks in /usr/lib (don't touch system dirs)
    rknn_runtime.RKNNRuntime._get_rknn_api_lib_path = lambda self, *a, **k: "/usr/lib/aarch64-linux-gnu/librknnrt.so"
    from rknnlite.api import RKNNLite
    out = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "load_avg": os.getloadavg(),
           "npu_freq_hz": open("/sys/class/devfreq/fdab0000.npu/cur_freq").read().strip(), "n": N, "stages": {}, "npu": {}}
    S = out["stages"]
    g = Grabber()
    jpg = g()
    open("frame.jpg", "wb").write(jpg)
    S["grab_videohub"] = timed(g, n=10)
    rgb = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
    out["frame"] = list(rgb.shape)
    S["decode_jpeg"] = timed(lambda: np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")))
    rect = G.Rectifier(G.r1_fisheye(rgb.shape[1], rgb.shape[0]), 518, 336)
    t = time.perf_counter(); rect(rgb); out["rectify_maps_once_ms"] = round(1000 * (time.perf_counter() - t), 1)
    S["rectify"] = timed(lambda: rect(rgb))
    r518, ok = rect(rgb)
    S["resize_net"] = timed(lambda: np.asarray(Image.fromarray(r518).resize((NET_W, NET_H), Image.BILINEAR, reducing_gap=None)))
    x = np.asarray(Image.fromarray(r518).resize((NET_W, NET_H), Image.BILINEAR, reducing_gap=None))[None]
    print(json.dumps(out), flush=True)

    pin = rect.pinhole
    host = MogeHost(pin.f, 518, 336)
    results = {}
    # YOLO26n-depth 512 (the live default; rknn_2026-10-31/): float NCHW, RGB / 255, the view stretched to a square
    y512 = (np.asarray(Image.fromarray(r518).resize((512, 512), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0).copy()
    x300 = np.asarray(Image.fromarray(r518).resize((294, 196), Image.BILINEAR, reducing_gap=None))[None]  # 300 tokens of 14 px
    for name, path, inp, fmt in (("moge_s600_fp16", "moge2_vits_600_head_fp16.rknn", x, "nhwc"), ("moge_s600_i8", "moge2_vits_600_head_i8.rknn", x, "nhwc"),
                                 ("moge_s300_fp16", "moge2_vits_300_head_fp16.rknn", x300, "nhwc"),
                                 ("yolo26n_512_fp16", "yolo26n_512_fp16.rknn", y512, "nchw"),
                                 ("da2_s_fp16", "da2_metric_fp16.rknn", r518[None], "nhwc")):
        if not os.path.exists(path):
            continue
        for core in ("NPU_CORE_0", "NPU_CORE_0_1_2"):
            r = RKNNLite(verbose=False)
            assert r.load_rknn(path) == 0
            assert r.init_runtime(core_mask=getattr(RKNNLite, core)) == 0
            o = r.inference(inputs=[inp], data_format=fmt)
            out["npu"][f"{name}|{core}"] = timed(lambda: r.inference(inputs=[inp], data_format=fmt))
            print(name, core, out["npu"][f"{name}|{core}"], flush=True)
            results[name] = o
            r.release()
    # post-processing + map update on the real NPU output
    h, scale = results["moge_s600_fp16"][0][0], results["moge_s600_fp16"][1]
    S["moge_post"] = timed(lambda: head_depth(h, scale, pin.f, 518, 336))
    d = head_depth(h, scale, pin.f, 518, 336)
    stride = 3
    v, u = np.mgrid[0:pin.height:stride, 0:pin.width:stride]
    rays = np.stack([(u + 0.5 - pin.cx) / pin.f, (v + 0.5 - pin.cy) / pin.f, np.ones_like(u, float)], -1)
    dd = d[::stride, ::stride]
    oo = ok[::stride, ::stride] & np.isfinite(dd) & (dd > 0.3) & (dd < 5)
    fd = G.floor_depth(pin)[::stride, ::stride]
    rows = (np.arange(pin.height)[::stride] >= pin.height * 0.6)[:, None]
    n_true = G.body_from_camera(pin.pitch_deg).T @ np.array([0.0, 0.0, -1.0])
    T = G.camera_to_map(0.0, 0.0, 0.0)
    grid = DenseGrid()
    st = {}

    def rays_free():
        Pc = rays[oo] * dd[oo][:, None]
        dist = np.linalg.norm(Pc, axis=1)
        t = np.arange(int(np.ceil(dist.max() / VOX)))[None, :] * VOX
        mask = t < (dist[:, None] - 1.5 * VOX)
        st["Pc"], st["Fc"] = Pc, ((Pc / dist[:, None])[:, None, :] * t[..., None])[mask]

    def floor():
        m = oo & rows & np.isfinite(fd) & (fd < 4)
        st["plane"] = fit_floor(rays[m] * dd[m][:, None], n_true)

    def to_map():
        nrm, h = st["plane"]
        f = lambda X: np.floor(np.c_[(X @ T[:3, :3].T + T[:3, 3])[:, :2], h - X @ nrm] / VOX).astype(np.int64)
        st["hits"], st["free"] = f(st["Pc"]), f(st["Fc"])

    def update():
        grid.update(st["free"], L_FREE)
        grid.update(st["hits"], L_OCC)

    S["map_rays_free_space"] = timed(rays_free, n=5)
    S["map_floor_fit"] = timed(floor, n=5)
    S["map_to_map"] = timed(to_map, n=5)
    S["map_grid_update"] = timed(update, n=5)
    out["map_rays"], out["map_free_samples"] = int(len(st["Pc"])), int(len(st["Fc"]))
    out["floor_plane_height_m"] = round(st["plane"][1], 3)
    np.save("depth_fp16.npy", d.astype(np.float16))
    out["load_avg_end"] = os.getloadavg()
    json.dump(out, open("robot_timing.json", "w"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
