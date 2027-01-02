"""The program that runs on him (robot/live_posture.py), unchanged, against the simulated robot: modes 830 and 833, his command ramps, our walk files, the arm messages.

    python rehearse.py WALK.onnx ARMS.onnx [--world "weak motors"] [--picture OUT.png] -- "crouch=0.3 2" "lift_right=1 3" ["--arms"]
"""
import importlib.util, json, os, sys, tempfile, types
from pathlib import Path
import numpy as np
import posture as P
from posture import A, J, KD, KP, REST, Y
from slot import LIMIT

SLOT_OF = [b + i for b, n in ((0, 6), (6, 6), (15, 4), (22, 4)) for i in range(n)]          # Y order -> motor slots on the wire


class Robot(P.Walk):
    def __init__(self, files, world):
        from sim import WORLDS
        super().__init__(None, 1, **WORLDS[world]); back = np.argsort(A); a = np.array(A); g = P.net(files[1]); self.nets = {830: P.net(files[0]), 833: lambda x: g(np.concatenate([x.reshape(10, 69)[:, np.r_[0:9, 9 + back, 29 + back, 49 + back]], np.zeros((10, 6), np.float32)], 1).reshape(1, 750))[a]}
        self.mode, self.cmd, self.left, self.t, self.arm, self.top, self.shots, self.low = 830, np.zeros(3), 0.0, 0.0, None, dict(feet=0.0), [], []; self.f = self.nets[830]; tick = self.r.tick
        def moved(t, kp, kd):                                                                # the arm message is mixed in by its weight, only in 833
            if self.arm and self.mode == 833: w, q = self.arm; t = t.copy(); i = [J.index(n) for n in Y[12:]]; t[i] = (1 - w) * t[i] + w * q
            tick(t, kp, kd)
        self.r.tick = moved
        for _ in range(100): self.step(np.zeros(3))
        self.r.reset_stats()
    def switch(self, i):
        i = {811: 830}.get(i, i)
        if i == self.mode or (self.mode == 833 and self.arm and self.arm[0] > .01): return
        self.mode, self.h, self.f, self.c, self.last = i, None, self.nets[i], np.zeros(3), np.zeros(20); self.UP, self.DOWN = (P.Walk.UP, P.Walk.DOWN) if i == 830 else (P.Armed.UP, P.Armed.DOWN)
    def sleep(self, s):
        self.t += max(s, 1e-4)
        while self.done < self.t: self.done += .02; self.left -= .02; self.step(self.cmd if self.left > 0 else np.zeros(3)); self.low.append((self.t, self.r.height, *self.r.d.xpos[self.feet][:, 2]))
    done = 0.0
    def body(self):
        m = [types.SimpleNamespace(q=0.0, dq=0.0, tau_est=0.0) for _ in range(35)]; q, dq = self.r.q, self.r.dq; tau = np.clip(KP * (self.prev - q) - KD * dq, -LIMIT, LIMIT)
        for y, s in enumerate(SLOT_OF): j = J.index(Y[y]); m[s] = types.SimpleNamespace(q=float(q[j]), dq=float(dq[j]), tau_est=float(tau[j]))
        return types.SimpleNamespace(imu_state=types.SimpleNamespace(quaternion=[float(x) for x in self.r.d.qpos[3:7]], gyroscope=[float(x) for x in self.r.d.qvel[3:6]]), motor_state=m, wireless_remote=[0] * 40)


def rehearse(files, steps, world="normal", arms=False, where=None):
    """-> (the program's last words, the simulated robot)"""
    import contextlib, io, poses
    r = Robot(files, world); r.feet = poses.F; made = lambda **k: types.SimpleNamespace(**k)
    def write(q): d = json.loads(q.parameter); r.cmd, r.left = np.array(d["velocity"]), d["duration"]
    class ArmSdk:
        def __init__(s): s.msg = types.SimpleNamespace(motor_cmd=[types.SimpleNamespace() for _ in range(35)])
        def write(s): r.arm = (s.weight, np.array([s.msg.motor_cmd[i].q for i in SLOT_OF[12:]]))
    R = types.SimpleNamespace(r=None, state=r.body, latest=lambda _: r.body(), fsm=lambda tries=1: r.mode, set_fsm=r.switch, moving=lambda m: 0.0, sport=types.SimpleNamespace(w=types.SimpleNamespace(write=write)))
    mods = {"run_motion": R, "lowlib": types.SimpleNamespace(api=types.SimpleNamespace(Request_=made, RequestHeader_=made, RequestIdentity_=made, RequestLease_=made, RequestPolicy_=made)), "unitree_dds_wrapper.robots.r1.r1_pub": types.SimpleNamespace(ArmSdk=ArmSdk)}
    mods.update({n: types.ModuleType(n) for n in ("unitree_dds_wrapper", "unitree_dds_wrapper.robots", "unitree_dds_wrapper.robots.r1")}); sys.modules.update(mods); argv, sys.argv = sys.argv, ["live_posture.py", "--go"] + ["--arms"] * arms
    spec = importlib.util.spec_from_file_location("live_posture", Path(__file__).parent / "robot/live_posture.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.argv = argv
    m.time = types.SimpleNamespace(time=lambda: r.t, sleep=r.sleep); m.HERE = (where or tempfile.mkdtemp()) + "/"; m.which = lambda n=0: "free" if "free" in str(files[n]) else "trained" if "trained" in str(files[n]) or "rl" in str(files[n]) else "plain"; out = io.StringIO()
    with contextlib.redirect_stdout(out): m.main([m.parse(s) for s in steps])
    for _ in range(50): r.sleep(.02)
    return out.getvalue().strip(), r


if __name__ == "__main__":
    i = sys.argv.index("--"); a, steps = sys.argv[1:i], sys.argv[i + 1:]; arms = "--arms" in steps; steps = [s for s in steps if s != "--arms"]; world = a[a.index("--world") + 1] if "--world" in a else "normal"
    words, r = rehearse(a[:2], steps, world, arms); L = np.array(r.low); F = L[:, 2:4] - L[0, 2:4]; print("%-12s %s\n             lowest hips %.1f cm lower | left foot up to %.1f cm, right foot up to %.1f cm | %s, ends in mode %d, %.1f s" % (world, words.replace("\nDONE", ""), 100 * (L[0, 1] - L[:, 1].min()), *(100 * F.max(0)), "still up" if r.ok else "FELL", r.mode, r.t))
