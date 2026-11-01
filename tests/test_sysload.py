import math
import subprocess
from collections import namedtuple
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from r1ai import sysload
from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.safety import Limits
from r1ai.sysload import SysLoad, busy_pct, parse_cpu_line, parse_loadavg, parse_meminfo, parse_pid_stat, parse_round, top_procs


def test_cpu_lines_and_usage_from_deltas():
    name, a = parse_cpu_line("cpu  100 0 50 800 50 0 0 0 0 0")
    assert name == "cpu" and len(a) == 8
    _, b = parse_cpu_line("cpu  160 0 70 880 70 10 10 0 0 0")
    # 200 ticks passed, 100 of them idle or iowait: half busy
    assert busy_pct(a, b) == 50.0
    assert busy_pct(a, a) is None and busy_pct(None, b) is None  # no time passed, or no baseline
    assert parse_cpu_line("cpu3 1 2 3 4")[1] == (1, 2, 3, 4, 0, 0, 0, 0)  # old kernels: fewer columns
    for bad in ("cpu 1 2 nan 4 5", "cpu 1 2 inf 4 5", "cpu 1 2 x 4 5", "cpu 1 2 -3 4 5", "cpu 1 2", "intr 1 2 3 4 5", ""):
        assert parse_cpu_line(bad) is None


def test_loadavg_and_meminfo():
    assert parse_loadavg("7.91 8.02 7.85 12/873 4321") == [7.91, 8.02, 7.85]
    assert parse_loadavg("nan 1 1") is None and parse_loadavg("1 2") is None and parse_loadavg("1 inf 2") is None
    m = parse_meminfo(["MemTotal:       7987000 kB", "MemFree: 10 kB", "MemAvailable:   5800000 kB"])
    assert m == {"MemTotal": 7987000, "MemAvailable": 5800000}
    assert parse_meminfo(["MemTotal: nan kB", "MemAvailable: 1 kB"]) is None
    assert parse_meminfo(["MemTotal: 0 kB"]) is None


def test_pid_stat_with_odd_names():
    rest = " S 1 1 1 0 -1 4194560 100 0 0 0 1234 567 0 0 20 0 1 0 100 0 0"
    assert parse_pid_stat("812 (state_estimator)" + rest) == (812, "state_estimator", 1801)
    assert parse_pid_stat("9 (we (i) rd))" + rest) == (9, "we (i) rd)", 1801)
    assert parse_pid_stat("9 (x) S 1") is None and parse_pid_stat("garbage") is None
    assert parse_pid_stat("9 (x)" + rest.replace("1234", "nan")) is None


def test_round_parsing_and_numbers():
    round1 = ["cpu  100 0 100 700 100 0 0 0 0 0", "cpu0 50 0 50 350 50 0 0 0 0 0", "cpu1 50 0 50 350 50 0 0 0 0 0",
              "L 7.9 8.0 7.8 3/500 99", "M MemTotal: 8000000", "M MemAvailable: 6000000",
              "P 812 1000 200 state_estimator", "P 900 500 0 r1_controller", "P 5 1 1 a name with spaces", "P x 1 1 bad"]
    s = parse_round(round1)
    assert set(s["cpu"]) == {"cpu", "cpu0", "cpu1"} and s["load"] == [7.9, 8.0, 7.8]
    assert s["procs"][(5, "a name with spaces")] == 2 and len(s["procs"]) == 3
    round2 = ["cpu  280 0 120 880 120 0 0 0 0 0", "cpu0 200 0 50 360 50 0 0 0 0 0", "cpu1 80 0 70 520 70 0 0 0 0 0",
              "L 8.1 8.0 7.8 3/500 99", "M MemTotal: 8000000", "M MemAvailable: 2000000",
              "P 812 1150 210 state_estimator", "P 900 520 0 r1_controller", "P 5 1 1 a name with spaces", "P 77 50 0 new"]
    load = SysLoad(lambda: None)
    load.feed(parse_round(round1), now=100.0)
    load.feed(parse_round(round2), now=110.0)
    snap = load._snap
    # 400 ticks passed (200 per core), 200 idle+iowait: 50 %. cpu0: 150 of 160 busy; cpu1: 50 of 240 busy
    assert snap["cpu_pct"] == 50.0 and snap["per_core"] == [93.8, 20.8] and snap["ncpu"] == 2
    assert snap["mem_total_mb"] == 7812 and snap["mem_used_mb"] == 5859 and snap["mem_pct"] == 75.0
    # state_estimator used 160 of the 200 ticks one core had: 80 % of a core; a process new since the last scan has no baseline
    assert snap["top"] == [{"pid": 812, "name": "state_estimator", "pct": 80.0}, {"pid": 900, "name": "r1_controller", "pct": 10.0}]
    assert snap["top_window_s"] == 10.0
    load.feed(parse_round([l for l in round2 if not l.startswith("P ")]), now=112.0)
    assert load._snap["top"][0]["name"] == "state_estimator"  # kept between scans
    for v in (snap["cpu_pct"], *snap["per_core"], *snap["load"], snap["mem_pct"]):
        assert math.isfinite(v)


def test_psutil_numbers_are_checked_too(monkeypatch):
    psutil = pytest.importorskip("psutil")
    t = namedtuple("t", "user nice system idle")
    times = lambda percpu=False: [t(1.0, 0.0, float("nan"), 5.0)] * 2 if percpu else t(2.0, 0.0, 1.0, 10.0)
    monkeypatch.setattr(sysload.Path, "exists", lambda self: False)  # take the psutil path on Linux too
    monkeypatch.setattr(psutil, "cpu_times", times)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("vm", (), {"total": 8e9, "available": float("inf")})())
    s = sysload.host_sample(False)
    assert set(s["cpu"]) == {"cpu"} and s["mem"] == {"MemTotal": 8e9 / 1024}  # the NaN core rows and the infinite figure are dropped


def test_top_procs_guards():
    assert top_procs({}, {(1, "a"): 5.0}, 0.0, 8) == [] and top_procs({}, {}, 100.0, 0) == []


def test_script_is_valid_sh():
    assert subprocess.run(["sh", "-n", "-c", sysload.SCRIPT]).returncode == 0
    cmd = sysload.ssh_command("172.20.10.3")
    assert cmd[0] == "ssh" and "BatchMode=yes" in cmd and cmd[-2] == "root@172.20.10.3" and cmd[-1].startswith("exec nice -n 19 sh -c ")


@pytest.mark.skipif(not Path("/proc/stat").exists(), reason="needs Linux /proc")
def test_script_runs_here():
    p = subprocess.Popen(["sh", "-c", sysload.SCRIPT], stdout=subprocess.PIPE, text=True)
    try:
        lines = []
        for line in p.stdout:
            if line.strip() == "." and lines:
                break
            lines.append(line.rstrip("\n"))
    finally:
        p.kill()
    s = parse_round(lines[1:])
    assert "cpu" in s["cpu"] and s["load"] and s["mem"] and s["procs"]


FAKE_ROBOT = r"""
import sys, time
for i, (busy, idle) in enumerate([(100, 900), (400, 1000)]):
    print("@\ncpu  %d 0 0 %d 0 0 0 0 0 0\ncpu0 %d 0 0 %d 0 0 0 0 0 0\nL 8 8 8 1/2 3\nM MemTotal: 1000\nM MemAvailable: 250" % (busy, idle, busy, idle))
    print("P 1 %d 0 busy one" % (busy // 2))
    print(".", flush=True)
time.sleep(30)
"""


def wait_for(fn, timeout=8.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    return fn()


def test_ssh_stream_feeds_numbers_and_follows_the_target():
    target = ["172.20.10.3"]
    load = SysLoad(lambda: target[0], command=lambda host: [sys.executable, "-c", FAKE_ROBOT])
    load.start()
    try:
        st = wait_for(lambda: (load.status() or {}).get("cpu_pct") is not None and load.status())
        assert st["source"] == "robot" and st["ok"] and st["cpu_pct"] == 75.0 and st["mem_pct"] == 75.0
        assert st["top"] == [{"pid": 1, "name": "busy one", "pct": 37.5}]
        sysload_idle = sysload.IDLE_S
        sysload.IDLE_S = 0.3  # nobody reads the numbers any more (no viewer open): the session is closed
        try:
            assert wait_for(lambda: load._proc is None and load._t == 0.0)
        finally:
            sysload.IDLE_S = sysload_idle
        assert wait_for(lambda: (load.status() or {}).get("mem_pct") == 75.0)  # and opened again when someone asks
        target[0] = None  # the bridge switched to a backend with nothing to measure: the session is closed
        assert wait_for(lambda: load.status() is None)
        assert wait_for(lambda: load._proc is None)
    finally:
        load.shutdown()


def test_ssh_failure_is_reported_and_backs_off():
    fail = [sys.executable, "-c", "import sys; sys.stderr.write('ssh: connect to host 172.20.10.3 port 22: Host is down\\n'); sys.exit(255)"]
    load = SysLoad(lambda: "172.20.10.3", command=lambda host: fail)
    load.start()
    try:
        st = wait_for(lambda: (load.status() or {}).get("error") and load.status())
        assert st["ok"] is False and "cpu_pct" not in st
        assert "Host is down" in st["error"] and st["age_s"] is None
        assert load._next_try > time.monotonic()  # waits before the next attempt
    finally:
        load.shutdown()
    assert not load._thread.is_alive()


def test_bad_target_is_ignored():
    calls = []
    load = SysLoad(lambda: "-oProxyCommand=evil", command=lambda host: calls.append(host) or ["true"])
    assert load.step() == 1.0 and load.status() is None and calls == []


def test_state_reports_the_sim_host():
    sim = SimRobot()
    try:
        app = create_app(sim, SimCamera(sim, 320, 200), Limits(), start_threads=False)
        c = TestClient(app)
        assert c.get("/api/state").json()["sysload"] is None  # nothing sampled yet
        load = app.state.sysload
        load.step()
        for _ in range(20):  # macOS updates its CPU counters coarsely: two reads 0.3 s apart can be equal
            time.sleep(0.3)
            load.step()
            if load._snap.get("cpu_pct") is not None:
                break
        s = c.get("/api/state").json()["sysload"]
        assert s["source"] == "sim host" and s["ok"] and s["error"] is None and s["age_s"] < 2
        assert s["ncpu"] >= 1
        if Path("/proc/stat").exists() or _has_psutil():  # else only the load average is known
            assert 0 <= s["cpu_pct"] <= 100 and len(s["per_core"]) == s["ncpu"]
            assert 0 < s["mem_used_mb"] <= s["mem_total_mb"]
        for k in ("cpu_pct", "mem_pct", "mem_used_mb", "mem_total_mb"):
            if s.get(k) is not None:
                assert math.isfinite(s[k])
        for v in (s.get("load") or []) + [v for v in s.get("per_core") or [] if v is not None]:
            assert math.isfinite(v)
    finally:
        sim.close()


def _has_psutil() -> bool:
    try:
        import psutil  # noqa: F401
    except ImportError:
        return False
    return True
