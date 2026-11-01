"""CPU and RAM use of the robot (or, in the simulator, of the machine the bridge runs on) for the viewer's top bar.

The robot's RK3588 already runs at a load of about 8 on its 8 cores (docs/robot.md), so whatever we add on it
(on-robot relays, vision) has to be watched. Nothing is installed on the robot: the bridge keeps one ssh session
open that runs a plain `sh` loop at nice 19. Every 2 s it prints the `cpu` lines of /proc/stat, /proc/loadavg and
two lines of /proc/meminfo; every 5th time also utime+stime of each process from /proc/<pid>/stat. It uses shell
builtins and one `awk` per scan, and all the maths (usage from deltas, top processes) happens here.
It only runs while someone reads the numbers (a viewer polling /api/state). If ssh fails the bridge retries with
backoff and the viewer shows "n/a"; nothing else depends on it.
"""

from __future__ import annotations

import math
import os
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

PERIOD_S = 2.0
PROCS_EVERY = 5  # the per-process scan runs every 5th round (10 s): it reads ~400 small files
STALE_S = 3 * PERIOD_S + 2.0  # no fresh round for this long: the numbers are old (the link or ssh died)
BACKOFF_S = (2.0, 4.0, 8.0, 16.0, 30.0)
IDLE_S = 15.0  # nobody asked for the numbers this long (no viewer open): close the ssh session and stop sampling
TOP_N = 4

# POSIX sh: builtins, one `sleep` per round, and one `awk` per process scan (it reads every /proc/<pid>/stat with
# getline, which skips a process that just ended; ~8 ms for 400 processes, where a shell loop took ~85 ms).
# A round is "@", the cpu lines, "L <loadavg>", "M <key> <kB>" lines, on scan rounds "P <pid> <utime> <stime> <comm>"
# lines, then ".". When ssh goes away, the next echo gets SIGPIPE and the loop ends with it: nothing is left running.
SCRIPT = r"""n=0
while :; do
  echo @
  while read -r l; do case $l in cpu*) echo "$l";; *) break;; esac; done < /proc/stat
  read -r l < /proc/loadavg; echo "L $l"
  while read -r k v _; do case $k in MemTotal:|MemAvailable:) echo "M $k $v";; esac; done < /proc/meminfo
  if [ $((n % PROCS_EVERY)) -eq 0 ]; then
    awk 'BEGIN { for (i = 1; i < ARGC; i++) if ((getline l < ARGV[i]) > 0) { close(ARGV[i]); split(l, p, " ");
      s = l; sub(/.*\) /, "", s); split(s, a, " "); c = l; sub(/^[0-9]+ \(/, "", c); sub(/\) [^)]*$/, "", c);
      print "P", p[1], a[12], a[13], c } }' /proc/[0-9]*/stat 2>/dev/null
  fi
  echo .
  n=$((n + 1))
  sleep PERIOD
done
""".replace("PROCS_EVERY", str(PROCS_EVERY)).replace("PERIOD", "%g" % PERIOD_S)

_HOST_RE = re.compile(r"^[A-Za-z0-9.:-]+$")


def _num(s: object) -> Optional[float]:
    """A finite number or None (NaN, inf and garbage are dropped)."""
    try:
        v = float(s)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_cpu_line(line: str) -> Optional[Tuple[str, Tuple[float, ...]]]:
    """'cpu3 10 0 5 80 1 0 0 0 0 0' -> ('cpu3', (user, nice, system, idle, iowait, irq, softirq, steal))."""
    parts = line.split()
    if not parts or not parts[0].startswith("cpu") or len(parts) < 5:
        return None
    vals = [_num(p) for p in parts[1:9]]
    if any(v is None or v < 0 for v in vals):
        return None
    vals += [0.0] * (8 - len(vals))  # old kernels have fewer columns
    return parts[0], tuple(vals)  # type: ignore[return-value]


def parse_loadavg(line: str) -> Optional[List[float]]:
    vals = [_num(p) for p in line.split()[:3]]
    return vals if len(vals) == 3 and all(v is not None and v >= 0 for v in vals) else None  # type: ignore[return-value]


def parse_meminfo(lines: Iterable[str]) -> Optional[Dict[str, float]]:
    """MemTotal and MemAvailable in kB (MemAvailable is what the kernel can give without swapping)."""
    out: Dict[str, float] = {}
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
            v = _num(parts[1])
            if v is not None and v >= 0:
                out[parts[0][:-1]] = v
    if "MemTotal" not in out or out["MemTotal"] <= 0:
        return None
    return out


def parse_pid_stat(text: str) -> Optional[Tuple[int, str, float]]:
    """/proc/<pid>/stat -> (pid, comm, utime + stime). comm may hold spaces and parentheses, so cut at the last ')'."""
    try:
        head, rest = text.rsplit(")", 1)
        pid_s, comm = head.split("(", 1)
        f = rest.split()
        pid, ticks = int(pid_s), (_num(f[11]), _num(f[12]))
    except (ValueError, IndexError):
        return None
    if ticks[0] is None or ticks[1] is None:
        return None
    return pid, comm, ticks[0] + ticks[1]


def parse_round(lines: Sequence[str]) -> Dict[str, object]:
    """One round of SCRIPT's output (without the '@' and '.' markers) -> a raw sample for SysLoad.feed."""
    cpu: Dict[str, Tuple[float, ...]] = {}
    mem: List[str] = []
    load = None
    procs: Optional[Dict[Tuple[int, str], float]] = None
    for line in lines:
        if line.startswith("cpu"):
            c = parse_cpu_line(line)
            if c:
                cpu[c[0]] = c[1]
        elif line.startswith("L "):
            load = parse_loadavg(line[2:])
        elif line.startswith("M "):
            mem.append(line[2:])
        elif line.startswith("P "):
            parts = line[2:].split(" ", 3)
            if len(parts) == 4:
                pid, u, s = _num(parts[0]), _num(parts[1]), _num(parts[2])
                if pid is not None and u is not None and s is not None:
                    procs = procs if procs is not None else {}
                    procs[(int(pid), parts[3])] = u + s
    return {"cpu": cpu, "load": load, "mem": parse_meminfo(mem), "procs": procs}


def busy_pct(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> Optional[float]:
    """CPU use between two /proc/stat rows, in percent: everything but idle and iowait."""
    if not a or not b:
        return None
    total = sum(b[:8]) - sum(a[:8])
    if total <= 0:
        return None
    idle = (b[3] + b[4]) - (a[3] + a[4])
    return round(min(100.0, max(0.0, 100.0 * (total - idle) / total)), 1)


def top_procs(prev: Dict[Tuple[int, str], float], cur: Dict[Tuple[int, str], float], total_ticks: float, ncpu: int,
              n: int = TOP_N) -> List[Dict[str, object]]:
    """The busiest processes between two scans, in percent of one core like `top` (so 120 % is 1.2 cores).
    total_ticks is the aggregate cpu row's delta over the same time; it is in the same unit as the process times."""
    if total_ticks <= 0 or ncpu <= 0:
        return []
    per_core = total_ticks / ncpu
    rows = []
    for key, t in cur.items():
        d = t - prev.get(key, t)  # a process that started between the scans has no baseline yet
        if d > 0:
            rows.append({"pid": key[0], "name": key[1], "pct": round(100.0 * d / per_core, 1)})
    rows.sort(key=lambda r: -r["pct"])  # type: ignore[operator]
    return rows[:n]


def host_sample(with_procs: bool) -> Dict[str, object]:
    """The same raw sample for the machine the bridge runs on: /proc on Linux, psutil (if installed) elsewhere,
    else only the load average."""
    if Path("/proc/stat").exists():
        with open("/proc/stat") as f:
            cpu = dict(c for c in (parse_cpu_line(l) for l in f if l.startswith("cpu")) if c)
        with open("/proc/loadavg") as f:
            load = parse_loadavg(f.read())
        with open("/proc/meminfo") as f:
            mem = parse_meminfo(f)
        procs = None
        if with_procs:
            procs = {}
            for p in Path("/proc").glob("[0-9]*/stat"):
                try:
                    r = parse_pid_stat(p.read_text())
                except OSError:
                    continue
                if r:
                    procs[(r[0], r[1])] = r[2]
        return {"cpu": cpu, "load": load, "mem": mem, "procs": procs}
    load = None
    try:
        load = [v for v in (_num(x) for x in os.getloadavg()) if v is not None]
        load = load if len(load) == 3 else None
    except OSError:
        pass
    try:
        import psutil
    except ImportError:
        return {"cpu": {}, "load": load, "mem": None, "procs": None, "ncpu": os.cpu_count()}

    # the same text the /proc path parses, so every number passes the same finite checks
    def line(name: str, t) -> str:
        return " ".join([name] + [str(getattr(t, k, 0.0) or 0.0) for k in ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")])

    lines = [line("cpu", psutil.cpu_times())] + [line("cpu%d" % i, t) for i, t in enumerate(psutil.cpu_times(percpu=True))]
    cpu = dict(c for c in (parse_cpu_line(l) for l in lines) if c)
    vm = psutil.virtual_memory()
    mem = parse_meminfo(["MemTotal: %s" % (vm.total / 1024.0), "MemAvailable: %s" % (vm.available / 1024.0)])
    procs = None
    if with_procs:
        procs = {}
        for p in psutil.process_iter(["name", "cpu_times"]):
            t = p.info.get("cpu_times")
            ticks = _num(t.user + t.system) if t is not None else None
            if ticks is not None:
                procs[(p.pid, p.info.get("name") or "?")] = ticks
    return {"cpu": cpu, "load": load, "mem": mem, "procs": procs}


def ssh_command(host: str) -> List[str]:
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
            "-o", "LogLevel=ERROR", "root@" + host, "exec nice -n 19 sh -c " + shlex.quote(SCRIPT)]


class SysLoad:
    """Samples CPU and RAM every 2 s from where target() points: an IP or host name -> that robot over ssh,
    "" -> this machine, None -> nothing. target() is asked again every second, so a backend switch follows at once."""

    def __init__(self, target: Callable[[], Optional[str]], command: Callable[[str], List[str]] = ssh_command,
                 period: float = PERIOD_S):
        self.target, self.command, self.period = target, command, period
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._rounds = 0
        self._asked = 0.0
        self._reset(None)

    def _reset(self, where: Optional[str]) -> None:
        with self._lock:
            self._where = where
            self._prev: Optional[Dict[str, object]] = None
            self._prev_procs: Optional[Tuple[Dict[Tuple[int, str], float], float]] = None
            self._snap: Dict[str, object] = {}
            self._t = 0.0
            self._error: Optional[str] = None
            self._tries = 0
            self._next_try = 0.0

    def feed(self, sample: Dict[str, object], now: Optional[float] = None) -> None:
        """Turn a raw sample into the numbers the viewer shows, using the previous sample for the deltas."""
        now = time.monotonic() if now is None else now
        cpu: Dict[str, Tuple[float, ...]] = sample.get("cpu") or {}  # type: ignore[assignment]
        cores = sorted((k for k in cpu if k != "cpu"), key=lambda k: int(k[3:]) if k[3:].isdigit() else 0)
        with self._lock:
            prev_cpu: Dict[str, Tuple[float, ...]] = (self._prev or {}).get("cpu") or {}  # type: ignore[assignment]
            snap: Dict[str, object] = {
                "cpu_pct": busy_pct(prev_cpu.get("cpu"), cpu.get("cpu")),
                "per_core": [busy_pct(prev_cpu.get(k), cpu.get(k)) for k in cores],
                "ncpu": len(cores) or sample.get("ncpu"),
                "load": [round(v, 2) for v in sample["load"]] if sample.get("load") else None,  # type: ignore[union-attr]
            }
            mem = sample.get("mem")
            if isinstance(mem, dict) and "MemAvailable" in mem:
                total, avail = mem["MemTotal"], min(mem["MemAvailable"], mem["MemTotal"])
                snap.update(mem_total_mb=round(total / 1024.0), mem_used_mb=round((total - avail) / 1024.0),
                            mem_pct=round(100.0 * (total - avail) / total, 1))
            procs = sample.get("procs")
            if isinstance(procs, dict) and "cpu" in cpu:
                tot = sum(cpu["cpu"][:8])
                if self._prev_procs is not None:
                    snap["top"] = top_procs(self._prev_procs[0], procs, tot - self._prev_procs[1], len(cores) or 1)
                    snap["top_window_s"] = round(now - self._prev_procs[2], 1)  # type: ignore[misc]
                self._prev_procs = (procs, tot, now)  # type: ignore[assignment]
            elif "top" in self._snap:  # keep the last top list between scans
                snap["top"], snap["top_window_s"] = self._snap["top"], self._snap.get("top_window_s")
            self._prev, self._snap, self._t = sample, snap, now
            self._error, self._tries = None, 0

    def status(self) -> Optional[Dict[str, object]]:
        self._asked = time.monotonic()
        with self._lock:
            where = self._where
            if where is None:
                return None
            age = time.monotonic() - self._t if self._t else None
            out: Dict[str, object] = {"source": "sim host" if where == "" else "robot", "ok": age is not None and age < STALE_S,
                                      "age_s": round(age, 1) if age is not None else None, "error": self._error}
            out.update(self._snap)
            return out

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="sysload", daemon=True)
            self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._kill()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _kill(self) -> None:
        p, self._proc = self._proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._stop.wait(self.step())
        self._kill()

    def step(self) -> float:
        """One round of the sampler thread: follow target(), sample this machine or keep the ssh session up.
        Returns how long to wait before the next round."""
        try:
            where = self.target()
        except Exception:
            where = None
        if where is not None and where != "" and not _HOST_RE.match(where):
            where = None
        if where != self._where:
            self._kill()
            self._reset(where)
            self._rounds = 0
        if time.monotonic() - self._asked > IDLE_S:
            self._kill()
            if self._t:
                self._reset(where)  # old numbers would read as current when a viewer opens again
            return 1.0
        if where != "":
            if where is not None:
                self._keep_ssh(where)
            return 1.0
        try:
            self.feed(host_sample(self._rounds % PROCS_EVERY == 0))
        except Exception as e:  # never let a sampling error end the thread
            with self._lock:
                self._error = "%s: %s" % (type(e).__name__, e)
        self._rounds += 1
        return self.period

    def _keep_ssh(self, host: str) -> None:
        p = self._proc
        if p is not None and p.poll() is None:
            return
        now = time.monotonic()
        if now < self._next_try:
            return
        try:
            self._proc = subprocess.Popen(self.command(host), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True, errors="replace")
        except OSError as e:
            self._failed(host, str(e))
            return
        threading.Thread(target=self._read, args=(self._proc, host), name="sysload-ssh", daemon=True).start()

    def _failed(self, host: str, why: str) -> None:
        with self._lock:
            if self._where != host:
                return
            self._error = why or "ssh ended"
            self._next_try = time.monotonic() + BACKOFF_S[min(self._tries, len(BACKOFF_S) - 1)]
            self._tries += 1

    def _read(self, p: subprocess.Popen, host: str) -> None:
        buf: Optional[List[str]] = None
        assert p.stdout is not None and p.stderr is not None
        for line in p.stdout:
            line = line.rstrip("\n")
            if line == "@":
                buf = []
            elif line == "." and buf is not None:
                if self._proc is p:
                    self.feed(parse_round(buf))
                buf = None
            elif buf is not None and len(buf) < 5000:
                buf.append(line)
        err = ""
        try:
            p.wait(timeout=2)
            err = p.stderr.read(400).strip()
        except Exception:
            pass
        if self._proc is p:  # not closed on purpose (backend switch, idle, shutdown)
            self._failed(host, err.splitlines()[-1] if err else "ssh exited with code %s" % p.returncode)
