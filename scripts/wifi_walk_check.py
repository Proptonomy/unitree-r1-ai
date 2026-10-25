#!/usr/bin/env python3
"""Guided first check of the Wi-Fi robot before the AI pilot drives it: no AI, one step at a time.

Start the bridge first (scripts/robot.sh start), stand next to the robot with the Unitree remote in hand,
then run:   scripts/robot.sh walk-check      (or: .venv/bin/python scripts/wifi_walk_check.py)

Each step says what it will do and waits for Enter (s = skip, q = quit). It measures what the code still
guesses at:
  readings  what the robot reports about itself (motion estimate, obstacle ranges)
  obstacle  do those obstacle ranges see a person at 2 m and 1 m?
  walk      one 0.5 m command, then three back to back the way the pilot sends a long step; tape-measure both
  turn      90 deg left and back, against the IMU
  stop      STOP in the middle of a walk: how long until the robot stands still
  video     how old the camera picture is when the AI gets it (point the camera at this laptop's screen)
Everything is saved to ~/.r1ai/robot-checks/<time>/ (report.json, frames): send that folder back.
"""
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BRIDGE = os.environ.get("R1AI_BRIDGE_URL", "http://127.0.0.1:8765").rstrip("/")
TOKEN = os.environ.get("R1AI_TOKEN")
OUT = Path.home() / ".r1ai" / "robot-checks" / time.strftime("%Y%m%d-%H%M%S")
SPORT_KEYS = ("position", "velocity", "yaw_speed", "range_obstacle")


def call(path, body=None, timeout=5.0):
    req = urllib.request.Request(BRIDGE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json", **({"X-R1-Token": TOKEN} if TOKEN else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if r.headers.get("content-type", "").startswith("application/json") else raw)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, None


class Recorder:
    """/api/state at ~10 Hz in the background, with the laptop's clock, so every step can be read back."""

    def __init__(self):
        self.samples, self._stop = [], threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop.is_set():
            t = time.time()
            try:
                code, st = call("/api/state", timeout=2.0)
                if code == 200:
                    robot = st.get("robot", st)
                    sport = robot.get("sport") or {}
                    self.samples.append({"t": round(t, 3), "rpy": robot.get("rpy"), "battery": (robot.get("battery") or {}).get("percent"),
                                         **{k: sport[k] for k in SPORT_KEYS if k in sport}})
            except Exception:
                pass
            self._stop.wait(max(0.0, 0.1 - (time.time() - t)))

    def since(self, t0):
        return [s for s in self.samples if s["t"] >= t0]

    def close(self):
        self._stop.set()


def ask(prompt):
    a = input(prompt + "  [Enter = go, s = skip, q = quit] ").strip().lower()
    if a == "q":
        raise KeyboardInterrupt
    return a != "s"


def number(prompt):
    a = input(prompt + " (blank = skip): ").strip().replace(",", ".")
    try:
        return float(a)
    except ValueError:
        return None


def move(**kw):
    code, d = call("/api/move", kw)
    if code != 200:
        print("  the bridge refused: %s %s" % (code, (d or {}).get("detail") if isinstance(d, dict) else d))
        return None
    return d


def delta(samples, key):
    """Change in a vector reading (e.g. the robot's position estimate) over the samples, or None."""
    vals = [s[key] for s in samples if isinstance(s.get(key), list) and s[key]]
    if len(vals) < 2:
        return None
    a, b = vals[0], vals[-1]
    return [round(y - x, 3) for x, y in zip(a, b)]


def yaw_deg(samples):
    vals = [s["rpy"][2] for s in samples if s.get("rpy")]
    if len(vals) < 2:
        return None
    d = (vals[-1] - vals[0] + 3.14159265) % 6.2831853 - 3.14159265
    return round(d * 57.29578, 1)


def wait_still(rec, t0, timeout=6.0):
    """Seconds from t0 until the robot's own speed estimate reads about zero, or None if it reports none."""
    end = t0 + timeout
    while time.time() < end:
        time.sleep(0.1)
        vel = [s for s in rec.since(t0) if isinstance(s.get("velocity"), list)]
        if not vel:
            continue
        moving = [s for s in vel if (s["velocity"][0] ** 2 + s["velocity"][1] ** 2) ** 0.5 > 0.05]
        if moving and vel[-1]["t"] - moving[-1]["t"] > 0.5:
            return round(moving[-1]["t"] - t0, 2)
    return None


def walk_parts(n, part_m=0.5, stopped=None):
    """n forward commands back to back, as the pilot sends a long step: the next goes out as the last one ends.
    Once `stopped` is set no further part is sent (a STOP must not be followed by the rest of the walk)."""
    stopped = stopped or threading.Event()
    for _ in range(n):
        if stopped.is_set():
            return False
        d = move(forward_m=part_m)
        if d is None:
            return False
        if stopped.wait(d.get("duration", 0.0)):
            return False
    return True


CLOCK_HTML = """<!doctype html><meta charset=utf-8><title>r1ai clock</title>
<style>body{margin:0;background:#000;color:#fff;font:bold 22vw/100vh ui-monospace,Menlo,monospace;text-align:center}</style>
<div id=c></div><script>
const c=document.getElementById('c');
(function f(){const t=Date.now()%100000;c.textContent=(t/1000).toFixed(2);requestAnimationFrame(f)})();
</script>"""


def main():
    code, st = call("/api/state")
    if code != 200:
        sys.exit("no bridge at %s (start it with scripts/robot.sh start): %s" % (BRIDGE, code))
    robot = st.get("robot", st)
    if robot.get("backend") != "webrtc":
        print("note: this bridge runs the %s backend, not the Wi-Fi robot" % robot.get("backend"))
    if call("/api/pilot")[1].get("running"):
        sys.exit("the AI pilot is driving; stop it first")
    if not robot.get("connected") or robot.get("mode") != "locomotion":
        sys.exit("the robot must be connected and walking-ready (mode locomotion), it is: connected=%s mode=%s"
                 % (robot.get("connected"), robot.get("mode")))
    OUT.mkdir(parents=True, exist_ok=True)
    print(__doc__.split("\n\n")[1])
    print("Remote in hand, 3 m of free floor in front of the robot. Results go to %s\n" % OUT)
    rec = Recorder()
    report = {"bridge": BRIDGE, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "battery": (robot.get("battery") or {}).get("percent"), "steps": {}}

    def save():
        report["samples"] = rec.samples
        (OUT / "report.json").write_text(json.dumps(report, indent=1))

    try:
        # -- readings ---------------------------------------------------------------
        sport = robot.get("sport") or {}
        print("== readings ==")
        print("  sport fields the robot sends: %s" % (", ".join(sorted(sport)) or "none"))
        for k in SPORT_KEYS:
            print("  %-15s %s" % (k, sport.get(k, "(not sent)")))
        report["steps"]["readings"] = {"state": robot}

        # -- obstacle -------------------------------------------------------------
        if ask("\n== obstacle ==\nDo the robot's obstacle ranges see a person? Nothing will move. Clear the floor in front first."):
            out = {}
            for label in ("nothing in front", "person 2 m in front", "person 1 m in front"):
                input("  %s, then Enter" % label)
                t0 = time.time()
                time.sleep(1.5)
                vals = [s["range_obstacle"] for s in rec.since(t0) if isinstance(s.get("range_obstacle"), list)]
                med = [round(statistics.median(v), 2) for v in zip(*vals)] if vals else None
                out[label] = med
                print("    range_obstacle: %s" % (med if med else "(not sent)"))
            report["steps"]["obstacle"] = out
            save()

        # -- walk -----------------------------------------------------------------
        if ask("\n== walk ==\nOne 0.5 m forward command. Mark where the feet are now."):
            t0 = time.time()
            if walk_parts(1):
                time.sleep(1.5)
                s = rec.since(t0)
                cm = number("  tape: how far did it walk, in cm")
                report["steps"]["walk_one"] = {"asked_m": 0.5, "tape_cm": cm, "own_estimate": delta(s, "position"), "yaw_deg": yaw_deg(s)}
                print("    robot's own estimate: %s" % (delta(s, "position") or "(no position sent)"))
                save()
        if ask("\nThree 0.5 m commands back to back (one 1.5 m pilot step). Mark the feet again."):
            t0 = time.time()
            if walk_parts(3):
                time.sleep(1.5)
                s = rec.since(t0)
                cm = number("  tape: how far did it walk, in cm")
                report["steps"]["walk_three"] = {"asked_m": 1.5, "tape_cm": cm, "own_estimate": delta(s, "position"), "yaw_deg": yaw_deg(s),
                                                 "seconds": round(s[-1]["t"] - t0, 1) if s else None}
                print("    robot's own estimate: %s, drifted %s deg" % (delta(s, "position") or "(no position sent)", yaw_deg(s)))
                save()

        # -- turn -----------------------------------------------------------------
        if ask("\n== turn ==\nTurn 90 deg left, then 90 deg right back."):
            out = {}
            for deg in (90, -90):
                t0 = time.time()
                parts = [45.0 if deg > 0 else -45.0] * 2  # the bridge caps one command, so two halves
                for p in parts:
                    d = move(turn_deg=p)
                    if d is None:
                        break
                    time.sleep(d.get("duration", 0.0))
                time.sleep(1.5)
                got = yaw_deg(rec.since(t0))
                out[str(deg)] = got
                print("    asked %+d deg, IMU says %s" % (deg, got))
            report["steps"]["turn"] = out
            save()

        # -- stop -----------------------------------------------------------------
        if ask("\n== stop ==\nWalk forward (up to 1.5 m) and press STOP after 1 s. Watch when it stands still."):
            t_walk = time.time()
            stopped = threading.Event()
            th = threading.Thread(target=walk_parts, args=(3, 0.5, stopped), daemon=True)
            th.start()
            time.sleep(1.0)
            t0 = time.time()
            stopped.set()
            code, _ = call("/api/stop", {})
            answered = round(time.time() - t0, 3)
            still = wait_still(rec, t0)
            th.join(timeout=6)
            s = rec.since(t_walk)
            report["steps"]["stop"] = {"stop_answered_s": answered, "still_after_s": still, "walked_estimate": delta(s, "position"),
                                       "by_eye_s": number("  by eye: seconds from STOP until it stood still")}
            print("    STOP answered in %.3f s; the robot's own speed read zero after %s s" % (answered, still if still is not None else "(no velocity sent)"))
            save()

        # -- video ----------------------------------------------------------------
        if ask("\n== video ==\nA big clock opens on this laptop. Point the robot's camera at the screen (about 1 m away)."):
            page = OUT / "clock.html"
            page.write_text(CLOCK_HTML)
            subprocess.run(["open", str(page)], check=False)
            input("  clock on screen and in view of the camera? Enter")
            frames = []
            for _ in range(6):
                t = time.time()
                code, jpg = call("/api/frame.jpg")
                if code == 200 and isinstance(jpg, bytes):
                    name = "frame-%d.jpg" % round(t * 1000)
                    (OUT / name).write_bytes(jpg)
                    frames.append({"file": name, "asked_at_clock": round((t * 1000 % 100000) / 1000, 2)})
                time.sleep(0.7)
            report["steps"]["video"] = {"frames": frames, "how": "video delay = asked_at_clock minus the clock shown in the frame"}
            print("    saved %d frames; compare each file's asked_at_clock with the clock in the picture" % len(frames))
            save()

        print("\n== by hand (optional) ==\nLost connection: start a walk in the viewer, then carry the laptop out of Wi-Fi range or close its lid."
              "\nThe robot should stop within a second or two. Keep the remote ready.")
    except KeyboardInterrupt:
        call("/api/stop", {})
        print("\nstopped")
    finally:
        rec.close()
        if OUT.exists():
            save()
            print("\nsaved: %s" % (OUT / "report.json"))


if __name__ == "__main__":
    main()
