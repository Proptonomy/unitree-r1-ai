"""Careful autonomous walking: look, ask the vision model, then take one small, rule-checked step.

    python scripts/autowalk.py [--steps 12] [--max-forward 2.0] [--bridge http://127.0.0.1:8765]

The vision model only advises. Fixed rules decide, and the model cannot override them:
- a fresh look before every move;
- a person within PERSON_STOP_M: no walking (turn away or wait);
- forward only when at least FORWARD_CLEAR_M looks clear, and then STEP_M at a time;
- never backwards (the camera only looks forward); "back_up" becomes a turn;
- stop at the step budget, the forward budget, the first refused command, a lost connection, a tilt, or
  two failed looks in a row.
Every step's camera frame and decision is saved, so a run can be reviewed afterwards.
Run it only with the remote in hand (L2+B = emergency stop) and space around the robot.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

PERSON_STOP_M = 1.5
FORWARD_CLEAR_M = 1.0
STEP_M = 0.3
TURN_DEG = 35


class Bridge:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")

    def get(self, path: str):
        return json.load(urllib.request.urlopen(self.url + path, timeout=5))

    def post(self, path: str, body=None, timeout: float = 10):
        req = urllib.request.Request(
            self.url + path, data=json.dumps(body or {}).encode(), headers={"content-type": "application/json"}, method="POST"
        )
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as e:
            return {"refused": e.code, "detail": json.load(e).get("detail")}

    def frame(self, path: Path) -> None:
        path.write_bytes(urllib.request.urlopen(self.url + "/api/frame.jpg?width=800", timeout=5).read())

    def ready(self) -> bool:
        for _ in range(10):
            s = self.get("/api/state")
            r = s["robot"]
            if r.get("connected") and r.get("mode") == "locomotion" and not s["fallen"]:
                return True
            time.sleep(0.3)
        return False


def decide(a: dict, forward_left: float) -> tuple:
    """(move dict or None, why). Rules first; the model's suggestion only picks among safe options."""
    near = a.get("nearest_person_m")
    clear = a.get("path_ahead_clear_m") or 0.0
    hint = a.get("suggested_action", "wait")
    turn = -TURN_DEG if hint == "turn_right" else TURN_DEG
    if near is not None and near < PERSON_STOP_M:
        if hint in ("turn_left", "turn_right"):
            return {"turn_deg": turn}, "person at %.1f m: turning away, not walking" % near
        return None, "person at %.1f m: waiting" % near
    if hint == "forward_small":
        if clear >= FORWARD_CLEAR_M and forward_left >= STEP_M:
            return {"forward_m": STEP_M}, "%.1f m clear ahead: one step" % clear
        if forward_left < STEP_M:
            return None, "forward budget used up"
        return {"turn_deg": TURN_DEG}, "model said forward but only %.1f m clear: turning instead" % clear
    if hint in ("turn_left", "turn_right"):
        return {"turn_deg": turn}, "model suggests %s" % hint.replace("_", " ")
    if hint == "back_up":
        return {"turn_deg": TURN_DEG}, "model said back up; never walking backwards blind, turning instead"
    return None, "model suggests %s" % hint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bridge", default="http://127.0.0.1:8765")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--max-forward", type=float, default=2.0)
    p.add_argument("--log-dir", default="autowalk-runs")
    args = p.parse_args()
    br = Bridge(args.bridge)
    run_dir = Path(args.log_dir) / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "log.jsonl", "w")

    forward_left = args.max_forward
    failed_looks = 0
    try:
        for step in range(1, args.steps + 1):
            if not br.ready():
                print("stop: robot not ready (connection, mode or tilt)")
                break
            res = br.post("/api/analyze?mode=manual", timeout=45)
            a = (res.get("result") or {}).get("analysis")
            if res.get("error") or not a or res.get("skipped"):
                failed_looks += 1
                print("step %d: look failed (%s)" % (step, res.get("error") or "no result"))
                if failed_looks >= 2:
                    print("stop: two failed looks in a row")
                    break
                continue
            failed_looks = 0
            br.frame(run_dir / ("step%02d.jpg" % step))
            move, why = decide(a, forward_left)
            print("step %2d: %s | people %s, nearest %s m, clear %s m -> %s" % (
                step, a.get("summary", "")[:70], a.get("people_count"), a.get("nearest_person_m"),
                a.get("path_ahead_clear_m"), why))
            entry = {"step": step, "analysis": a, "decision": why, "move": move}
            if move is None:
                time.sleep(2.0)
            else:
                r = br.post("/api/move", move)
                entry["result"] = r
                if "refused" in r:
                    print("stop: bridge refused the move: %s" % r.get("detail"))
                    log.write(json.dumps(entry) + "\n")
                    break
                forward_left -= move.get("forward_m", 0.0)
                time.sleep(r.get("duration", 0) + 1.2)  # let it finish and settle before the next look
            log.write(json.dumps(entry) + "\n")
            log.flush()
        else:
            print("done: step budget used")
    finally:
        br.post("/api/stop")
        log.close()
        print("walked forward %.1f m in total; frames and decisions in %s" % (args.max_forward - forward_left, run_dir))


if __name__ == "__main__":
    main()
