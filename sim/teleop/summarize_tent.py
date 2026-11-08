"""What separates flat put-ons that pass from those that stall: early signals over batch directories (cfgs.json + <i>.jsonl)."""
import json
import sys

import numpy as np

rows = []
for d in sys.argv[1:]:
    cfgs = json.load(open(f"{d}/cfgs.json"))
    for i, c in enumerate(cfgs):
        p = c["params"]
        if p.get("tent_flat"):
            continue
        sm = r = None
        try:
            for ln in open(f"{d}/{i}.jsonl", errors="replace"):
                if '"type":"summary"' in ln:
                    sm = json.loads(ln)
                elif '"type":"rating"' in ln:
                    r = json.loads(ln)
        except FileNotFoundError:
            continue
        if not sm:
            continue
        ev = sm["events"]
        draw = next((e for e in ev if e["event"] == "randomized"), {})
        tp = [e for e in ev if e["event"] == "tent phase"]
        fed = [e for e in ev if e["event"] == "tent fed"]
        pin = next((e for e in ev if e["event"] == "pinch"), {})
        crouched = next((e for e in tp if e["phase"] == "crouched"), None)
        pinched = next((e for e in tp if e["phase"] == "mouth pinched"), None)
        crouch = next((e for e in ev if e["event"] == "crouched"), {})
        row = {"pass": float(bool(r and r.get("pass"))), "turn": float(p.get("case_turn", 1)), "steer": float(p.get("tent_steer", 0))}
        for k in ("pillow_dx", "pillow_yaw_deg", "robot_dx", "robot_dy", "case_friction_x", "pillow_friction_x", "pillow_mass_x", "case_size_d", "arm_gain_x"):
            row[k] = draw.get(k, np.nan)
        row["pinch_pts"] = pin.get("vertices", 0)
        row["pinch_near"] = pin.get("nearest_m", np.nan)
        row["edge_m"] = crouch.get("edge_m", np.nan)
        if crouched and pinched:
            row["shove_x"] = pinched["pillow"][0] - crouched["pillow"][0]
            row["pillow_x_pinched"] = pinched["pillow"][0]
            row["shove_y"] = pinched["pillow"][1] - crouched["pillow"][1]
            row["mouth_x0"] = crouched.get("case", {}).get("mouth", [np.nan])[0]
            row["gap0"] = pinched["pillow"][0] - row["mouth_x0"]
        if fed:
            row["gap1"] = fed[0]["pillow"][0] - fed[0]["mouth"][0]
            row["cover3"] = fed[min(2, len(fed) - 1)]["cover"]
            row["case_hand_x"] = fed[0]["case_hand"][0]
            row["hand_mouth_y"] = fed[0]["mouth"][1] - fed[0]["case_hand"][1]
            row["mouth_dy3"] = fed[min(2, len(fed) - 1)]["mouth"][1] - fed[0]["mouth"][1]
        ph = [e for e in tp if e["phase"] == "pillow hand down"]
        for k, e in enumerate(ph[:3]):
            row[f"hand_err{k+1}"] = float(np.hypot(e["hand"][0] - e["target"][0], e["hand"][1] - e["target"][1]))
        if len(fed) >= 3:
            row["dy1"] = fed[1]["pillow"][1] - fed[0]["pillow"][1]
            row["dy2"] = fed[2]["pillow"][1] - fed[1]["pillow"][1]
            base = next((e["base"] for e in ev if e["event"] == "posture" and e["height"] < 0.6), [np.nan, np.nan])
            row["base_to_pillow_y"] = pinched["pillow"][1] - base[1] if pinched else np.nan
            row["base_to_mouth_y"] = fed[0]["mouth"][1] - base[1]
            row["mouth_slide3"] = fed[2]["mouth"][1] - fed[0]["mouth"][1]
            row["hand_mouth_y3"] = fed[2]["case_hand"][1] - fed[2]["mouth"][1]
        rows.append(row)
print(len(rows), "runs,", int(sum(r["pass"] for r in rows)), "pass")
keys = sorted({k for r in rows for k in r} - {"pass"})
y = np.array([r["pass"] for r in rows])
res = []
for k in keys:
    x = np.array([r.get(k, np.nan) for r in rows], dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 8 or np.std(x[ok]) == 0:
        continue
    res.append((np.corrcoef(x[ok], y[ok])[0, 1], k, x[ok & (y == 1)].mean(), x[ok & (y == 0)].mean()))
for c, k, a, b in sorted(res, key=lambda t: -abs(t[0])):
    print(f"{k:20s} r={c:+.2f}  pass mean {a:+.3f}   fail mean {b:+.3f}")
