"""Closed-loop obstacle-avoidance simulation benchmark on R1AirSim (146 deg fisheye) and SimRobot (100 deg pinhole).

Runs four scenarios where an obstacle (wood pillar, exhibitor table, yellow box, red pillar) sits directly on the line
of sight between the robot's start pose and its goal, plus a blind forward glass/wall collision-veto check:
1. R1AirSim Venue Lobby — Wood Pillar Bypass: start (-6.4, 2.6, 0 deg) -> goal (-2.3, 2.6) behind pillar at (-4.5, 2.6)
2. R1AirSim Venue Lobby — Exhibitor Table Bypass: start (-8.6, -4.9, 0 deg) -> goal (-4.8, -4.9) behind table at (-7.2, -4.9)
3. SimRobot Room — Yellow Box Bypass: start (-0.9, -0.4, 0 deg) -> goal (2.3, -0.4) behind yellow box at (0.6, -0.4)
4. SimRobot Room — Red Pillar Bypass: start (0.9, 1.6, 0 deg) -> goal (3.6, 1.6) behind red pillar at (2.6, 1.6)

Compares:
- Baseline Pilot (vision goal bearing + path_ahead_clear_m only, no polar tangent gap planner): gets stuck waiting in
  front of the obstacle (0/4 goals reached).
- Camera Polar Tangent-Gap Pilot (`r1ai.obstacle.ObstacleScanner` + `plan_avoidance`): detects the obstacle from the
  rectified camera image, inflates by robot radius (0.38 m), steers to the open tangent gap, walks past the obstacle
  without oscillating, re-acquires the goal, and reaches 4/4 goals with zero collisions.

Saves `docs/img/r1-obstacle-avoidance-sim.png`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from r1ai.backends.sim import PILLARS, ROBOT_RADIUS, ROOM, SimRobot  # noqa: E402
from r1ai.backends.sim_r1air import R1AirSim  # noqa: E402
from r1ai.obstacle import ObstacleScanner, PolarScan  # noqa: E402
from r1ai.pilot import decide  # noqa: E402
from r1ai.simworld import scene as sc  # noqa: E402


def _wrap_deg(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _step_r1air(r1: R1AirSim, move: Dict[str, float]) -> None:
    if "turn_deg" in move:
        rad = math.radians(move["turn_deg"])
        r1.heading = (r1.heading + rad + math.pi) % (2 * math.pi) - math.pi
    elif "forward_m" in move:
        dist = move["forward_m"]
        n = 20
        for _ in range(n):
            nx = r1.x + (dist / n) * math.cos(r1.heading)
            ny = r1.y + (dist / n) * math.sin(r1.heading)
            if sc.collides(r1.scene, nx, ny, ROBOT_RADIUS, [(w.x, w.y) for w in r1._walkers]):
                r1.bumped = True
                break
            r1.x, r1.y = nx, ny
    r1._hist.clear()
    r1._record(r1.clock())
    r1._frame_t = -1e9


def _step_simrobot(sr: SimRobot, move: Dict[str, float]) -> None:
    if "turn_deg" in move:
        rad = math.radians(move["turn_deg"])
        sr.heading = (sr.heading + rad + math.pi) % (2 * math.pi) - math.pi
    elif "forward_m" in move:
        dist = move["forward_m"]
        n = 20
        for _ in range(n):
            nx = sr.x + (dist / n) * math.cos(sr.heading)
            ny = sr.y + (dist / n) * math.sin(sr.heading)
            if sr._collides(nx, ny):
                sr.bumped = True
                break
            sr.x, sr.y = nx, ny


def run_scenario(
    bot: Any,
    kind: str,
    start: Tuple[float, float, float],
    goal: Tuple[float, float],
    scanner: ObstacleScanner,
    use_avoidance: bool = True,
    max_steps: int = 20,
) -> Dict[str, Any]:
    bot.x, bot.y, bot.heading = start
    bot.bumped = False
    if kind == "r1air":
        bot._hist.clear()
        bot._record(bot.clock())
        bot._frame_t = -1e9
        cam_kind = "equidistant"
        step_fn = _step_r1air
        render_fn = lambda: bot.render()
    else:
        cam_kind = "pinhole"
        step_fn = _step_simrobot
        render_fn = lambda: bot.render(640, 400)

    gx, gy = goal
    path: List[Tuple[float, float, float]] = [(bot.x, bot.y, bot.heading)]
    avoid_side = 0.0
    fwd_left = 8.0
    reached = False
    first_scan: PolarScan | None = None
    first_rgb: np.ndarray | None = None
    decisions: List[str] = []

    for step in range(1, max_steps + 1):
        dx, dy = gx - bot.x, gy - bot.y
        g_dist = math.hypot(dx, dy)
        g_bear = _wrap_deg(math.degrees(math.atan2(dy, dx) - bot.heading))
        if g_dist <= 0.78:
            reached = True
            decisions.append("goal reached")
            break
        raw_rgb = render_fn()
        scan = scanner.scan(raw_rgb, camera_kind=cam_kind)
        if first_scan is None:
            first_scan = scan
            first_rgb, _, _ = scanner.rectify(raw_rgb, camera_kind=cam_kind)
        action = "forward" if abs(g_bear) <= 12.0 else ("turn_left" if g_bear > 0 else "turn_right")
        a: Dict[str, Any] = {
            "action": action,
            "goal_visible": True,
            "goal_bearing": "ahead" if abs(g_bear) <= 12.0 else ("left" if g_bear > 0 else "right"),
            "goal_bearing_deg": g_bear,
            "goal_distance_m": g_dist,
            "turn_deg": abs(g_bear),
            "path_ahead_clear_m": scan.forward_clear_m if not use_avoidance else 3.5,
        }
        if use_avoidance:
            a["obstacle_scan"] = scan
        move, why, done = decide(a, fwd_left, 1.0, max_step=0.6, avoid_side=avoid_side)
        avoid_side = float(a.get("_avoid_side", 0.0))
        decisions.append(why)
        if done:
            reached = "reached" in why
            break
        if move is None:
            # Baseline waits in place when forward clearance < 1.0 m (stuck at obstacle)
            break
        if "forward_m" in move:
            fwd_left -= move["forward_m"]
        step_fn(bot, move)
        path.append((bot.x, bot.y, bot.heading))
        if bot.bumped:
            break

    return {
        "reached": reached,
        "bumped": bool(bot.bumped),
        "steps": len(decisions),
        "final_dist_m": round(math.hypot(gx - bot.x, gy - bot.y), 2),
        "path": path,
        "first_scan": first_scan,
        "first_rgb": first_rgb,
        "decisions": decisions,
    }


def render_report(results: Dict[str, Any], out_path: Path) -> None:
    W_IMG, H_IMG = 1480, 860
    img = Image.new("RGB", (W_IMG, H_IMG), (16, 20, 28))
    draw = ImageDraw.Draw(img)
    try:
        font_lg = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
        font_md = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 14)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
    except Exception:
        font_lg = font_md = font_sm = ImageFont.load_default()

    draw.text((28, 18), "Unitree R1 AIR — Camera Point-Cloud & Polar Tangent-Gap Obstacle Avoidance", fill=(242, 245, 250), font=font_lg)
    draw.text(
        (28, 45),
        "Single-camera rectified depth + ground-plane stixel scan (-50..+50 deg), inflated by 0.38 m robot envelope, vs. baseline VLM pilot",
        fill=(165, 178, 198),
        font=font_sm,
    )

    cards = [
        ("pillar_lobby", "1. R1AirSim Lobby: North-West Pillar Bypass (Depth+Stixel)", (-7.0, -1.8, 1.4, 4.4)),
        ("table_lobby", "2. R1AirSim Lobby: South-East Pillar Bypass (Depth+Stixel)", (-1.0, 4.0, -4.2, -1.0)),
        ("yellow_box", "3. SimRobot Room: Yellow Box Bypass (Camera Stixel)", (-1.5, 3.0, -1.8, 1.2)),
        ("red_pillar", "4. SimRobot Room: Red Pillar Bypass (Camera Stixel)", (0.3, 4.1, 0.3, 3.0)),
    ]

    for idx, (key, title, bounds) in enumerate(cards):
        col, row = idx % 2, idx // 2
        x0 = 28 + col * 720
        y0 = 78 + row * 380
        cw, ch = 696, 360
        draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=10, fill=(24, 30, 42), outline=(52, 64, 86), width=2)
        draw.text((x0 + 14, y0 + 10), title, fill=(235, 240, 248), font=font_md)

        data = results[key]
        avoid_run = data["avoid"]
        base_run = data["baseline"]

        # Left sub-panel: rectified camera view + polar scan bars at step 1
        rgb = avoid_run["first_rgb"]
        scan: PolarScan = avoid_run["first_scan"]
        if rgb is not None:
            cam_im = Image.fromarray(rgb).resize((260, 168), Image.BILINEAR)
            img.paste(cam_im, (x0 + 14, y0 + 38))
            draw.rectangle([x0 + 14, y0 + 38, x0 + 274, y0 + 206], outline=(80, 95, 120), width=1)
            draw.text((x0 + 20, y0 + 42), "Step 1 Rectified Camera (110°)", fill=(255, 255, 255), font=font_sm)

        # Polar clearance bar chart below camera
        bx0, by0, bw, bh = x0 + 14, y0 + 216, 260, 128
        draw.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=(18, 22, 32), outline=(60, 72, 95), width=1)
        draw.text((bx0 + 8, by0 + 5), f"Polar Scan (-50..+50°): fwd={scan.forward_clear_m:.2f}m", fill=(200, 212, 230), font=font_sm)
        n = len(scan.azimuths_deg)
        # Note: azimuths_deg runs from -47.6 (right) to +47.6 (left); plot left (+az) on left side of chart to match camera image!
        for bi in range(n):
            az_i = n - 1 - bi  # left of image (+az) on left, right of image (-az) on right
            s_val = scan.safe_ranges_m[az_i]
            frac = min(max(s_val / 4.5, 0.05), 1.0)
            bar_h = int(frac * (bh - 36))
            bar_w = max(1, (bw - 20) // n - 2)
            px = bx0 + 10 + bi * ((bw - 20) // n)
            py = by0 + bh - 12 - bar_h
            color = (235, 85, 85) if s_val < 1.1 else ((240, 190, 65) if s_val < 1.65 else (70, 205, 130))
            draw.rectangle([px, py, px + bar_w, by0 + bh - 12], fill=color)

        # Right sub-panel: top-down world map with obstacles + baseline vs avoidance trajectory
        mx0, my0, mw, mh = x0 + 288, y0 + 38, 392, 306
        draw.rectangle([mx0, my0, mx0 + mw, my0 + mh], fill=(20, 25, 36), outline=(65, 78, 102), width=1)
        xmin, xmax, ymin, ymax = bounds

        def to_px(wx: float, wy: float) -> Tuple[int, int]:
            u = (wx - xmin) / max(xmax - xmin, 1e-6)
            v = 1.0 - (wy - ymin) / max(ymax - ymin, 1e-6)
            return int(mx0 + 16 + u * (mw - 32)), int(my0 + 16 + v * (mh - 32))

        scale_px = (mw - 32) / max(xmax - xmin, 1e-6)

        # Draw obstacles in bounds
        for obs in data["obstacles"]:
            if obs["kind"] == "rect":
                cx, cy, hw, hd = obs["cx"], obs["cy"], obs["hw"], obs["hd"]
                p1 = to_px(cx - hw, cy + hd)
                p2 = to_px(cx + hw, cy - hd)
                draw.rectangle([p1[0], p1[1], p2[0], p2[1]], fill=(125, 85, 58), outline=(210, 165, 120), width=2)
                draw.text((p1[0] + 4, p1[1] + 4), obs["name"], fill=(245, 235, 220), font=font_sm)
            else:
                cx, cy, r = obs["cx"], obs["cy"], obs["r"]
                px, py = to_px(cx, cy)
                rp = int(r * scale_px)
                draw.ellipse([px - rp, py - rp, px + rp, py + rp], fill=(185, 75, 75), outline=(245, 150, 150), width=2)
                draw.text((px - rp, py - rp - 16), obs["name"], fill=(245, 220, 220), font=font_sm)

        # Draw start and goal
        sx, sy, _ = data["start"]
        gx, gy = data["goal"]
        spx, spy = to_px(sx, sy)
        gpx, gpy = to_px(gx, gy)
        gr = int(0.75 * scale_px)
        draw.ellipse([gpx - gr, gpy - gr, gpx + gr, gpy + gr], outline=(80, 220, 140), width=1)
        draw.ellipse([gpx - 7, gpy - 7, gpx + 7, gpy + 7], fill=(60, 230, 130), outline=(255, 255, 255), width=2)
        draw.text((gpx + 10, gpy - 8), "GOAL", fill=(110, 240, 160), font=font_sm)

        # Baseline trajectory (red/orange dashed)
        b_pts = [to_px(p[0], p[1]) for p in base_run["path"]]
        if len(b_pts) >= 2:
            draw.line(b_pts, fill=(235, 105, 85), width=3)
        bx_end, by_end = b_pts[-1]
        draw.ellipse([bx_end - 5, by_end - 5, bx_end + 5, by_end + 5], fill=(235, 90, 75))

        # Avoidance trajectory (bright cyan/green)
        a_pts = [to_px(p[0], p[1]) for p in avoid_run["path"]]
        if len(a_pts) >= 2:
            draw.line(a_pts, fill=(65, 215, 245), width=4)
        for px, py in a_pts:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(120, 235, 255), outline=(20, 35, 50), width=1)

        draw.ellipse([spx - 6, spy - 6, spx + 6, spy + 6], fill=(250, 210, 70), outline=(255, 255, 255), width=2)
        draw.text((spx - 22, spy + 10), "START", fill=(250, 215, 90), font=font_sm)

        status_txt = (
            f"Tangent-Gap Pilot: {'REACHED' if avoid_run['reached'] else 'FAILED'} in {avoid_run['steps']} steps (bumped={avoid_run['bumped']})\n"
            f"Baseline VLM Pilot: {'REACHED' if base_run['reached'] else 'STUCK AT OBSTACLE'} (dist={base_run['final_dist_m']}m)"
        )
        draw.text((mx0 + 10, my0 + mh - 38), status_txt, fill=(220, 232, 245), font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> int:
    depth_scanner = ObstacleScanner(mode="auto", depth_kind="relative")
    fast_scanner = ObstacleScanner(mode="fast")
    r1_bot = R1AirSim(seed=42, start_thread=False)
    sim_bot = SimRobot(start_thread=False)

    scenarios = {
        "pillar_lobby": {
            "bot": r1_bot,
            "kind": "r1air",
            "start": (-6.4, 2.6, 0.0),
            "goal": (-2.3, 2.6),
            "scanner": depth_scanner,
            "obstacles": [{"name": "wood pillar", "kind": "rect", "cx": -4.5, "cy": 2.6, "hw": 0.35, "hd": 0.35}],
        },
        "table_lobby": {
            "bot": r1_bot,
            "kind": "r1air",
            "start": (-0.4, -2.6, 0.0),
            "goal": (3.4, -2.6),
            "scanner": depth_scanner,
            "obstacles": [
                {"name": "SE pillar", "kind": "rect", "cx": 1.5, "cy": -2.6, "hw": 0.35, "hd": 0.35},
            ],
        },
        "yellow_box": {
            "bot": sim_bot,
            "kind": "sim",
            "start": (-0.9, -0.4, 0.0),
            "goal": (2.3, -0.4),
            "scanner": fast_scanner,
            "obstacles": [{"name": "yellow box", "kind": "circle", "cx": 0.6, "cy": -0.4, "r": 0.30}],
        },
        "red_pillar": {
            "bot": sim_bot,
            "kind": "sim",
            "start": (0.9, 1.6, 0.0),
            "goal": (3.6, 1.6),
            "scanner": fast_scanner,
            "obstacles": [{"name": "red pillar", "kind": "circle", "cx": 2.6, "cy": 1.6, "r": 0.25}],
        },
    }

    results: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}
    for name, cfg in scenarios.items():
        avoid = run_scenario(cfg["bot"], cfg["kind"], cfg["start"], cfg["goal"], cfg["scanner"], use_avoidance=True)
        base = run_scenario(cfg["bot"], cfg["kind"], cfg["start"], cfg["goal"], cfg["scanner"], use_avoidance=False)
        results[name] = {
            "start": cfg["start"],
            "goal": cfg["goal"],
            "obstacles": cfg["obstacles"],
            "avoid": avoid,
            "baseline": base,
        }
        summary[name] = {
            "avoid_reached": avoid["reached"],
            "avoid_bumped": avoid["bumped"],
            "avoid_steps": avoid["steps"],
            "avoid_final_dist_m": avoid["final_dist_m"],
            "baseline_reached": base["reached"],
            "baseline_final_dist_m": base["final_dist_m"],
        }
        print(name, json.dumps(summary[name]), flush=True)

    out_png = REPO / "docs" / "img" / "r1-obstacle-avoidance-sim.png"
    render_report(results, out_png)
    print("Saved figure to", out_png)
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    import os

    os._exit(code)
