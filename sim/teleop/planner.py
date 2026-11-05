"""System 2: a vision-language planner over learned skills (docs/autonomy-plan.md, milestone 2).

Every CHECK_S seconds it looks through the robot's head camera (a larger render of demo_rec's camera) and reads a
summary of the hand telemetry, and a vision-language model answers in JSON: what it sees, whether the task is done,
and which skill to run next (or to keep the current one). The chosen skill is a learned visuomotor policy
(policy_bc.Runner) that drives the hands until the next check. Every decision, with the model's reason, is logged.

    sim/household/.venv/bin/python sim/teleop/planner.py --task case_off --seed 5006 \\
        --skill take_off_case=sim/household/data/teleop/policies/takeoff_v1.pt [--skill put_on_case=...] \\
        [--goal "take the pillow out of its case"] [--model google/gemini-2.5-flash] [--limit 90] [--out DIR]

The model runs through OpenRouter (the key as r1ai.jev finds it: OPENROUTER_API_KEY or the macOS Keychain); one call
per check, a few cents per episode.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import mujoco
import numpy as np

import demo_rec
import localbot as LB
import policy_bc
import scene as S

CHECK_S = 4.0
VIEW = 448
SKILL_TEXT = {
    "take_off_case": "take the case off the pillow: lift the case by its closed end so the pillow slides out, drop "
                     "the case off the bed",
    "put_on_case": "put the flat case lying on the bed onto the bare pillow, in short strokes, holding its opening",
    "reset_hands": "let go with both hands and lift them back to a ready pose above the bed (to recover when a skill "
                   "is stuck, before retrying it)",
}


def openrouter_key() -> str | None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    try:
        from r1ai.jev import openrouter_key as k
        return k()
    except Exception:
        return os.environ.get("OPENROUTER_API_KEY")


def ask(model: str, key: str, prompt: str, png: bytes) -> dict:
    body = {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]}]}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    text = out["choices"][0]["message"]["content"]
    text = text[text.find("{"):text.rfind("}") + 1]
    return {**json.loads(text), "_usage": out.get("usage", {})}


def telemetry_text(sc) -> str:
    hs = sc.hand_state()
    parts = []
    for s in S.HANDS:
        h = hs[s]
        lim = h.get("grip_limit") or 0
        load = f", grip load {h.get('grip_force', 0) / lim:.0%} of its slip limit" if lim else ""
        parts.append(f"{s} hand: {'holding ' + h['holding'] if h.get('holding') else 'holding nothing'}{load}, "
                     f"{h.get('height', 0):.2f} m above the mattress, reach {(h.get('reach') or {}).get('out', 0):.0%}")
    return "; ".join(parts)


def change_text(prev: dict | None, sc, img: np.ndarray, prev_img: np.ndarray | None) -> str:
    """What changed since the last check: each hand's travel and grip, and how much of the image changed."""
    if prev is None:
        return "first look"
    hs = sc.hand_state()
    out = []
    for s in S.HANDS:
        moved = float(np.linalg.norm(sc.d.mocap_pos[sc.mocap[s]] - prev["pos"][s]))
        was, now = prev["holding"][s] or "nothing", hs[s].get("holding") or "nothing"
        out.append(f"{s} hand moved {moved * 100:.0f} cm" + (f", grip {was} -> {now}" if was != now else f", still holding {now}"))
    diff = float(np.abs(img.astype(np.int16) - prev_img.astype(np.int16)).mean()) if prev_img is not None else 0.0
    out.append(f"the camera image changed {diff:.1f} (0-255 mean; under ~3 means the scene is nearly unchanged)")
    return "; ".join(out)


def still(prev: dict | None, sc, img: np.ndarray, prev_img: np.ndarray | None) -> bool:
    """The watchdog's test: both hands moved under 3 cm and the image barely changed since the last look."""
    if prev is None or prev_img is None:
        return False
    moved = max(float(np.linalg.norm(sc.d.mocap_pos[sc.mocap[s]] - prev["pos"][s])) for s in S.HANDS)
    diff = float(np.abs(img.astype(np.int16) - prev_img.astype(np.int16)).mean())
    return moved < 0.03 and diff < 3.0


def snapshot(sc) -> dict:
    hs = sc.hand_state()
    return {"pos": {s: sc.d.mocap_pos[sc.mocap[s]].copy() for s in S.HANDS},
            "holding": {s: hs[s].get("holding") or "" for s in S.HANDS}}


async def reset_hands(b) -> None:
    """The generic recovery primitive: open both grips, lift the hands 15 cm, then back to the ready pose over the
    bed in front of the robot."""
    import bot as B
    for s in S.HANDS:
        await b.grip(s, False)
    await b.move({s: np.asarray(b.tgt[s]["grasp"], float) + [0, 0, 0.15] for s in S.HANDS})
    st = b.sc.stance()
    ready = {s: np.array([st[0] + 0.30, st[1] + (0.18 if s == "left" else -0.18), b.sc.lay.mattress_top + 0.25])
             for s in S.HANDS}
    for s in S.HANDS:
        b.tgt[s].update(yaw=np.pi / 2, roll=0.0, pitch=0.0)
    await b.move(ready)


def prompt_for(goal: str, skills: list[str], history: list[dict], current: str | None, telem: str, t: float,
               change: str = "") -> str:
    lines = [f"You control a humanoid robot standing at a bed. Your task: {goal}.",
             "The image is from the robot's head camera, looking down at the bed; its two arms and hands are the grey "
             "capsules in front. The pillow is grey-white, cases are blue cloth.",
             f"Hand sensors now (t = {t:.0f} s): {telem}.",
             f"Since the last look ({CHECK_S:.0f} s ago): {change}.",
             "Skills you can run (each is a learned policy that moves the arms for the next few seconds):"]
    lines += [f"- {k}: {SKILL_TEXT.get(k, k)}" for k in skills]
    if history:
        lines.append("What happened so far (oldest first):")
        lines += [f"- t={h['t']:.0f}s ran {h['skill']}: you said: {h.get('assessment', '')}" for h in history[-6:]]
    lines.append(f"Currently running: {current or 'nothing'}.")
    lines.append('Before deciding, check the evidence in the image: is the pillow visible BARE (grey-white, no blue '
                 'cloth over it)? Is a case visibly ON the pillow (blue cloth wrapped round it)? A crumpled blue heap '
                 'near the bed edge can still contain the pillow: look for its grey-white shape.')
    lines.append('Answer as JSON: {"pillow_bare": true|false, "case_on_pillow": true|false, '
                 '"assessment": "<what you see, one sentence>", "done": true|false, '
                 '"next_skill": "<one of the skills, or none if done>", "reason": "<one sentence>"}. Judge progress '
                 'from what changed, not from the skill\'s name: keep the current skill while the scene changes '
                 'toward the goal; if hands and image barely changed for two looks, it is stuck: reset_hands, then '
                 'retry. Only say done when the image shows the goal reached.')
    return "\n".join(lines)


async def run(a):
    skills = dict(kv.split("=", 1) for kv in a.skill)
    key = openrouter_key() if not a.fixed else None
    if not key and not a.fixed:
        raise SystemExit("no OpenRouter key")
    b = LB.LocalBot(a.task, a.threads, False, None)
    b.seed = a.seed
    await b.reset(a.task)
    rec = demo_rec.DemoRecorder(b.sc)
    b.demo = rec if a.out else None
    meta = {"state_names": demo_rec.state_names(), "stance0": [float(v) for v in b.sc.stance0()]}
    runners = {k: policy_bc.Runner(p, rec, meta) for k, p in skills.items()}
    view = mujoco.Renderer(b.sc.m, VIEW, VIEW)
    history, current, log, cost = [], None, [], 0.0
    prev, prev_img, stalls = None, None, 0
    goal = a.goal or S.TASKS.get(a.task, a.task)
    t_check = 0.0
    plan = [(k, float(v)) for k, v in (x.split(":") for x in a.fixed.split(","))] if a.fixed else None
    while b.sc.t < a.limit:
        if plan is not None:                            # the fixed sequence (no model)
            if b.sc.t >= t_check:
                if not plan:
                    break
                current, dur = plan.pop(0)
                print(f"[{b.sc.t:5.1f}s] fixed sequence: {current} for {dur:.0f} s | score {b.sc.score()}", flush=True)
                log.append({"t": round(b.sc.t, 1), "skill": current, "fixed": True, "score": b.sc.score()})
                t_check = b.sc.t + dur
            for act in runners[current].chunk()[:5]:
                for _ in range(demo_rec.DEMO_EVERY):
                    b.direct = act
                    await b.tick()
            continue
        if b.sc.t >= t_check:
            rec._camera()
            view.update_scene(b.sc.d, rec.cam)
            buf = io.BytesIO()
            import imageio
            img = view.render().copy()
            imageio.imwrite(buf, img, format="png")
            change = change_text(prev, b.sc, img, prev_img)
            stalls = (stalls + 1) if (current and still(prev, b.sc, img, prev_img)) else 0
            prev, prev_img = snapshot(b.sc), img
            if stalls >= 2:
                # the watchdog (deterministic, beside the model): two looks without progress -> recover, retry. The
                # model alone kept calling an unchanged scene "in progress" for a minute (Gemini Flash, room 5006)
                msg = f"watchdog: no progress for {stalls} looks ({change}); resetting the hands to retry {current}"
                print(f"[{b.sc.t:5.1f}s] {msg}", flush=True)
                log.append({"t": round(b.sc.t, 1), "skill": "reset_hands", "watchdog": True, "change": change,
                            "score": b.sc.score()})
                history.append({"t": b.sc.t, "skill": "reset_hands", "assessment": msg})
                await reset_hands(b)
                stalls, current, prev, prev_img = 0, None, None, None
                t_check = b.sc.t
                continue
            t0 = time.time()
            try:
                ans = ask(a.model, key, prompt_for(goal, list(skills) + ["reset_hands"], history, current,
                                                   telemetry_text(b.sc), b.sc.t, change), buf.getvalue())
            except Exception as e:
                ans = {"assessment": f"(planner error: {type(e).__name__})", "done": False, "next_skill": current}
            u = ans.pop("_usage", {}) or {}
            cost += float(u.get("cost") or 0.0)
            entry = {"t": round(b.sc.t, 1), "skill": ans.get("next_skill"), "change": change,
                     "pillow_bare": ans.get("pillow_bare"), "case_on_pillow": ans.get("case_on_pillow"), "assessment": ans.get("assessment"),
                     "reason": ans.get("reason"), "done": bool(ans.get("done")), "score": b.sc.score(),
                     "latency_s": round(time.time() - t0, 1)}
            log.append(entry)
            print(f"[{b.sc.t:5.1f}s] {entry['assessment']} -> {'DONE' if entry['done'] else entry['skill']} "
                  f"({entry['reason']}) | score {b.sc.score()}", flush=True)
            if entry["done"]:
                # confirm before stopping: hold still, look again; two done answers in a row end the task (Sonnet
                # once said done at 8 s with the pillow still in the case, pulled to the bed's edge)
                if log[:-1] and log[-2].get("done"):
                    break
                current = None
                t_check = b.sc.t + 1.0
                continue
            if entry["skill"] == "reset_hands":
                history.append({"t": b.sc.t, "skill": "reset_hands", "assessment": entry["assessment"]})
                await reset_hands(b)
                current = None
                t_check = b.sc.t                             # look again right after the reset
                continue
            if entry["skill"] in runners:
                if entry["skill"] != current:
                    history.append({"t": b.sc.t, "skill": entry["skill"], "assessment": entry["assessment"]})
                current = entry["skill"]
            t_check = b.sc.t + CHECK_S
        if current is None:
            await b.tick()
            continue
        for act in runners[current].chunk()[:5]:
            for _ in range(demo_rec.DEMO_EVERY):
                b.direct = act
                await b.tick()
    ok = bool(b.sc.score().get("success"))
    print(f"{'SUCCESS' if ok else 'not yet'}: {b.sc.t:.1f} s simulated, score {b.sc.score()}, "
          f"{len(log)} planner calls, ${cost:.4f}", flush=True)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"plan_s{a.seed}.json").write_text(json.dumps({"task": a.task, "seed": a.seed, "goal": goal,
                                                              "model": a.model, "skills": skills, "success": ok,
                                                              "log": log, "cost_usd": cost}, indent=1))
        rec.save(out / f"s{a.seed}.npz", {"task": a.task, "strategy": "planner", "seed": a.seed, "success": ok,
                                          "score": b.sc.score(), "world": getattr(b.sc, "world", None)})
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--skill", action="append", required=True, help="name=policy.pt")
    ap.add_argument("--goal", default=None)
    ap.add_argument("--model", default="anthropic/claude-sonnet-5.5")
    ap.add_argument("--fixed", default=None, help="no model: run the skills in this order for these seconds each, e.g."
                    " take_off_case:20,put_on_case:100 (a stand-in when the model is unavailable, clearly not the planner)")
    ap.add_argument("--limit", type=float, default=90.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=None, help="save the planner log and the head-camera frames here")
    a = ap.parse_args()
    a.seed = S.fresh_seed() if a.seed is None else a.seed
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
