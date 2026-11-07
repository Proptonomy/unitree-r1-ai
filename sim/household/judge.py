"""Rate a run from still frames: does a vision model see the bed changed? And the measured checks against the bars.

Two independent verdicts per run, so neither can pass a run alone:
  measured  the simulation's own numbers against the bars in docs/household-sim.md (CHECKS)
  judged    a vision model (OpenRouter, anthropic/claude-sonnet-5.5) looks at still frames of the bed after the run
            and answers per item (sheet on the mattress, each duvet in its cover, each pillow in its case)

The judge is calibrated on states we know (calibrate()): covers fully on vs only started. The OpenRouter key is read
the way the rest of the repo reads it (src/r1ai/jev.py openrouter_key: OPENROUTER_API_KEY, the macOS Keychain item
`openrouter-api-key`, this laptop's dev settings), only into this process, never logged.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

MODEL = os.environ.get("R1AI_JUDGE_MODEL", "anthropic/claude-sonnet-5.5")
URL = "https://openrouter.ai/api/v1/chat/completions"

# task -> [(check, key in the summary, bar, how)]: how is ">=" or "==" (False for 'fell')
CHECKS = {
    # stripped = everything off and in the laundry, not on the floor (the user, 2026-11-03)
    "strip_bed": [("pillow 1 out of its old case", "case1_inside", 0.10, "<="),
                  ("pillow 2 out of its old case", "case2_inside", 0.10, "<="),
                  ("duvet 1 out of its old cover", "duvet1_inside", 0.10, "<="),
                  ("duvet 2 out of its old cover", "duvet2_inside", 0.10, "<="),
                  ("old sheet off the mattress", "sheet_on_bed_end", 0.05, "<="),
                  ("old linen in the laundry basket (share)", "linen_in_basket", 0.60, ">="),
                  # pillows and duvets stay on the bed, not on the floor (the trials' first "passes" pulled them off)
                  ("pillow 1 still on the bed", "pillow1_on_bed", 1.0, ">="), ("pillow 2 still on the bed", "pillow2_on_bed", 1.0, ">="),
                  ("duvet 1 still on the bed (share)", "duvet1_on_bed", 0.8, ">="),
                  ("duvet 2 still on the bed (share)", "duvet2_on_bed", 0.8, ">="),
                  ("did not fall", "fell", False, "==")],
    "make_bed": [("new sheet covers the mattress", "coverage_end", 0.80, ">="), ("did not fall", "fell", False, "==")],
    "duvet_cover": [("duvet 1 inside its cover", "duvet1_inside", 0.90, ">="),
                    ("duvet 2 inside its cover", "duvet2_inside", 0.90, ">="), ("did not fall", "fell", False, "==")],
    "pillowcase": [("pillow 1 in its case", "case1_inside", 0.90, ">="), ("pillow 2 in its case", "case2_inside", 0.90, ">="),
                   ("pillow 1 at the head of the bed", "pillow1_on_bed_head", True, "=="),
                   ("pillow 2 at the head of the bed", "pillow2_on_bed_head", True, "=="),
                   ("did not fall", "fell", False, "==")],
    "autoclean": [("old sheet off the mattress", "sheet_on_bed_end", 0.05, "<="),
                  ("counter wiped (share)", "counter_wiped_share", 0.35, ">="),
                  ("back at the start", "returned", True, "=="), ("did not fall", "fell", False, "==")],
    "pillow_off": [("pillow out of the dirty case", "case_inside", 0.10, "<="),
                   ("pillow still on the bed", "pillow_on_bed", True, "=="), ("did not fall", "fell", False, "==")],
    "pillow_swap": [("pillow out of the dirty case", "dirty_inside", 0.10, "<="),
                    ("pillow in the clean case (area covered)", "case_cover", 0.85, ">="),
                    ("case reaches both ends (bare m)", "case_bare_m", 0.04, "<="),
                    ("pillow still on the bed", "pillow_on_bed", True, "=="), ("did not fall", "fell", False, "==")],
    "pillow_on": [("pillow in the clean case (area covered)", "case_cover", 0.85, ">="),
                    ("case reaches both ends (bare m)", "case_bare_m", 0.04, "<="),
                  ("pillow still on the bed", "pillow_on_bed", True, "=="), ("did not fall", "fell", False, "==")],
    "uncase_trial": [("pillow 2 out of its old case", "case2_inside", 0.10, "<="),
                     ("pillow 2 still on the bed", "pillow2_on_bed", 1.0, ">="), ("did not fall", "fell", False, "==")],
    "uncover_trial": [("duvet 2 out of its old cover", "duvet2_inside", 0.10, "<="),
                      ("duvet 2 still on the bed (share)", "duvet2_on_bed", 0.8, ">="), ("did not fall", "fell", False, "==")],
    "duvet_trial": [("cover gained on duvet 2 (share of its length)", "duvet2_gain", 0.3, ">="),
                    ("did not fall", "fell", False, "==")],
    "pillow_trial": [("pillow 2 in its case", "case2_inside", 0.90, ">="), ("did not fall", "fell", False, "==")],
    "sheet_trial": [("sheet covers the mattress after one side", "coverage_end", 0.5, ">="),
                    ("did not fall", "fell", False, "==")],
    "wipe_counter": [("counter wiped (share)", "counter_wiped_share", 0.6, ">="), ("did not fall", "fell", False, "==")],
    "autonav": [("every room reached (share)", "rooms_reached_share", 1.0, ">="), ("back at the start", "returned", True, "=="),
                ("no collisions", "collisions", 0, "<="), ("did not fall", "fell", False, "==")],
}

PROMPT = """You are checking a robot simulation of changing a bed. The images show the same bed from above and from the
side after the robot finished. Colours: the bare mattress is off-white; an OLD bottom sheet is GREY; the NEW bottom
sheet, the NEW duvet covers and the NEW pillowcases are BLUE; duvets are cream white; pillows are white boxes. Not every
item is in every scene (a task may show only the mattress and a sheet). "sheet_on_mattress" means a grey or blue sheet
lies on and covers most of the mattress top (a bare off-white mattress is false).
Be strict. A duvet is "in its cover" ONLY if no cream-white duvet is visible beyond the blue cover's open end (a small
sliver under 5 cm at most); any visible patch of cream duvet at the foot end means in_cover is false, and estimate the
share inside from how much of the duvet's length is blue. A pillow is "in its case" ONLY if it is entirely blue, with
no white pillow end showing. Judge only what you can see; if an item
is not visible, say so. Answer with JSON only:
{"sheet_on_mattress": true|false|null, "duvets": [{"in_cover": true|false|null, "visible_share_inside": 0-1}],
 "pillows": [{"in_case": true|false|null, "on_bed_at_head": true|false|null}], "confidence": 0-1, "notes": "..."}"""


def _key() -> str | None:
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k
    if sys.platform == "darwin":
        try:
            r = subprocess.run(["security", "find-generic-password", "-s", "openrouter-api-key", "-w"],
                               capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    # the same third place src/r1ai/jev.py.openrouter_key() reads (this laptop's dev settings)
    import re
    settings = Path.home() / "Documents/GitHub/Proptonomy/Proptonomy.Backend/src/appsettings.Development.json"
    try:
        m = re.search(r'"OpenRouter"\s*:\s*\{[^}]*?"ApiKey"\s*:\s*"([^"]+)', settings.read_text(), re.S)
        return m.group(1) if m else None
    except OSError:
        return None


def ask(images: list[bytes], prompt: str = PROMPT, model: str = MODEL) -> dict:
    """Ask the vision judge. R1AI_JUDGE=claude (default): a fresh Claude Code instance (`claude -p`) that sees only the
    images and the prompt; R1AI_JUDGE=openrouter: the OpenRouter API with the repo's key lookup."""
    if os.environ.get("R1AI_JUDGE", "claude") == "claude":
        return ask_claude(images, prompt)
    key = _key()
    if not key:
        return {"error": "no OpenRouter key"}
    content = [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}
        for b in images]
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0,
                       "max_tokens": 600}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}",
                                                          "Content-Type": "application/json",
                                                          "User-Agent": "r1ai-household-judge/1.0",
                                                          "X-Title": "r1ai household sim judge"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            out = json.loads(r.read())
        text = out["choices"][0]["message"]["content"]
        i, j = text.find("{"), text.rfind("}")
        return json.loads(text[i:j + 1]) | {"model": model}
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"}
    except Exception as e:  # noqa: BLE001 - a judge failure must not fail the run
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def ask_claude(images: list[bytes], prompt: str = PROMPT) -> dict:
    """The judge as a fresh Claude Code instance: the frames are written to a temp folder it may only read, it gets
    the prompt and nothing about the run, and answers JSON."""
    import shutil
    import tempfile
    exe = shutil.which("claude")
    if not exe:
        return {"error": "no claude CLI"}
    tmp = Path(tempfile.mkdtemp(prefix="r1ai-judge-"))
    paths = []
    for i, b in enumerate(images):
        p = tmp / f"view{i}.png"
        p.write_bytes(b)
        paths.append(str(p))
    q = prompt + "\n\nThe images: " + ", ".join(paths) + ". Read each image file, then answer with the JSON only."
    try:
        r = subprocess.run([exe, "-p", q, "--allowedTools", "Read", "--model", "sonnet"], capture_output=True,
                           text=True, timeout=240, cwd=tmp)
        text = r.stdout
        i, j = text.find("{"), text.rfind("}")
        if i < 0:
            return {"error": "no JSON from the judge: " + text[:200]}
        return json.loads(text[i:j + 1]) | {"model": "claude-code sonnet"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def measured(task: str, summary: dict) -> list[dict]:
    out = []
    for label, key, bar, how in CHECKS.get(task, []):
        v = summary.get(key)
        ok = v is not None and ((v >= bar) if how == ">=" else (v <= bar) if how == "<=" else (v == bar))
        out.append({"check": label, "value": v, "bar": f"{how} {bar}", "pass": bool(ok)})
    return out


def judged_pass(task: str, j: dict) -> bool | None:
    """What the judge's answer means for this task (None when it does not apply or failed)."""
    if not j or "error" in j:
        return None
    if task == "duvet_cover":
        return bool(j.get("duvets")) and all(x.get("in_cover") for x in j["duvets"])
    if task == "pillowcase":
        return bool(j.get("pillows")) and all(x.get("in_case") and x.get("on_bed_at_head") for x in j["pillows"])
    if task in ("make_bed", "strip_bed"):
        s = j.get("sheet_on_mattress")
        return None if s is None else (bool(s) if task == "make_bed" else not s)
    return None


def rate(task: str, summary: dict, images: list[bytes] | None, mode: str = "always") -> dict:
    """mode: always | pass (ask the vision judge only when the measured checks pass: a judge call costs a minute
    and money, and a run that fails its own measurements fails anyway) | never."""
    checks = measured(task, summary)
    ask_it = mode == "always" or (mode == "pass" and checks and all(c["pass"] for c in checks))
    j = ask(images) if ask_it and images and task in ("duvet_cover", "pillowcase", "make_bed", "strip_bed",
                                                      "change_bed") else None
    jp = judged_pass(task, j) if j else None
    failed = [c["check"] for c in checks if not c["pass"]]
    if jp is False:
        failed.append("the judge does not see it done")
    passed = bool(checks) and not failed and jp is not False
    return {"pass": passed, "score": score(task, summary), "task": task, "checks": checks, "judge": j, "judge_pass": jp, "failed": failed}


def score(task: str, summary: dict) -> float:
    """One number per run for the feedback loop (higher is better), -1..1: the mean of each measured check's progress
    from where the run started toward its bar (a cover left as it was scores 0, not its 55 %; one pulled further off
    scores below 0, so the loop can tell a small loss from a large one), times 0.5 if the robot fell. Checks without
    a start value count their value against the bar."""
    parts = []
    for _, key, bar, how in CHECKS.get(task, []):
        v = summary.get(key)
        if key == "fell" or v is None:
            continue
        skey = key.replace("_inside", "_start").replace("_end", "_start")
        start = summary.get(skey) if skey != key else None
        if how in (">=", "<=") and isinstance(start, (int, float)) and start != bar:
            p = (float(v) - start) / (bar - start)
        elif how == ">=":
            p = float(v) / bar if bar else float(bool(v))
        elif how == "<=":
            p = 1.0 if float(v) <= bar else max(0.0, 1.0 - (float(v) - bar))
        else:
            p = 1.0 if v == bar else 0.0
        parts.append(min(1.0, max(-1.0, p)))
    s = sum(parts) / len(parts) if parts else 0.0
    return round(s * (0.5 if summary.get("fell") and s > 0 else 1.0) - (0.1 if summary.get("fell") else 0.0), 4)


def calibrate():
    """Ask the judge about states we know: the duvet with its cover fully on vs only started, pillows likewise."""
    sys.path.insert(0, str(Path(__file__).parent))
    import numpy as np  # noqa: F401
    from sim import Sim
    import linen as L
    results = []
    for kind, label, prepared in (("cover", "cover fully on", False), ("cover", "cover started (about 55 %)", True),
                                  ("case", "cases started (60-80 %)", True)):
        s = Sim(linen=(kind,), cloths=("sheet",), prepared=prepared)
        s.hold(1.0)
        imgs = s.bed_views()
        j = ask(imgs)
        truth = {"cover fully on": True}.get(label, False)
        got = judged_pass("duvet_cover" if kind == "cover" else "pillowcase", j)
        results.append({"state": label, "truth_done": truth, "judge_done": got, "judge": j})
        print(json.dumps(results[-1])[:400], flush=True)
    return results


if __name__ == "__main__":
    calibrate()
