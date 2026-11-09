"""The numbers of a loop run as one table: per task and player, pass rate on held-out seeds with a 95 % interval, falls, and how much the assumed grip carried.

    python3 avp/training/report.py ~/.cache/r1ai/avp_training/<name> [--eval eval0,eval1,eval2]

A pass counts only if the check held and the robot stayed up. "within grip" is the passes whose grip stayed within 35 N and 5 N m (Dex5's palm-down rating, the wrist motor's), the check a real hand would add, and doesn't, in this sim.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def load(folder: Path) -> list[dict]:
    p = folder / "results.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else 0.0


def rows(results: list[dict]) -> list[dict]:
    out = {}
    for r in results:
        out.setdefault((r["task"], r["who"]), []).append(r)
    table = []
    for (task, who), rs in sorted(out.items()):
        ok = [r for r in rs if r["success"]]
        n, k = len(rs), len(ok)
        lo, hi = wilson(k, n)
        within = [r for r in ok if r.get("peak_grip_n", 0) <= 35 and r.get("peak_grip_nm", 0) <= 5]
        table.append({"task": task, "who": who, "passed": k, "n": n, "rate": k / n, "lo": lo, "hi": hi, "fell": sum(bool(r.get("fell")) for r in rs),
                      "seconds": median([r["seconds"] for r in ok]), "within_grip": len(within), "grip_n": median([r.get("peak_grip_n", 0) for r in ok]), "grip_nm": median([r.get("peak_grip_nm", 0) for r in ok]),
                      "gap_m": median([r.get("grip_gap_m", 0) for r in ok]), "tilt": median([r.get("max_tilt_deg", 0) for r in rs]), "errors": sum(str(r.get("reason", "")).startswith("error") for r in rs),
                      "reasons": {x: sum(r["reason"] == x for r in rs) for x in sorted({r["reason"] for r in rs})}})
    return table


def markdown(table: list[dict]) -> str:
    head = "| task | player | passed | rate (95 % interval) | fell | s (median pass) | within grip limits | grip N / N m (median pass) |\n|---|---|---:|---:|---:|---:|---:|---:|"
    lines = [head]
    for t in table:
        lines.append(f"| {t['task']} | {t['who']} | {t['passed']}/{t['n']} | {100 * t['rate']:.0f} % ({100 * t['lo']:.0f}-{100 * t['hi']:.0f}) | {t['fell']} | {t['seconds']:.1f} | {t['within_grip']} | {t['grip_n']:.0f} / {t['grip_nm']:.1f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--eval", default="eval0,eval1,eval2")
    a = ap.parse_args()
    home = Path(a.run).expanduser()
    for name in a.eval.split(","):
        res = load(home / name)
        if res:
            print(f"\n{name}\n")
            print(markdown(rows(res)))


if __name__ == "__main__":
    main()
