"""An MP4 of a policy, or the scripted player, on a held-out seed, for a person to watch. Simulation only.

    sim/household/.venv/bin/python avp/training/make_video.py --task rubbish_to_bin --policy <file>.pt --seed 9001 --out x.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("R1AI_G1_POLICY", "groot")

import scene  # noqa: E402,F401
import evaluate as E  # noqa: E402
import play as PL  # noqa: E402
import tasks as T  # noqa: E402
import train_bc as TB  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy")
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    task = T.synthetic_by_id()[a.task]
    if a.policy:
        pol = TB.Policy(a.policy)
        fac = lambda m, s: E.PolicyDriver(m, pol, s)  # noqa: E731
        who = "policy"
    else:
        fac, who = PL.scripted_driver(), "scripted"
    res = PL.Attempt(task, a.seed, fac, who, video=a.out).run()
    print(json.dumps({k: v for k, v in res.items() if k != "events"}))


if __name__ == "__main__":
    main()
