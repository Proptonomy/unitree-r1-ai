"""Is this take any good? Rates, dropouts, jitter and clocks of one take, before it costs anything downstream.

    uv run --no-project --with numpy python avp/mac/take_report.py <take dir or tracks file> [--json]

Also what the first headset test is for: nobody has measured these on a real headset yet. The thresholds are starting points
from what the rest of the pipeline needs (EgoDex is 30 Hz, and retargets well), not from a real Vision Pro: change them when
real takes say so. A hand hidden inside a pillowcase is expected, so low visibility only warns. Broken clocks and missing
streams fail. export_lerobot.py leaves out a take that fails unless told otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wire  # noqa: E402

J = wire.J
SIDES = ("left", "right")
MIN_RATE_WARN, MIN_RATE_FAIL = 25.0, 10.0     # Hz, hands and head
GAP_S = 0.1                                   # a step longer than this in a stream is a dropout
MAX_GAP_FAIL_S = 2.0                          # of the head: tracking was lost, or the headset came off
SEEN_WARN = 0.5
TELEPORT_M = 0.3                              # a head can't move this far between samples
CLOCK_FAIL_S = 1.0                            # hand and head times disagree by this: two different clocks
HAND_AGE_WARN_MS = 200.0
BONE_STD_WARN_M = 0.01                        # a real bone doesn't change length
JITTER_WARN_MM = 5.0
CLOCK_JUMP_MS = 100.0                         # the headset's clock pauses while it sleeps: a take across that has two offsets


def find_tracks(p: Path) -> tuple[Path, Path | None]:
    if p.is_file():
        sync = p.parent / "avp.sync.jsonl"
        return p, sync if sync.exists() else None
    for name in ("tracks.avp", "avp.tracks.avp"):      # the headset's lossless copy first
        if (p / name).exists():
            sync = p / "avp.sync.jsonl"
            return p / name, sync if sync.exists() else None
    raise SystemExit(f"no tracks in {p}")


def stream_stats(t: np.ndarray, expected_end: float) -> dict:
    if len(t) < 3:
        return {"samples": int(len(t)), "rate_hz": 0.0, "gaps": 0, "longest_gap_s": None}
    dt = np.diff(t)
    return {"samples": int(len(t)), "rate_hz": round(float(1.0 / np.median(dt)), 1), "p95_step_ms": round(float(np.percentile(dt, 95) * 1000), 1),
            "gaps": int((dt > GAP_S).sum()), "longest_gap_s": round(float(max(dt.max(), expected_end - t[-1])), 3),
            "backwards": int((dt < 0).sum())}


def hand_stats(tr: wire.Tracks, side: str) -> dict:
    t, tracked, pose, mask = tr.t[side], tr.tracked[side], tr.pose[side], tr.mask[side]
    if not len(t):
        return {"seen": 0.0}
    seen = tracked.copy()
    # how long the longest hidden stretch was, by time, packets or not
    longest, start = 0.0, None
    for ti, s in zip(t, seen):
        if s:
            if start is not None:
                longest = max(longest, ti - start)
            start = None
        elif start is None:
            start = ti
    if start is not None:
        longest = max(longest, t[-1] - start)
    out = {"seen": round(float(seen.mean()), 3), "longest_hidden_s": round(float(longest), 3)}
    if not seen.any():
        return out
    bits = np.array([bin(int(m)).count("1") for m in mask[seen]])
    out["joints_tracked_median"] = int(np.median(bits))
    p = pose[seen][:, :, :3]
    bone = np.linalg.norm(p[:, J["middleFingerKnuckle"]] - p[:, J["wrist"]], axis=1)
    out["palm_length_m"] = round(float(np.median(bone)), 4)
    out["palm_length_std_m"] = round(float(bone.std()), 4)
    fore = np.linalg.norm(p[:, J["forearmWrist"]] - p[:, J["forearmArm"]], axis=1)
    out["forearm_seen"] = round(float((fore > 0.01).mean()), 3)
    if len(p) > 3:       # noise: the part of the wrist's path a hand can't do, second differences of the positions
        out["wrist_jitter_mm"] = round(float(np.median(np.linalg.norm(np.diff(p[:, J["wrist"]], 2, axis=0), axis=1)) * 1000), 2)
    return out


def sync_stats(tr: wire.Tracks) -> dict | None:
    if not tr.sync:
        return None
    rtt = np.array([r["rtt_ms"] for r in tr.sync])
    out = {"pings": len(rtt), "rtt_ms_median": round(float(np.median(rtt)), 2), "rtt_ms_best": round(float(rtt.min()), 2),
           "offset_ms": tr.offset_ms}
    good = [r for r in tr.sync if r["rtt_ms"] <= np.percentile(rtt, 50) and "device_s" in r]
    if len(good) >= 2:
        out["offset_jump_ms"] = round(float(np.abs(np.diff([r["offset_ms"] for r in good])).max()), 1)
    if len(good) >= 10:      # the clocks' drift, from the calmest half of the pings
        x, y = np.array([r["device_s"] for r in good]), np.array([r["offset_ms"] for r in good])
        if x.max() - x.min() > 5:
            out["drift_ppm"] = round(float(np.polyfit(x, y, 1)[0] * 1000), 2)   # ms per s is 1000 ppm
    return out


def report(path: Path) -> dict:
    tracks, sync = find_tracks(Path(path))
    tr = wire.load(tracks, sync)
    fails, warns = [], []
    ts = [v for v in tr.t.values() if len(v)]
    end = max(float(v[-1]) for v in ts) if ts else 0.0
    streams = {k: stream_stats(tr.t[k], end) for k in ("left", "right", "head")}
    hands = {s: hand_stats(tr, s) for s in SIDES}
    out = {"tracks": str(tracks), "source": tr.source, "seconds": round(tr.duration(), 2), "lost_packets": tr.lost, "streams": streams, "hands": hands}

    if tr.source == "synthetic":
        fails.append("synthetic: a test stream, not a person")
    if not ts or tr.duration() < 1.0:
        fails.append(f"almost nothing recorded ({tr.duration():.1f} s)")
    if not len(tr.t["head"]):
        fails.append("no head stream")
    if not len(tr.t["left"]) and not len(tr.t["right"]):
        fails.append("no hand stream")
    for k, st in streams.items():
        if st["samples"] < 3:
            continue
        if st["rate_hz"] < MIN_RATE_FAIL:
            fails.append(f"{k}: {st['rate_hz']} Hz")
        elif st["rate_hz"] < MIN_RATE_WARN:
            warns.append(f"{k}: {st['rate_hz']} Hz")
        if st["backwards"]:
            warns.append(f"{k}: {st['backwards']} steps back in time (reordered by the network: is this the lossless copy?)")
    head = streams["head"]
    if head["samples"] >= 3 and head["longest_gap_s"] > MAX_GAP_FAIL_S:
        fails.append(f"head silent for {head['longest_gap_s']} s: tracking lost, or the headset came off")
    if len(tr.t["head"]) > 1:
        jump = np.linalg.norm(np.diff(tr.pose["head"][:, :3], axis=0), axis=1)
        out["head_jumps"] = int((jump > TELEPORT_M).sum())
        if out["head_jumps"]:
            warns.append(f"head jumped more than {TELEPORT_M} m {out['head_jumps']} times: tracking relocalised")
    for s in SIDES:
        h = hands[s]
        if not streams[s]["samples"]:
            warns.append(f"{s} hand never appeared")
            continue
        if h["seen"] < SEEN_WARN:
            warns.append(f"{s} hand seen {h['seen']:.0%} of its samples (longest hidden {h.get('longest_hidden_s')} s)")
        if h.get("palm_length_std_m", 0) > BONE_STD_WARN_M:
            warns.append(f"{s} palm length varies by {h['palm_length_std_m'] * 1000:.0f} mm: a poor fit")
        if h.get("wrist_jitter_mm", 0) > JITTER_WARN_MM:
            warns.append(f"{s} wrist jitter {h['wrist_jitter_mm']} mm")
    # hands come stamped by ARKit, the head by CACurrentMediaTime: if those aren't one clock, hands and head don't line up
    hand_ts = [tr.t[s] for s in SIDES if len(tr.t[s])]
    if hand_ts and len(tr.t["head"]):
        # each hand sample against the head sample nearest in time: comparing two medians failed a good first take, whose streams began and paused apart
        head = np.sort(tr.t["head"])
        stamps = np.concatenate(hand_ts)
        i = np.clip(np.searchsorted(head, stamps), 1, len(head) - 1) if len(head) > 1 else np.zeros(len(stamps), int)
        nearest = np.minimum(np.abs(stamps - head[i]), np.abs(stamps - head[i - 1])) if len(head) > 1 else np.abs(stamps - head[0])
        apart = float(np.median(nearest))
        out["hand_head_clock_apart_s"] = round(apart, 3)
        if apart > CLOCK_FAIL_S:
            fails.append(f"hand and head times are {apart:.1f} s apart: not one clock")
    ages = [s["hand_age_ms"] for _, s in tr.statuses if s.get("hand_age_ms")]
    if ages:
        age = float(np.median(ages))
        out["hand_age_ms"] = round(age, 1)
        if abs(age) > 1000 * CLOCK_FAIL_S:
            fails.append(f"hands stamped {age:.0f} ms from the headset's clock: not one clock")
        elif abs(age) > HAND_AGE_WARN_MS:
            warns.append(f"hands arrive {age:.0f} ms after their timestamp")
    out["statuses"] = len(tr.statuses)
    markers = {}
    for k in sorted(x for x in tr.t if x.startswith("marker")):
        if not len(tr.t[k]):
            continue
        seen = tr.tracked[k]
        m = {"samples": int(len(seen)), "seen": round(float(seen.mean()), 3), "rate_hz": round(float(len(seen) / max(tr.duration(), 1e-3)), 2)}
        if seen.sum() > 10:
            m["position_std_mm"] = round(float(np.linalg.norm(tr.pose[k][seen][:, :3].std(0)) * 1000), 1)
        markers[k] = m
    if markers:
        out["markers"] = markers
    out["sync"] = sync_stats(tr)
    if out["sync"] and out["sync"].get("offset_jump_ms", 0) > CLOCK_JUMP_MS:
        warns.append(f"the headset's clock jumped {out['sync']['offset_jump_ms']} ms against the Mac's: did it sleep in this take?")
    if tracks.name == "avp.tracks.avp" and tr.lost:
        total = sum(len(v) for v in ts) + tr.lost
        out["lost_fraction"] = round(tr.lost / max(1, total), 4)
        if tr.lost / max(1, total) > 0.05:
            warns.append(f"Wi-Fi lost {tr.lost / total:.0%} of the live packets: fetch the lossless copy (fetch_takes.sh)")
    out["fails"], out["warnings"] = fails, warns
    out["verdict"] = "fail" if fails else "warn" if warns else "pass"
    return out


def render(r: dict) -> str:
    s = r["streams"]
    lines = [f"{r['tracks']}: {r['verdict'].upper()}, {r['source']}, {r['seconds']} s, {r['lost_packets']} packets lost on the way"]
    for k, v in s.items():
        lines.append(f"  {k:5s} {v['rate_hz']:>6} Hz  {v['samples']:>7} samples  {v['gaps']:>4} gaps  longest {v['longest_gap_s']} s")
    for k, v in r["hands"].items():
        lines.append(f"  {k:5s} seen {v.get('seen', 0):.0%}, longest hidden {v.get('longest_hidden_s')} s, {v.get('joints_tracked_median')} joints, "
                     f"jitter {v.get('wrist_jitter_mm')} mm, forearm {v.get('forearm_seen')}")
    if "hand_age_ms" in r:
        lines.append(f"  hands {r['hand_age_ms']} ms old on arrival")
    if r.get("sync"):
        lines.append(f"  clock: round trip {r['sync']['rtt_ms_median']} ms median, {r['sync']['rtt_ms_best']} best, drift {r['sync'].get('drift_ppm')} ppm")
    for k, v in r.get("markers", {}).items():
        lines.append(f"  {k} seen {v['seen']:.0%}, {v['rate_hz']} Hz, wobble {v.get('position_std_mm')} mm")
    lines += [f"  FAIL {x}" for x in r["fails"]] + [f"  warn {x}" for x in r["warnings"]]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("takes", nargs="+")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    bad = 0
    for x in a.takes:
        r = report(Path(x))
        print(json.dumps(r, indent=1) if a.json else render(r))
        bad += r["verdict"] == "fail"
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
