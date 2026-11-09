"""The packets AVPCapture sends and records (avp/app/AVPCapture/Wire.swift is the other half; keep them in step).

    header (20 bytes): magic "AVP1", kind u8, source u8, side u8, tracked u8, seq u32, t f64
    hand (760 bytes):  joint tracked mask u32, then 27 joints of px py pz qx qy qz qw (f32), ARKit world frame
    head (28 bytes):   px py pz qx qy qz qw (f32)
    marker (28 bytes): the same, for a printed marker; side is its number (avp/app/make_markers.py)
    json:              UTF-8 status, hello or command
    ping, pong:        the Mac sends ping with its clock (ms) in t; pong echoes it as f64 and carries the headset's in t
    robot:             Mac to headset, a simulated robot to draw in the room: count u16, then per point parent i16 (-1 none) and
                       x y z (f32), ARKit world frame; tracked = 1 while someone is driving it. Each packet stands alone.

tracks.avp files are these same packets, each prefixed with its u16 length. `t` is the headset's clock in seconds.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = b"AVP1"
HEADER = struct.Struct("<4sBBBBId")
HAND, HEAD, STATUS, HELLO, PING, PONG, COMMAND, MARKER, ROBOT = 1, 2, 3, 4, 5, 6, 7, 8, 9
# video: pose tracking from a camera (from_video.py). dataset: someone else's recording (from_egodex.py). webxr: Safari
ARKIT, SYNTHETIC, VIDEO, DATASET, WEBXR = 0, 1, 2, 3, 4
SOURCE_NAMES = {ARKIT: "arkit", SYNTHETIC: "synthetic", VIDEO: "video", DATASET: "dataset", WEBXR: "webxr"}
LEFT, RIGHT = 0, 1
JOINTS = [
    "wrist",
    "thumbKnuckle", "thumbIntermediateBase", "thumbIntermediateTip", "thumbTip",
    "indexFingerMetacarpal", "indexFingerKnuckle", "indexFingerIntermediateBase", "indexFingerIntermediateTip", "indexFingerTip",
    "middleFingerMetacarpal", "middleFingerKnuckle", "middleFingerIntermediateBase", "middleFingerIntermediateTip", "middleFingerTip",
    "ringFingerMetacarpal", "ringFingerKnuckle", "ringFingerIntermediateBase", "ringFingerIntermediateTip", "ringFingerTip",
    "littleFingerMetacarpal", "littleFingerKnuckle", "littleFingerIntermediateBase", "littleFingerIntermediateTip", "littleFingerTip",
    "forearmWrist", "forearmArm",
]
J = {n: i for i, n in enumerate(JOINTS)}
HAND_PAYLOAD = 4 + 27 * 7 * 4
HEAD_PAYLOAD = 7 * 4
ROBOT_POINT = struct.Struct("<hfff")
MAX_DATAGRAM = 1400          # bigger would fragment on a normal network, and one lost fragment loses the packet
MAX_ROBOT_POINTS = (MAX_DATAGRAM - HEADER.size - 2) // ROBOT_POINT.size


@dataclass
class Packet:
    kind: int
    source: int
    side: int
    tracked: int
    seq: int
    t: float
    payload: bytes


def encode(kind: int, t: float, payload: bytes = b"", source: int = ARKIT, side: int = 255, tracked: int = 0,
           seq: int = 0) -> bytes:
    return HEADER.pack(MAGIC, kind, source, side, tracked, seq, t) + payload


def decode(data: bytes) -> Packet | None:
    """None for anything that isn't a whole packet: the network is not trusted."""
    if len(data) < HEADER.size:
        return None
    magic, kind, source, side, tracked, seq, t = HEADER.unpack_from(data)
    if magic != MAGIC or not np.isfinite(t):
        return None
    payload = data[HEADER.size:]
    if kind == HAND and len(payload) != HAND_PAYLOAD:
        return None
    if kind in (HEAD, MARKER) and len(payload) != HEAD_PAYLOAD:
        return None
    if kind == ROBOT and (len(payload) < 2 or len(payload) != 2 + ROBOT_POINT.size * struct.unpack_from("<H", payload)[0]):
        return None
    return Packet(kind, source, side, tracked, seq, t, payload)


def hand_joints(p: Packet) -> tuple[int, np.ndarray]:
    """(tracked mask, 27 x 7 array of position + quaternion xyzw)."""
    mask = struct.unpack_from("<I", p.payload)[0]
    return mask, np.frombuffer(p.payload, "<f4", offset=4).reshape(27, 7).astype(np.float64)


FOREARM_BITS = (1 << J["forearmWrist"]) | (1 << J["forearmArm"])


def without_guessed_forearm(joints: np.ndarray, mask: int) -> np.ndarray:
    """ARKit fills in joints it isn't tracking. The elbow is worked out from the forearm, so an invented forearm is an invented
    elbow: move forearmArm onto forearmWrist, which everything downstream reads as no forearm."""
    if int(mask) & FOREARM_BITS == FOREARM_BITS:
        return joints
    out = joints.copy()
    out[J["forearmArm"]] = out[J["forearmWrist"]]
    return out


def head_pose(p: Packet) -> np.ndarray:
    return np.frombuffer(p.payload, "<f4").astype(np.float64)


def encode_robot(t: float, parents, points, active: bool = False, seq: int = 0) -> bytes:
    """A robot as sticks: parents[i] is the index of the point i hangs from (-1 for none), points is (N, 3) in ARKit's frame."""
    pts = np.asarray(points, float)
    n = len(pts)
    if n > MAX_ROBOT_POINTS or len(parents) != n:
        raise ValueError(f"robot packet: {n} points, {len(parents)} parents, at most {MAX_ROBOT_POINTS}")
    body = struct.pack("<H", n) + b"".join(ROBOT_POINT.pack(int(parents[i]), *pts[i]) for i in range(n))
    return encode(ROBOT, t, body, tracked=int(active), seq=seq)


def robot_points(p: Packet) -> tuple[list[int], np.ndarray]:
    """(parents, (N, 3) points) of a robot packet."""
    n = struct.unpack_from("<H", p.payload)[0]
    rows = [ROBOT_POINT.unpack_from(p.payload, 2 + i * ROBOT_POINT.size) for i in range(n)]
    return [r[0] for r in rows], np.array([r[1:] for r in rows], float).reshape(n, 3)


def json_body(p: Packet) -> dict:
    try:
        v = json.loads(p.payload.decode())
        return v if isinstance(v, dict) else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}


def iter_file(path: Path):
    """Packets of a tracks.avp file; stops cleanly at a torn last record (a take cut off by a crash keeps what it wrote)."""
    data = Path(path).read_bytes()
    i = 0
    while i + 2 <= len(data):
        n = int.from_bytes(data[i:i + 2], "little")
        i += 2
        if i + n > len(data):
            return
        p = decode(data[i:i + n])
        i += n
        if p:
            yield p


@dataclass
class Tracks:
    """One take. Times are the headset's clock in seconds; `to_server_ms` maps them to the recorder's clock."""
    source: str = "unknown"
    t: dict = field(default_factory=dict)        # "left"/"right"/"head" -> times (N)
    pose: dict = field(default_factory=dict)     # "left"/"right" -> (N, 27, 7), "head" and "marker<n>" -> (N, 7)
    tracked: dict = field(default_factory=dict)  # "left"/"right"/"head" -> bool (N)
    mask: dict = field(default_factory=dict)     # "left"/"right" -> per-joint tracked bits (N)
    lost: int = 0                                # gaps in seq: packets the network dropped (live copy only)
    stale: int = 0      # hands stamped long before the ones already seen, dropped
    offset_ms: float | None = None               # server ms = t * 1000 + offset_ms
    statuses: list = field(default_factory=list)  # (t, the headset's once-a-second status)
    sync: list = field(default_factory=list)     # the ping rows of avp.sync.jsonl

    def to_server_ms(self, t):
        if self.offset_ms is None:
            raise ValueError("no clock sync in this take")
        return np.asarray(t) * 1000.0 + self.offset_ms

    def duration(self) -> float:
        ts = [v for v in self.t.values() if len(v)]
        return float(max(v[-1] for v in ts) - min(v[0] for v in ts)) if ts else 0.0

    def rates(self) -> dict:
        """Median rate per stream, from the steps between samples (duration can't see a stalled stream)."""
        out = {}
        for k, v in self.t.items():
            out[k] = float(1.0 / np.median(np.diff(v))) if len(v) > 2 else 0.0
        return out


STALE_BACK_S = 1.0      # further back than this is no reordering on the network


def load(path: Path, sync: Path | None = None) -> Tracks:
    out = Tracks()
    rows: dict = {"left": [], "right": [], "head": []}
    sources = set()
    seqs: list[int] = []
    for p in iter_file(path):
        if p.kind == STATUS:
            out.statuses.append((p.t, json_body(p)))
        if p.kind in (HAND, HEAD, MARKER):
            sources.add(p.source)
            seqs.append(p.seq)
        if p.kind == HAND and p.side in (LEFT, RIGHT):
            mask, joints = hand_joints(p)
            side = "left" if p.side == LEFT else "right"
            # ARKit repeated a hand with its old time on reopening a capture space, 134 s back on the first real headset: not when it says
            if rows[side] and p.t < rows[side][-1][0] - STALE_BACK_S:
                out.stale += 1
                continue
            rows[side].append((p.t, joints, bool(p.tracked), mask))
        elif p.kind == HEAD:
            rows["head"].append((p.t, head_pose(p), bool(p.tracked), 0))
        elif p.kind == MARKER:
            rows.setdefault(f"marker{p.side}", []).append((p.t, head_pose(p), bool(p.tracked), 0))
    # after sorting: ARKit's tasks take numbers and write in slightly different orders, which isn't loss (a real headset's own file "lost" 74)
    out.lost = int((np.diff(np.sort(np.array(seqs, np.int64))) - 1).clip(0).sum()) if len(seqs) > 1 else 0
    for k, r in rows.items():
        r.sort(key=lambda x: x[0])      # UDP may reorder; the file from the headset doesn't
        out.t[k] = np.array([x[0] for x in r])
        out.pose[k] = np.array([x[1] for x in r]) if r else np.zeros((0, 27, 7) if k in ("left", "right") else (0, 7))
        out.tracked[k] = np.array([x[2] for x in r], bool)
        out.mask[k] = np.array([x[3] for x in r], np.int64)
    # the weakest source names the take: one synthetic packet and it is no person's data
    out.source = next((SOURCE_NAMES[s] for s in (SYNTHETIC, DATASET, VIDEO, WEBXR, ARKIT) if s in sources), "unknown")
    if sync and Path(sync).exists():
        lines = [json.loads(x) for x in Path(sync).read_text().splitlines() if x.strip()]
        out.sync = lines
        if lines:
            best = min(lines, key=lambda x: x["rtt_ms"])     # the fastest round trip has the least queueing in it
            out.offset_ms = float(best["offset_ms"])
    return out
