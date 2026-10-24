// Pure logic for the viewer's object actions: bearing, re-finding a clicked object, and the Follow decision.
// No DOM and no network, so node can test it (tests/js/vision-follow.test.js). Boxes are {x, y, w, h} in 0..1 of the frame.
(function (root) {
  "use strict";

  const FOLLOW = {
    // Head camera horizontal field of view. APPROXIMATE: a fisheye, and we treat angle as linear in x.
    HFOV_DEG: 146,
    LOOK_MAX_DEG: 60,       // Look at turns at most this much per command
    TURN_DEADBAND_DEG: 8,   // closer to straight ahead than this: no turning
    WALK_CONE_DEG: 15,      // walk forward only while the target is within this of straight ahead
    // Closeness by box height (fraction of the frame). On the robot's photos (2026-10-24, fisheye, camera ~1.2 m up)
    // a standing person ~3.5 m away is ~0.40 tall, ~2.5-3 m ~0.50, ~2 m ~0.63, within ~1.5 m 0.8-1.0.
    STOP_PERSON_H: 0.45,    // target person this tall: stop and hold (~3 m, well before the 1.5 m rule)
    RESUME_PERSON_H: 0.36,  // walk again only once they are this small again (moved away)...
    RESUME_TICKS: 2,        // ...for this many ticks in a row, so a flickering box never restarts the walk
    STOP_OBJECT: 0.5,       // other targets: stop when the larger side of the box reaches this
    RESUME_OBJECT: 0.4,
    OTHER_PERSON_H: 0.45,   // any OTHER person this tall ends the follow
    MIN_PERSON_SCORE: 0.3,  // people counted for "someone close" (low on purpose: missing one is worse)
    LOST_MS: 1000,          // target not seen this long: stop and end
    STALE_MS: 700,          // detections older than this are not trusted (detector or video stalled)
    FROZEN_MS: 1500,        // we kept sending moves but the picture has not changed this long: stop and end
    MAX_MS: 60000,          // a follow never runs longer than this
    // Forward: the AIR has a dead zone, so the bridge raises any forward command to half stick (~0.4 m/s) and
    // shortens it. 0.5 s commands every 350 ms tick keep the stick stream going without gaps (each new command
    // replaces the stream before it ends); 0.4 is above the bridge's 0.3 cap, which clips it.
    VX: 0.4,
    WALK_S: 0.5,
    WZ_MIN: 0.25, WZ_MAX: 0.5, WZ_PER_DEG: 0.5 / 30,  // rad/s; below WZ_MIN the robot barely turns
  };

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  /** Degrees to turn to face something at horizontal position cx (0..1); left positive, like /api/move turn_deg. */
  function bearingDeg(cx) { return (0.5 - cx) * FOLLOW.HFOV_DEG; }

  /** The turn_deg for "Look at", clamped to +-LOOK_MAX_DEG, or 0 when already facing it. */
  function lookTurnDeg(box) {
    const b = bearingDeg(box.x + box.w / 2);
    return Math.abs(b) < 3 ? 0 : Math.round(clamp(b, -FOLLOW.LOOK_MAX_DEG, FOLLOW.LOOK_MAX_DEG));
  }

  /** Words for where something is, for the AI pilot's goal: "slightly left of center", ... */
  function whereWords(box) {
    const b = bearingDeg(box.x + box.w / 2), a = Math.abs(b), side = b > 0 ? "left" : "right";
    if (a < 8) return "straight ahead";
    if (a < 30) return "slightly " + side + " of center";
    if (a < 60) return "on the " + side;
    return "far to the " + side;
  }

  /**
   * Rough distance for the memory map. People (~1.7 m tall): from box height, d = 1.35 / h, fitted to the robot's
   * photos (0.40 ~ 3.5 m, 0.50 ~ 2.75 m, 0.63 ~ 2 m, 0.9 ~ 1.3 m); anything else: a fixed 2 m, said so in `how`.
   */
  function roughDistance(label, box) {
    if (isPerson(label) && box.h > 0.05) {
      const m = clamp(1.35 / box.h, 1, 15);
      return { m: Math.round(m * 10) / 10, how: "from box height (person ~1.7 m tall; fitted to the robot's fisheye photos, ±30%)" };
    }
    return { m: 2.0, how: "distance unknown: fixed 2.0 m" };
  }

  function iou(a, b) {
    const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
    const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
    const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
    const union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  /** The detection that is most likely the same object as `last` (same label; overlap, else nearest centre), or null. */
  function match(dets, label, last) {
    let best = null, bestIou = 0.15;
    for (const d of dets) if (d.label === label) { const v = iou(d.box, last); if (v > bestIou) { best = d; bestIou = v; } }
    if (best) return best;
    let bestDist = 0.2;
    const cx = last.x + last.w / 2, cy = last.y + last.h / 2;
    for (const d of dets) {
      if (d.label !== label) continue;
      const dist = Math.hypot(d.box.x + d.box.w / 2 - cx, d.box.y + d.box.h / 2 - cy);
      if (dist < bestDist) { best = d; bestDist = dist; }
    }
    return best;
  }

  const isPerson = (label) => label === "person";
  /**
   * A second box that is the target itself (a duplicate, or just its upper body) or something behind it: mostly inside
   * the target's box (or overlapping it a lot) and no taller. A person in FRONT of the target has a taller box, so
   * it still counts as close.
   */
  function partOfTarget(b, t) {
    const x0 = Math.max(b.x, t.x), y0 = Math.max(b.y, t.y), x1 = Math.min(b.x + b.w, t.x + t.w), y1 = Math.min(b.y + b.h, t.y + t.h);
    const inside = Math.max(0, x1 - x0) * Math.max(0, y1 - y0) / (b.w * b.h || 1);
    return (iou(b, t) > 0.5 || inside > 0.7) && b.h <= t.h * 1.1;  // 10%: box jitter between two detections
  }
  const closeness = (label, box) => (isPerson(label) ? box.h : Math.max(box.w, box.h));
  /** A person close enough that nothing should walk toward them. */
  function personClose(d) { return isPerson(d.label) && d.score >= FOLLOW.MIN_PERSON_SCORE && d.box.h >= FOLLOW.OTHER_PERSON_H; }

  function startFollow(label, box, now) {
    // unseenMoveAt: the first move we sent that the picture has not changed since (null: none pending)
    return { label, box, startedAt: now, lastSeenAt: now, holding: false, farTicks: 0, unseenMoveAt: null };
  }

  /**
   * One Follow tick. Pure: returns what to do and the next state; the caller sends it.
   *   st:  from startFollow / the previous tick
   *   inp: { now, dets: [{label, score, box}], detAt (capture time of those detections), frameAt (last time the picture changed) }
   * Returns { st, cmd: {vx, wz} | null, stop: bool, end: string | null, why }.
   * `stop` means send /api/stop now; `end` means the follow is over (always together with stop).
   */
  function followStep(st, inp) {
    const now = inp.now, F = FOLLOW;
    const finish = (why) => ({ st, cmd: null, stop: true, end: why, why });
    if (now - st.startedAt > F.MAX_MS) return finish("time limit (" + F.MAX_MS / 1000 + " s)");
    if (st.unseenMoveAt != null && inp.frameAt > st.unseenMoveAt) st = Object.assign({}, st, { unseenMoveAt: null });
    if (st.unseenMoveAt != null && now - st.unseenMoveAt > F.FROZEN_MS) return finish("video frozen");
    const fresh = now - inp.detAt <= F.STALE_MS;
    const dets = fresh ? inp.dets : [];
    const t = fresh ? match(dets, st.label, st.box) : null;
    if (!t) {
      if (now - st.lastSeenAt > F.LOST_MS) return finish(fresh ? "lost the " + st.label : "detection stalled");
      return { st, cmd: null, stop: false, end: null, why: "looking for the " + st.label };  // the last 0.4 s walk runs out by itself
    }
    for (const d of dets) {
      if (d !== t && personClose(d) && !partOfTarget(d.box, t.box)) return finish("someone else is close");
    }
    const next = Object.assign({}, st, { box: t.box, lastSeenAt: now });
    const size = closeness(st.label, t.box);
    let stop = false;
    if (!next.holding && size >= (isPerson(st.label) ? F.STOP_PERSON_H : F.STOP_OBJECT)) { next.holding = true; next.farTicks = 0; stop = true; }
    else if (next.holding) {
      next.farTicks = size < (isPerson(st.label) ? F.RESUME_PERSON_H : F.RESUME_OBJECT) ? (st.farTicks || 0) + 1 : 0;
      if (next.farTicks >= F.RESUME_TICKS) { next.holding = false; next.farTicks = 0; }
    }
    const b = bearingDeg(t.box.x + t.box.w / 2), ab = Math.abs(b);
    const wz = ab > F.TURN_DEADBAND_DEG ? Math.sign(b) * clamp(ab * F.WZ_PER_DEG, F.WZ_MIN, F.WZ_MAX) : 0;
    const vx = !next.holding && ab <= F.WALK_CONE_DEG ? F.VX : 0;
    const why = (next.holding ? "holding: " + st.label + " close" : vx ? "walking" : "") + (wz ? (vx || next.holding ? ", " : "") + "turning " + (b > 0 ? "left" : "right") : "") || "centred";
    if (stop || (!vx && !wz)) return { st: next, cmd: null, stop, end: null, why };
    if (next.unseenMoveAt == null) next.unseenMoveAt = now;
    return { st: next, cmd: { vx, wz: Math.round(wz * 100) / 100 }, stop: false, end: null, why };
  }

  const api = { FOLLOW, bearingDeg, lookTurnDeg, whereWords, roughDistance, iou, partOfTarget, match, personClose, startFollow, followStep };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.R1Follow = api;
})(typeof self !== "undefined" ? self : this);
