// Pure logic for the viewer's object overlay: merging the two detection passes, bearing, re-finding a clicked object,
// and the Follow decision.
// No DOM and no network, so node can test it (tests/js/vision-follow.test.js). Boxes are {x, y, w, h} in 0..1 of the frame.
(function (root) {
  "use strict";

  const FOLLOW = {
    // Head camera horizontal field of view. APPROXIMATE: a fisheye, and we treat angle as linear in x.
    HFOV_DEG: 146,
    LOOK_MAX_DEG: 60,       // Look at turns at most this much per command
    TURN_DEADBAND_DEG: 8,   // closer to straight ahead than this: no turning
    WALK_CONE_DEG: 28,      // walk forward while steering if target is within this cone (was 15: avoids stop-and-go)
    // Closeness by box height (fraction of the frame). On the robot's photos (2026-10-24, fisheye, camera ~1.2 m up)
    // a standing person ~3.5 m away is ~0.40 tall, ~2.5-3 m ~0.50, ~2 m ~0.63, within ~1.5 m 0.8-1.0.
    STOP_PERSON_H: 0.45,    // target person this tall: stop and hold (~3 m, well before the 1.5 m rule)
    RESUME_PERSON_H: 0.36,  // walk again only once they are this small again (moved away)...
    RESUME_TICKS: 2,        // ...for this many ticks in a row, so a flickering box never restarts the walk
    // Dogs and cats are small, so their distance comes from where the box meets the floor (its bottom edge). Venue
    // sim, a 0.42 m dog: bottom 0.86 at ~1 m, 0.71 at 1.4 m, 0.61 at 1.9 m, 0.55 at 2.4 m; under ~0.6 m away it is
    // below the picture altogether.
    STOP_ANIMAL_BOTTOM: 0.68,   // ~1.5 m: stop for a followed animal, and end a follow when any other one is this close
    RESUME_ANIMAL_BOTTOM: 0.6,  // ~2 m
    STOP_OBJECT: 0.5,       // other targets: stop when the larger side of the box reaches this...
    STOP_OBJECT_BOTTOM: 0.75,  // ...or its bottom edge (on the floor ~1.2 m away) does
    RESUME_OBJECT: 0.4, RESUME_OBJECT_BOTTOM: 0.68,
    OTHER_PERSON_H: 0.56,   // any OTHER person this tall (~1.9 m away) ends the follow (was 0.45 ~3 m, which tripped on bystanders in a room)
    MIN_PERSON_SCORE: 0.15, // people counted for "someone close": low on purpose (fisheye people often score 0.15-0.4)
    LOST_MS: 1350,          // target not seen this long: stop and end
    STALE_MS: 900,          // detections older than this are not trusted (detector or video stalled)
    FROZEN_MS: 1950,        // we kept sending moves but the picture has not changed this long: stop and end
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

  /**
   * Continuous distance estimate (metres) for path planning: fuses box height (for people) with the floor-contact
   * bottom edge y+h through the R1's 1.05 m high, 20° downward-pitched camera.
   */
  function estimateDistanceM(label, box) {
    if (!box) return 2.5;
    const bottom = clamp(box.y + box.h, 0.35, 0.99);
    // Floor ray depression angle below horizon (~0.36 in image y is the horizon)
    const depRad = Math.max(0.08, (bottom - 0.34) * 1.15);
    const dFloor = clamp(1.05 / Math.tan(depRad), 0.7, 12.0);
    if (isPerson(label) && box.h > 0.05) {
      const dHeight = clamp(1.35 / box.h, 0.8, 12.0);
      // When feet are visible inside the frame (bottom < 0.94), fuse height and floor contact
      const d = bottom < 0.94 ? 0.65 * dHeight + 0.35 * dFloor : dHeight;
      return Math.round(d * 100) / 100;
    }
    return Math.round(dFloor * 100) / 100;
  }

  /** Cosine similarity (0..1) between two normalized RGB/HSV histograms captured from bounding boxes. */
  function sigSimilarity(a, b) {
    if (!a || !b || a.length !== b.length) return 1.0;
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    return na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 1.0;
  }

  function iou(a, b) {
    const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
    const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
    const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
    const union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  /** The detection that is most likely the same object as `last` (same label; overlap + appearance, else nearest predicted centre), or null. */
  function match(dets, label, last, vel, targetSig) {
    let best = null, bestScore = 0.12;
    for (const d of dets) {
      if (d.label !== label) continue;
      const v = iou(d.box, last);
      const sim = targetSig && d.sig ? sigSimilarity(targetSig, d.sig) : 1.0;
      if (v > 0.05 && sim >= 0.55 && v * (0.7 + 0.3 * sim) > bestScore) {
        best = d;
        bestScore = v * (0.7 + 0.3 * sim);
      }
    }
    if (best) return best;
    let bestDist = 0.28;
    const vx = (vel && vel.vx) || 0, vy = (vel && vel.vy) || 0;
    const cx = last.x + last.w / 2 + vx, cy = last.y + last.h / 2 + vy;
    for (const d of dets) {
      if (d.label !== label) continue;
      const sim = targetSig && d.sig ? sigSimilarity(targetSig, d.sig) : 1.0;
      if (sim < 0.5) continue;
      const dist = Math.hypot(d.box.x + d.box.w / 2 - cx, d.box.y + d.box.h / 2 - cy) / (0.6 + 0.4 * sim);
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
  const isAnimal = (label) => label === "dog" || label === "cat";
  /** [close now, far enough to walk again] for the followed object. */
  function nearFar(label, box) {
    const F = FOLLOW, bottom = box.y + box.h, big = Math.max(box.w, box.h);
    if (isPerson(label)) return [box.h >= F.STOP_PERSON_H, box.h < F.RESUME_PERSON_H];
    if (isAnimal(label)) return [bottom >= F.STOP_ANIMAL_BOTTOM, bottom < F.RESUME_ANIMAL_BOTTOM];
    return [big >= F.STOP_OBJECT || bottom >= F.STOP_OBJECT_BOTTOM, big < F.RESUME_OBJECT && bottom < F.RESUME_OBJECT_BOTTOM];
  }
  /** A person close enough that nothing should walk toward them. */
  function personClose(d) { return isPerson(d.label) && d.score >= FOLLOW.MIN_PERSON_SCORE && d.box.h >= FOLLOW.OTHER_PERSON_H; }
  /** A dog or cat about 1.5 m away or closer (the robot must not walk on). */
  function animalClose(d) { return isAnimal(d.label) && d.score >= 0.2 && d.box.y + d.box.h >= FOLLOW.STOP_ANIMAL_BOTTOM; }

  function buildPathPlan(bearing_deg, distance_m, turnGain, vxGain) {
    const rad = (bearing_deg * Math.PI) / 180;
    const tx = Math.round(distance_m * Math.cos(rad) * 100) / 100;
    const ty = Math.round(distance_m * Math.sin(rad) * 100) / 100;
    // Smooth pursuit curve from robot (0,0) to target (tx, ty) in robot body frame (x forward, y left)
    const waypoints = [
      { x: 0, y: 0 },
      { x: Math.round(tx * 0.35 * 100) / 100, y: Math.round(ty * 0.2 * 100) / 100 },
      { x: Math.round(tx * 0.7 * 100) / 100, y: Math.round(ty * 0.6 * 100) / 100 },
      { x: tx, y: ty },
    ];
    return {
      bearing_deg: Math.round(bearing_deg * 10) / 10,
      distance_m,
      target_xy: [tx, ty],
      turn_gain: Math.round(turnGain * 100) / 100,
      vx_gain: Math.round(vxGain * 100) / 100,
      waypoints,
    };
  }

  function startFollow(label, box, now, sig) {
    // unseenMoveAt: the first move we sent that the picture has not changed since (null: none pending)
    const b0 = bearingDeg(box.x + box.w / 2);
    const d0 = estimateDistanceM(label, box);
    return {
      label,
      box,
      sig: sig || null,
      vel: { vx: 0, vy: 0 },
      missedTicks: 0,
      startedAt: now,
      lastSeenAt: now,
      lastStepAt: now,
      lastCmd: null,
      turnGain: 1.0,
      vxGain: 1.0,
      path: buildPathPlan(b0, d0, 1.0, 1.0),
      holding: false,
      farTicks: 0,
      unseenMoveAt: null,
    };
  }

  /**
   * One Follow tick. Pure: returns what to do and the next state; the caller sends it.
   *   st:  from startFollow / the previous tick
   *   inp: { now, dets: [{label, score, box, sig?}], detAt (capture time of those detections), frameAt (last time the picture changed), aiBox? }
   * Returns { st, cmd: {vx, wz} | null, stop: bool, end: string | null, why }.
   * `stop` means send /api/stop now; `end` means the follow is over (always together with stop).
   */
  function followStep(st, inp) {
    const now = inp.now, F = FOLLOW;
    const dtS = clamp((now - (st.lastStepAt || now)) / 1000, 0.05, 1.0);
    const finish = (why) => ({ st, cmd: null, stop: true, end: why, why });
    if (now - st.startedAt > F.MAX_MS) return finish("time limit (" + F.MAX_MS / 1000 + " s)");
    if (st.unseenMoveAt != null && inp.frameAt > st.unseenMoveAt) st = Object.assign({}, st, { unseenMoveAt: null });
    if (st.unseenMoveAt != null && now - st.unseenMoveAt > F.FROZEN_MS) return finish("video frozen");
    const fresh = now - inp.detAt <= F.STALE_MS;
    const dets = fresh ? inp.dets : [];

    // Predict where the box shifted in image x due to our own commanded turn since the last tick
    const cmdTurnDeg = st.lastCmd && st.lastCmd.wz ? (st.lastCmd.wz * dtS * 180 / Math.PI) * (st.turnGain || 1.0) : 0;
    const predVel = {
      vx: ((st.vel && st.vel.vx) || 0) + cmdTurnDeg / F.HFOV_DEG,
      vy: (st.vel && st.vel.vy) || 0,
    };
    let t = fresh ? match(dets, st.label, st.box, predVel, st.sig) : null;
    // If local detector missed the box, fall back to the AI model's target box if fresh
    if (!t && inp.aiBox) {
      t = { label: st.label, score: 0.8, box: inp.aiBox };
    }
    if (!t) {
      if (now - st.lastSeenAt > F.LOST_MS) return finish(fresh ? "lost the " + st.label : "detection stalled");
      const missed = (st.missedTicks || 0) + 1;
      const nextLost = Object.assign({}, st, { missedTicks: missed, vel: { vx: 0, vy: 0 }, lastStepAt: now, lastCmd: null });
      // If the target was near the left/right edge when lost, gently turn toward that side on tick 2+ to re-acquire
      const lastB = bearingDeg(st.box.x + st.box.w / 2);
      if (missed >= 2 && Math.abs(lastB) > F.TURN_DEADBAND_DEG && !st.holding) {
        const wz = Math.sign(lastB) * F.WZ_MIN;
        nextLost.lastCmd = { vx: 0, wz };
        return { st: nextLost, cmd: { vx: 0, wz: Math.round(wz * 100) / 100 }, stop: false, end: null, why: "re-acquiring " + st.label + " (" + (lastB > 0 ? "left" : "right") + ")" };
      }
      return { st: nextLost, cmd: null, stop: false, end: null, why: "looking for the " + st.label };  // the last 0.4 s walk runs out by itself
    }
    for (const d of dets) {
      if (d !== t && personClose(d) && !partOfTarget(d.box, t.box)) return finish("someone else is close");
      if (d !== t && animalClose(d) && !partOfTarget(d.box, t.box)) return finish("an animal is close");
    }
    const prevCx = st.box.x + st.box.w / 2, prevCy = st.box.y + st.box.h / 2;
    const curCx = t.box.x + t.box.w / 2, curCy = t.box.y + t.box.h / 2;
    const prevB = bearingDeg(prevCx), prevD = estimateDistanceM(st.label, st.box);
    const b = bearingDeg(curCx), dNow = estimateDistanceM(st.label, t.box);

    // Online calibration: compare measured visual bearing/distance change against what our last command should have produced
    let turnGain = st.turnGain || 1.0;
    let vxGain = st.vxGain || 1.0;
    if (st.lastCmd && Math.abs(st.lastCmd.wz) >= 0.2 && dtS >= 0.15) {
      const expectedShiftDeg = (st.lastCmd.wz * dtS * 180) / Math.PI;
      const measuredShiftDeg = prevB - b; // turning left (+wz) reduces positive left bearing
      if (expectedShiftDeg * measuredShiftDeg > 0 && Math.abs(expectedShiftDeg) >= 2.5) {
        const obsGain = clamp(measuredShiftDeg / expectedShiftDeg, 0.55, 1.55);
        turnGain = 0.8 * turnGain + 0.2 * obsGain;
      }
    }
    if (st.lastCmd && st.lastCmd.vx >= 0.2 && dtS >= 0.15) {
      const expectedStepM = st.lastCmd.vx * dtS;
      const measuredStepM = prevD - dNow;
      if (measuredStepM > 0.02 && expectedStepM > 0.05) {
        const obsVxGain = clamp(measuredStepM / expectedStepM, 0.5, 1.5);
        vxGain = 0.85 * vxGain + 0.15 * obsVxGain;
      }
    }

    const vel = { vx: clamp((curCx - prevCx) * 0.5, -0.12, 0.12), vy: clamp((curCy - prevCy) * 0.5, -0.12, 0.12) };
    const path = buildPathPlan(b, dNow, turnGain, vxGain);
    const next = Object.assign({}, st, {
      box: t.box,
      sig: t.sig || st.sig || null,
      vel,
      missedTicks: 0,
      lastSeenAt: now,
      lastStepAt: now,
      turnGain,
      vxGain,
      path,
    });
    let stop = false;
    const [near, far] = nearFar(st.label, t.box);
    if (!next.holding && near) { next.holding = true; next.farTicks = 0; stop = true; }
    else if (next.holding) {
      next.farTicks = far ? (st.farTicks || 0) + 1 : 0;
      if (next.farTicks >= F.RESUME_TICKS) { next.holding = false; next.farTicks = 0; }
    }
    const ab = Math.abs(b);
    // Apply calibrated turn gain so an under-turning or over-turning robot converges smoothly without zig-zagging
    const rawWz = ab > F.TURN_DEADBAND_DEG ? Math.sign(b) * (ab * F.WZ_PER_DEG) / clamp(turnGain, 0.7, 1.4) : 0;
    const wz = ab > F.TURN_DEADBAND_DEG ? Math.sign(b) * clamp(Math.abs(rawWz), F.WZ_MIN, F.WZ_MAX) : 0;
    const vx = !next.holding && ab <= F.WALK_CONE_DEG ? F.VX : 0;
    const why = (next.holding ? "holding: " + st.label + " close" : vx ? "walking" : "") + (wz ? (vx || next.holding ? ", " : "") + "turning " + (b > 0 ? "left" : "right") : "") || "centred";
    if (stop || (!vx && !wz)) {
      next.lastCmd = null;
      return { st: next, cmd: null, stop, end: null, why };
    }
    if (next.unseenMoveAt == null) next.unseenMoveAt = now;
    const cmd = { vx, wz: Math.round(wz * 100) / 100 };
    next.lastCmd = cmd;
    return { st: next, cmd, stop: false, end: null, why };
  }


  function overlap(a, b) {  // [IoU, share of a inside b]
    const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
    const i = w > 0 && h > 0 ? w * h : 0;
    return [i / (a.w * a.h + b.w * b.h - i || 1), i / (a.w * a.h || 1)];
  }

  /**
   * Detections from the whole frame and from the 2x centre crop (already in whole-frame coordinates) as one list:
   * the same thing found twice keeps the higher score; a centre box cut by the crop's edge keeps the whole-frame
   * box's shape; a new cut box counts only from 0.3.
   */
  function mergePasses(full, centre, c) {
    const out = full.slice(), e = 0.005;
    for (const d of centre) {
      // a box cut by the edge of the centre crop is only part of the thing: keep the whole-frame box's shape
      const cut = d.box.x <= c.x + e || d.box.y <= c.y + e || d.box.x + d.box.w >= c.x + c.w - e || d.box.y + d.box.h >= c.y + c.h - e;
      const i = out.findIndex((f) => { const [iou, inside] = overlap(d.box, f.box); return f.label === d.label && (iou > 0.4 || inside > 0.7); });
      if (i >= 0) { if (d.score > out[i].score) out[i] = cut ? Object.assign({}, out[i], { score: d.score }) : d; }
      else if (!cut || d.score >= 0.3) out.push(d);
    }
    return out;
  }

  /**
   * What the overlay draws: detections turned into steady tracks. Raw boxes shift a few pixels and their scores
   * wobble around the threshold every frame (and the centre pass finds some only now and then), so drawn as they come
   * they blink and jump. A detection that overlaps last frame's track of the same class moves that track part of the
   * way (a little for jitter, most of the way for a real move) and its score is averaged. A new track shows after
   * SHOW_AFTER frames in a row (at once from SHOW_AT), stays while its averaged score is above KEEP_FRAC of its
   * threshold, and is kept, marked held, for KEEP_MS after it was last seen. need(d) is the class's threshold.
   * Only for drawing: Follow and the "close" checks use the raw detections.
   */
  const VIEW = { SHOW_AFTER: 2, SHOW_AT: 0.6, KEEP_FRAC: 0.8, KEEP_MS: 800, MATCH_IOU: 0.3, JITTER_IOU: 0.75 };
  const lerpBox = (b, n, a) => ({ x: b.x + (n.x - b.x) * a, y: b.y + (n.y - b.y) * a, w: b.w + (n.w - b.w) * a, h: b.h + (n.h - b.h) * a });
  function smoothView(tracks, dets, t, need) {
    const free = new Set(tracks), next = [];
    const cands = dets.filter((d) => d.score >= VIEW.KEEP_FRAC * need(d)).sort((a, b) => b.score - a.score);
    for (const d of cands) {
      let best = null, bestIou = VIEW.MATCH_IOU;
      for (const k of free) {
        const o = k.label === d.label ? iou(k.box, d.box) : 0;
        if (o > bestIou) { best = k; bestIou = o; }
      }
      if (best) {
        free.delete(best);
        const a = bestIou >= VIEW.JITTER_IOU ? 0.3 : 0.75;
        next.push(Object.assign({}, best, { box: lerpBox(best.box, d.box, a), score: best.score + (d.score - best.score) * 0.5, hits: best.hits + 1, seenAt: t, held: false }));
      } else if (d.score >= need(d)) {
        next.push({ label: d.label, score: d.score, box: Object.assign({}, d.box), hits: 1, seenAt: t, on: false, held: false });
      }
    }
    for (const k of free) if (k.on && t - k.seenAt <= VIEW.KEEP_MS) next.push(Object.assign({}, k, { held: true }));
    for (const k of next) {
      if (!k.on && (k.hits >= VIEW.SHOW_AFTER || k.score >= VIEW.SHOW_AT)) k.on = true;
      else if (k.on && k.score < VIEW.KEEP_FRAC * need(k)) k.on = false;
    }
    return next.filter((k) => k.on || !k.held);
  }

  const api = { FOLLOW, VIEW, smoothView, overlap, mergePasses, bearingDeg, lookTurnDeg, whereWords, roughDistance, estimateDistanceM, sigSimilarity, buildPathPlan, iou, partOfTarget, match, personClose, animalClose, startFollow, followStep };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.R1Follow = api;
})(typeof self !== "undefined" ? self : this);
