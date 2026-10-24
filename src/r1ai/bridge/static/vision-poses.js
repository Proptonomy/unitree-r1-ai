// Poses -> the robot's built-in gestures, in the browser: a faithful port of src/r1ai/mimic/poses.py
// (PoseClassifier, GestureTrigger) and the torso frame from retarget.py. The thresholds are the ones tuned on a real
// webcam run and documented in docs/robot.md ("Webcam poses -> gestures"); tests/js/pose-fixtures.json holds the
// Python classifier's labels for recorded landmark sequences, and tests/js/vision-poses.test.js checks this port
// gives the same ones. No DOM and no network.
// Landmarks: MediaPipe world landmarks, an array of 33 [x, y, z] (x right in the image, y down, z away), plus
// visibilities.
(function (root) {
  "use strict";

  const NOSE = 0, L_EAR = 7, R_EAR = 8, L_SHOULDER = 11, R_SHOULDER = 12, L_ELBOW = 13, R_ELBOW = 14, L_WRIST = 15, R_WRIST = 16;
  const L_HIP = 23, R_HIP = 24;
  const GESTURES = ["hands_up", "right_hand_up", "wave", "shake_hand", "clap", "hug"];
  const NEUTRAL = "neutral";

  // Thresholds in shoulder widths (about 0.35 m on an adult); see poses.py.
  const ABOVE_HEAD = 0.35, ABOVE_HEAD_BENT = 0.6, DOWN = -0.3, NEUTRAL_Z = -0.5, STILL = 0.3, WAVE_AMPLITUDE = 0.3;
  const CLAP_TOGETHER = 0.75, CLAP_FORWARD = 0.65, WAVE_MAX_RISE = 0.6, FOREARM_UP = 0.3;

  // -- small vector helpers (3-vectors as arrays)
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = (a) => Math.sqrt(dot(a, a));
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (v) => { const n = norm(v); return n > 1e-9 ? mul(v, 1 / n) : v; };

  /** The person's forward, left and up axes (x, y, z), in MediaPipe coordinates; null without both shoulders. */
  function torsoFrame(lm, vis, minVis) {
    if (vis[L_SHOULDER] < minVis || vis[R_SHOULDER] < minVis) return null;
    const y = unit(sub(lm[L_SHOULDER], lm[R_SHOULDER]));
    let up;
    if (vis[L_HIP] >= minVis && vis[R_HIP] >= minVis) up = sub(mul(add(lm[L_SHOULDER], lm[R_SHOULDER]), 0.5), mul(add(lm[L_HIP], lm[R_HIP]), 0.5));
    else up = [0, -1, 0];  // hips out of view (sitting at a laptop): assume upright
    const z = unit(sub(up, mul(y, dot(up, y))));
    const x = cross(y, z);
    return [x, y, z];  // axes; a point in the torso frame is [dot(v, x), dot(v, y), dot(v, z)]
  }

  function arm(s, e, w, visible) {
    const length = norm(sub(e, s)) + norm(sub(w, e));
    return { shoulder: s, elbow: e, wrist: w, visible, length, straightness: norm(sub(w, s)) / Math.max(length, 1e-6) };
  }

  /** Arms keyed by the ROBOT's side, in torso coordinates / shoulder widths, plus the head height; or null. */
  function frame(lm, vis, opts) {
    const rot = torsoFrame(lm, vis, opts.minVisibility);
    if (!rot) return null;
    const origin = mul(add(lm[L_SHOULDER], lm[R_SHOULDER]), 0.5);
    const width = norm(sub(lm[L_SHOULDER], lm[R_SHOULDER]));
    if (width < 1e-3) return null;
    const p = (i) => {
      const d = sub(lm[i], origin), v = [dot(d, rot[0]) / width, dot(d, rot[1]) / width, dot(d, rot[2]) / width];
      return opts.mirror ? [v[0], -v[1], v[2]] : v;
    };
    const human = { left: [L_SHOULDER, L_ELBOW, L_WRIST], right: [R_SHOULDER, R_ELBOW, R_WRIST] };
    const arms = {};
    for (const robotSide of ["left", "right"]) {
      const side = !opts.mirror ? robotSide : (robotSide === "left" ? "right" : "left");
      const [s, e, w] = human[side];
      arms[robotSide] = arm(p(s), p(e), p(w), Math.min(vis[e], vis[w]) >= opts.minVisibility);
    }
    let head = 0.5;
    if (vis[NOSE] >= opts.minVisibility) head = p(NOSE)[2];
    else if (Math.min(vis[L_EAR], vis[R_EAR]) >= opts.minVisibility) head = (p(L_EAR)[2] + p(R_EAR)[2]) / 2;
    return { arms, head };
  }

  /** Forearm pointing up rather than sideways or down, as in a wave (even a low, forward one). */
  function upright(a) { const fore = sub(a.wrist, a.elbow); return fore[2] > FOREARM_UP * norm(fore); }

  /** Direction changes of a 1-D signal, ignoring wiggles smaller than `amplitude` (hysteresis). */
  function reversals(ys, amplitude) {
    if (!ys.length) return 0;
    let lo = ys[0], hi = ys[0], ext = ys[0], direction = 0, count = 0;
    for (let i = 1; i < ys.length; i++) {
      const y = ys[i];
      if (direction === 0) {
        lo = Math.min(lo, y); hi = Math.max(hi, y);
        if (y - lo >= amplitude) { direction = 1; ext = y; }
        else if (hi - y >= amplitude) { direction = -1; ext = y; }
      } else if (direction * (y - ext) > 0) ext = y;  // still going the same way
      else if (Math.abs(y - ext) >= amplitude) { direction = -direction; ext = y; count++; }
    }
    return count;
  }

  const ptp = (xs) => Math.max(...xs) - Math.min(...xs);

  /**
   * Per-frame pose label: a gesture name, "neutral", or null (unclear). Options as in poses.py, plus two for the
   * robot's camera (defaults = poses.py, a 30 fps webcam ~2 m away):
   * - smooth: frames in the wave's moving average (3). At 7-15 fps a 2 Hz wave has 2-4 frames per swing and
   *   3 frames would flatten it, so the robot camera passes 1.
   * - waveAmplitude: the sideways swing per reversal, in shoulder widths (0.3). People 3 m away on the fisheye are
   *   ~150 px tall and the pose model sees a smaller swing than a webcam does (see vision-overlay.js).
   */
  class PoseClassifier {
    constructor(opts) {
      this.opts = Object.assign({ mirror: false, minVisibility: 0.5, stillWindowS: 0.5, waveWindowS: 1.5, clapWindowS: 0.4, smooth: 3, waveAmplitude: WAVE_AMPLITUDE, waveReversals: 2 }, opts || {});
      this.hist = [];
    }
    reset() { this.hist = []; }
    update(lm, vis, now) {
      const got = frame(lm, vis, this.opts);
      if (!got) { this.hist = []; return null; }  // person lost: motion history no longer means anything
      this.hist.push([now, got.arms]);
      const keep = Math.max(this.opts.stillWindowS, this.opts.waveWindowS, this.opts.clapWindowS);
      while (this.hist.length && now - this.hist[0][0] > keep) this.hist.shift();
      return this._label(got.arms, got.head, now);
    }
    _window(now, seconds) {  // frames from the last `seconds`; empty unless the history really covers that span
      if (!this.hist.length || now - this.hist[0][0] < seconds * 0.8) return [];
      return this.hist.filter(([t]) => now - t <= seconds).map(([, a]) => a);
    }
    _still(side, now) {
      const frames = this._window(now, this.opts.stillWindowS);
      if (frames.length < 3) return false;
      const w = frames.map((f) => f[side].wrist);
      const avg = [];
      for (let i = 0; i + 2 < w.length; i++) avg.push([0, 1, 2].map((k) => (w[i][k] + w[i + 1][k] + w[i + 2][k]) / 3));
      return [0, 1, 2].every((k) => ptp(avg.map((v) => v[k])) < STILL);
    }
    _waving(side, now) {
      const frames = this._window(now, this.opts.waveWindowS);
      if (frames.length < 6) return false;
      const raised = frames.map((f) => f[side].visible && f[side].wrist[2] > 0 && upright(f[side]));
      if (raised.filter(Boolean).length < 0.7 * frames.length) return false;
      // the hand relative to the elbow, so body sway and shoulder jitter mostly cancel; then a short moving average
      let ys = frames.filter((f, i) => raised[i]).map((f) => f[side].wrist[1] - f[side].elbow[1]);
      const zs = frames.filter((f, i) => raised[i]).map((f) => f[side].wrist[2]);
      if (ptp(zs) > WAVE_MAX_RISE) return false;  // the hand is going up or down (raising the arms), not waving
      const n = this.opts.smooth;
      if (n === "median3") {  // keeps a 2-frame alternation (a fast wave at a low frame rate), drops one-frame jitter
        const out = [];
        for (let i = 0; i + 3 <= ys.length; i++) out.push([ys[i], ys[i + 1], ys[i + 2]].sort((a, b) => a - b)[1]);
        ys = out;
      } else if (n > 1) {
        const out = [];
        for (let i = 0; i + n <= ys.length; i++) { let s = 0; for (let k = 0; k < n; k++) s += ys[i + k]; out.push(s / n); }
        ys = out;
      }
      return reversals(ys, this.opts.waveAmplitude) >= this.opts.waveReversals;
    }
    _clapping(now) {
      let frames = this._window(now, this.opts.clapWindowS);
      if (!frames.length) frames = [this.hist[this.hist.length - 1][1]];
      const d = Math.min(...frames.map((f) => norm(sub(f.left.wrist, f.right.wrist))));
      return d < CLAP_TOGETHER;
    }
    _label(arms, head, now) {
      const left = arms.left, right = arms.right, bothVisible = left.visible && right.visible;
      const aboveHead = (a) => { const high = a.wrist[2] - head; return a.visible && (high > ABOVE_HEAD_BENT || (high > ABOVE_HEAD && a.straightness > 0.9)); };
      // an unseen wrist counts by MediaPipe's guess, but the elbow must agree (a hand raised out of the top of the frame is not "down")
      const down = (a) => a.wrist[2] < DOWN && a.elbow[2] < 0;

      if (this._waving("left", now) || this._waving("right", now)) return "wave";
      if (aboveHead(left) && aboveHead(right)) return this._still("left", now) && this._still("right", now) ? "hands_up" : null;
      if (aboveHead(right) && down(left)) return this._still("right", now) ? "right_hand_up" : null;
      if (aboveHead(left) && down(right)) return null;  // there is no left_hand_up gesture
      if (bothVisible && [left, right].every((a) => Math.abs(a.wrist[1]) > 1.5 && Math.abs(a.wrist[2]) < 0.6 && a.straightness > 0.8)) {
        return this._still("left", now) && this._still("right", now) ? "hug" : null;
      }
      const inFront = [left, right].every((a) => a.wrist[0] > CLAP_FORWARD && a.wrist[2] > -1.2 && a.wrist[2] < 0.4);
      const ownSide = left.wrist[1] > 0.05 && right.wrist[1] < -0.05;  // crossed arms put the wrists in the middle
      if (bothVisible && inFront && ownSide) {
        if (norm(sub(left.wrist, right.wrist)) < 1.2 && this._clapping(now)) return "clap";
      }
      for (const [side, other] of [["right", "left"], ["left", "right"]]) {
        const a = arms[side], b = arms[other];
        const reach = a.visible && a.wrist[0] > 0.6 * a.length && a.straightness > 0.8 && a.wrist[2] > -1.0 && a.wrist[2] < 0.25;
        if (reach && down(b) && b.wrist[0] < 0.4 * b.length) return this._still(side, now) ? "shake_hand" : null;
      }
      if (left.wrist[2] < NEUTRAL_Z && right.wrist[2] < NEUTRAL_Z && down(left) && down(right)) return NEUTRAL;
      return null;
    }
  }

  /** Debounce + cooldown + back-to-neutral (poses.py GestureTrigger). Feed it one label per frame with its time. */
  class GestureTrigger {
    constructor(o) {
      o = Object.assign({ allowed: GESTURES, holdS: 0.8, waveHoldS: 0.4, cooldownS: 8.0, neutralS: 0.3, graceS: 0.25 }, o || {});
      this.allowed = new Set(o.allowed);
      Object.assign(this, { holdS: o.holdS, waveHoldS: o.waveHoldS, cooldownS: o.cooldownS, neutralS: o.neutralS, graceS: o.graceS });
      this.candidate = null; this.since = 0; this.lastSeen = 0;
      this.cooldownUntil = -Infinity; this.neutralSince = null; this.fired = new Set();
    }
    _hold(name) { return name === "wave" ? this.waveHoldS : this.holdS; }
    /** The gesture to send now, or null. */
    update(label, now) {
      if (label === NEUTRAL) {
        if (this.neutralSince == null) this.neutralSince = now;
        if (now - this.neutralSince >= this.neutralS) this.fired.clear();
      } else this.neutralSince = null;
      const gesture = GESTURES.includes(label) ? label : null;
      if (gesture != null) {
        if (gesture !== this.candidate) { this.candidate = gesture; this.since = now; }
        this.lastSeen = now;
      } else if (this.candidate != null && now - this.lastSeen > this.graceS) this.candidate = null;  // brief dropouts are forgiven
      const g = this.candidate;
      if (g == null || gesture !== g || this.fired.has(g) || !this.allowed.has(g) || now < this.cooldownUntil) return null;
      if (now - Math.max(this.since, this.cooldownUntil) < this._hold(g)) return null;
      this.cooldownUntil = now + this.cooldownS;
      this.fired.add(g);
      this.candidate = null;
      return g;
    }
    /** Extend the cooldown (e.g. while the robot hasn't answered the last gesture yet). */
    holdOff(until) { this.cooldownUntil = Math.max(this.cooldownUntil, until); }
    status(now) {
      const g = this.candidate;
      let progress = 0;
      if (g != null && !this.fired.has(g) && now >= this.cooldownUntil) progress = Math.min(1, (now - Math.max(this.since, this.cooldownUntil)) / this._hold(g));
      return { candidate: g, progress, cooldownLeft: Math.max(0, this.cooldownUntil - now), blocked: g != null && this.fired.has(g), allowed: g != null && this.allowed.has(g) };
    }
  }

  const api = { GESTURES, NEUTRAL, torsoFrame, frame, upright, reversals, PoseClassifier, GestureTrigger };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.R1Poses = api;
})(typeof self !== "undefined" ? self : this);
