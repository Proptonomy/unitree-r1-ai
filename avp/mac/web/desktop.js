// Playing with no headset: keyboard and mouse stand in for a person's head and hands. It sends what a headset's page sends, to the same /pose, so the robot and the tasks can't tell
// any difference in how they run. What's made up is the person: one hand shape, no real motion. The page says so, and a recording says so.
import * as THREE from "three";

// A relaxed left hand: joints from the wrist, x right, y up, z back. WebXR's 25, in its order. The right mirrors x. (avp/tests/test_xr_server.py's, from an emulated headset, close to real ones.)
const LEFT_HAND = [
  [0, 0, 0], [0.038, -0.001, -0.03], [0.065, -0.002, -0.049], [0.092, 0.001, -0.068], [0.111, 0.002, -0.084],
  [0.029, 0.007, -0.03], [0.049, 0.037, -0.078], [0.065, 0.053, -0.108], [0.075, 0.058, -0.13], [0.083, 0.062, -0.15],
  [0.013, 0.01, -0.031], [0.028, 0.044, -0.08], [0.035, 0.066, -0.117], [0.039, 0.072, -0.143], [0.042, 0.078, -0.167],
  [-0.005, 0.014, -0.035], [0.008, 0.04, -0.081], [0.009, 0.062, -0.113], [0.011, 0.071, -0.138], [0.015, 0.078, -0.161],
  [-0.013, 0.012, -0.038], [-0.012, 0.031, -0.08], [-0.017, 0.048, -0.105], [-0.02, 0.053, -0.125], [-0.02, 0.059, -0.145],
];
const THUMB_TIP = 4, INDEX_TIP = 9;
// retarget.Geometry: where Mapper puts a person's shoulders. Hands here are kept relative to that point, so they land one to one on the robot's.
const NECK_DOWN = 0.08, NECK_BACK = 0.09, SHOULDER_DOWN = 0.12, SHOULDER_BACK = 0.10;
const MOVE_SPEED = 1.0, LOOK = 0.0022, HAND_MOUSE = 0.0012, HAND_KEYS = 0.45, TURN_KEYS = 1.4;
const REST = { left: { s: -0.22, u: -0.3, f: 0.12 }, right: { s: 0.22, u: -0.3, f: 0.12 } };
const LIMIT = { s: 0.5, uLo: -0.55, uHi: 0.4, fLo: -0.1, fHi: 0.55 };

const v = new THREE.Vector3(), q = new THREE.Quaternion(), e = new THREE.Euler(0, 0, 0, "YXZ");

export class Desktop {
  constructor(camera, dom) {
    this.camera = camera;
    this.dom = dom;
    this.active = false;
    this.x = 0; this.z = 0; this.yaw = 0; this.pitch = -0.12;
    this.neckY = 1.52; this.crouch = 0;
    this.hands = { left: { ...REST.left, closed: 0, latch: false }, right: { ...REST.right, closed: 0, latch: false } };
    this.side = "right";
    this.tilt = 0.25;
    this.keys = new Set();
    this.mouseHand = false;
    this.pinchHeld = false;
    this.listeners = [];
  }

  on(target, name, fn, opts) { target.addEventListener(name, fn, opts); this.listeners.push([target, name, fn, opts]); }

  start() {
    if (this.active) return;
    this.active = true;
    const { dom } = this;
    this.on(window, "keydown", (ev) => {
      if (ev.target instanceof HTMLSelectElement || ev.target instanceof HTMLInputElement) return;
      this.keys.add(ev.code);
      if (ev.code === "Tab") { ev.preventDefault(); this.side = this.side === "left" ? "right" : "left"; }
      if (ev.code === "KeyG" && !ev.repeat) { const h = this.hands[this.side]; h.latch = !h.latch; }
      if (ev.code === "KeyH" && !ev.repeat) { Object.assign(this.hands[this.side], REST[this.side]); }
      if (ev.code.startsWith("Arrow") || ev.code === "Space") ev.preventDefault();
    });
    this.on(window, "keyup", (ev) => this.keys.delete(ev.code));
    this.on(window, "blur", () => { this.keys.clear(); this.mouseHand = this.pinchHeld = false; });
    this.on(dom, "contextmenu", (ev) => ev.preventDefault());
    this.on(dom, "mousedown", (ev) => {
      if (document.pointerLockElement !== dom) dom.requestPointerLock?.()?.catch?.(() => {});
      if (ev.button === 0) this.pinchHeld = true;
      if (ev.button === 2) this.mouseHand = true;
    });
    this.on(window, "mouseup", (ev) => { if (ev.button === 0) this.pinchHeld = false; if (ev.button === 2) this.mouseHand = false; });
    this.on(window, "mousemove", (ev) => {
      if (document.pointerLockElement !== dom && !ev.buttons) return;      // not captured: only a drag counts, or a mouse crossing the menu would turn your head
      const h = this.hands[this.side];
      if (this.mouseHand) {
        h.s = THREE.MathUtils.clamp(h.s + ev.movementX * HAND_MOUSE, -LIMIT.s, LIMIT.s);
        h.u = THREE.MathUtils.clamp(h.u - ev.movementY * HAND_MOUSE, LIMIT.uLo, LIMIT.uHi);
      } else {
        this.yaw -= ev.movementX * LOOK;
        this.pitch = THREE.MathUtils.clamp(this.pitch - ev.movementY * LOOK, -1.35, 1.2);
      }
    });
    this.on(dom, "wheel", (ev) => { const h = this.hands[this.side]; h.f = THREE.MathUtils.clamp(h.f - ev.deltaY * 0.0006, LIMIT.fLo, LIMIT.fHi); ev.preventDefault(); }, { passive: false });
  }

  stop() {
    this.active = false;
    for (const [t, n, f, o] of this.listeners) t.removeEventListener(n, f, o);
    this.listeners = [];
    this.keys.clear();
    if (document.pointerLockElement === this.dom) document.exitPointerLock?.();
  }

  // One step of the person. dt in seconds.
  update(dt) {
    const k = this.keys, has = (c) => k.has(c);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const ahead = (has("KeyW") ? 1 : 0) - (has("KeyS") ? 1 : 0), right = (has("KeyD") ? 1 : 0) - (has("KeyA") ? 1 : 0);
    const speed = MOVE_SPEED * (has("ShiftLeft") || has("ShiftRight") ? 0.4 : 1) * (ahead && right ? 0.71 : 1);
    this.x += (-sy * ahead + cy * right) * speed * dt;
    this.z += (-cy * ahead - sy * right) * speed * dt;
    this.yaw += ((has("KeyJ") ? 1 : 0) - (has("KeyL") ? 1 : 0)) * TURN_KEYS * dt;
    this.pitch = THREE.MathUtils.clamp(this.pitch + ((has("KeyI") ? 1 : 0) - (has("KeyK") ? 1 : 0)) * TURN_KEYS * dt, -1.35, 1.2);
    const wantCrouch = has("KeyC") ? 0.2 : 0;
    this.crouch += THREE.MathUtils.clamp(wantCrouch - this.crouch, -0.4 * dt, 0.4 * dt);
    this.tilt = THREE.MathUtils.clamp(this.tilt + ((has("KeyF") ? 1 : 0) - (has("KeyR") ? 1 : 0)) * 1.2 * dt, -0.6, 1.5);
    const h = this.hands[this.side];
    h.s = THREE.MathUtils.clamp(h.s + ((has("ArrowRight") ? 1 : 0) - (has("ArrowLeft") ? 1 : 0)) * HAND_KEYS * dt, -LIMIT.s, LIMIT.s);
    h.u = THREE.MathUtils.clamp(h.u + ((has("ArrowUp") ? 1 : 0) - (has("ArrowDown") ? 1 : 0)) * HAND_KEYS * dt, LIMIT.uLo, LIMIT.uHi);
    h.f = THREE.MathUtils.clamp(h.f + ((has("KeyX") ? 1 : 0) - (has("KeyZ") ? 1 : 0)) * HAND_KEYS * dt, LIMIT.fLo, LIMIT.fHi);
    for (const s of ["left", "right"]) {
      const hand = this.hands[s];
      const shut = hand.latch || (s === this.side && (this.pinchHeld || has("Space")));
      hand.closed = THREE.MathUtils.clamp(hand.closed + (shut ? 1 : -1) * dt / 0.15, 0, 1);
    }
    e.set(this.pitch, this.yaw, 0, "YXZ");
    q.setFromEuler(e);
    const neck = new THREE.Vector3(this.x, this.neckY - this.crouch, this.z);
    // The eyes swing about the neck, as retarget.Mapper.neck has it: looking around doesn't move the point the robot's walk follows.
    const eye = neck.clone().add(v.set(0, NECK_DOWN, -NECK_BACK).applyQuaternion(q));
    this.camera.position.copy(eye);
    this.camera.quaternion.copy(q);
    const shoulder = new THREE.Vector3(neck.x + SHOULDER_BACK * sy, neck.y - SHOULDER_DOWN, neck.z + SHOULDER_BACK * cy);
    const body = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), this.yaw);
    const handQ = body.clone().multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -this.tilt));
    const joints = {};
    for (const s of ["left", "right"]) {
      const hand = this.hands[s];
      const wrist = new THREE.Vector3(hand.s, hand.u, -hand.f).applyQuaternion(body).add(shoulder);
      const mirror = s === "left" ? 1 : -1;
      const pts = LEFT_HAND.map(([a, b, c]) => new THREE.Vector3(a * mirror, b, c));
      // A pinch: thumb and index tips towards each other, to what retarget.pinch_closed reads as closed.
      const gap = pts[INDEX_TIP].clone().sub(pts[THUMB_TIP]);
      const mid = pts[INDEX_TIP].clone().add(pts[THUMB_TIP]).multiplyScalar(0.5);
      const want = 0.09 - hand.closed * 0.08, have = gap.length();
      if (want < have) { gap.multiplyScalar(want / have / 2); pts[THUMB_TIP].copy(mid).sub(gap); pts[INDEX_TIP].copy(mid).add(gap); }
      const out = new Array(25 * 7);
      pts.forEach((p, i) => {
        p.applyQuaternion(handQ).add(wrist);
        out[i * 7] = +p.x.toFixed(4); out[i * 7 + 1] = +p.y.toFixed(4); out[i * 7 + 2] = +p.z.toFixed(4);
        out[i * 7 + 3] = +handQ.x.toFixed(4); out[i * 7 + 4] = +handQ.y.toFixed(4); out[i * 7 + 5] = +handQ.z.toFixed(4); out[i * 7 + 6] = +handQ.w.toFixed(4);
      });
      joints[s] = out;
    }
    const round = (a) => +a.toFixed(4);
    return { who: "desktop", head: [round(eye.x), round(eye.y), round(eye.z), round(q.x), round(q.y), round(q.z), round(q.w)], left: joints.left, right: joints.right };
  }

  describe() {
    const h = this.hands[this.side];
    return `${this.side} hand${h.latch ? " (kept closed)" : ""}`;
  }
}
