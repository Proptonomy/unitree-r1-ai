// node --test tests/js   (also run by tests/test_viewer_js.py)
const test = require("node:test");
const assert = require("node:assert");
const F = require("../../src/r1ai/bridge/static/vision-follow.js");

const person = (x, y, w, h, score = 0.7) => ({ label: "person", score, box: { x, y, w, h } });
const far = person(0.45, 0.3, 0.1, 0.3);  // centred, 0.3 of the frame tall: ~4 m away

// run ticks every 350 ms; frames change on every tick unless frozen
function run(st, frames, { t0 = 0, frozen = false } = {}) {
  const out = [];
  let t = t0;
  for (const dets of frames) {
    t += 350;
    const r = F.followStep(st, { now: t, dets, detAt: t - 60, frameAt: frozen ? t0 : t - 60 });
    out.push(r);
    st = r.st;
    if (r.end) break;
  }
  return out;
}

test("bearing: left positive, about +-73 deg at the edges", () => {
  assert.strictEqual(F.bearingDeg(0.5), 0);
  assert.ok(F.bearingDeg(0) > 70 && F.bearingDeg(1) < -70);
  assert.strictEqual(F.lookTurnDeg({ x: 0, y: 0, w: 0.02, h: 0.1 }), 60);   // clamped
  assert.strictEqual(F.lookTurnDeg({ x: 0.7, y: 0, w: 0.1, h: 0.1 }), -36); // right of centre turns right
  assert.strictEqual(F.lookTurnDeg({ x: 0.49, y: 0, w: 0.02, h: 0.1 }), 0);
  assert.strictEqual(F.whereWords({ x: 0.3, y: 0, w: 0.1, h: 0.1 }), "slightly left of center");
});

test("walks toward a far, centred target", () => {
  const rs = run(F.startFollow("person", far.box, 0), [[far], [far], [far]]);
  assert.ok(rs.every((r) => r.cmd && r.cmd.vx === 0.4 && r.cmd.wz === 0 && !r.stop && !r.end));
  assert.strictEqual(F.FOLLOW.WALK_S, 0.5);
});

test("turns only (no forward) when the target is off to one side", () => {
  const side = person(0.05, 0.3, 0.1, 0.3);
  const [r] = run(F.startFollow("person", side.box, 0), [[side]]);
  assert.ok(r.cmd.vx === 0 && r.cmd.wz >= F.FOLLOW.WZ_MIN && r.cmd.wz <= F.FOLLOW.WZ_MAX);
  const right = person(0.55, 0.3, 0.1, 0.3);  // ~15 deg right: walk and turn right
  const [r2] = run(F.startFollow("person", right.box, 0), [[right]]);
  assert.ok(r2.cmd.vx > 0 && r2.cmd.wz < 0);
});

test("stops once when the target gets close, holds, and resumes only when it is far again", () => {
  const near = person(0.42, 0.1, 0.16, 0.5);
  const mid = person(0.43, 0.15, 0.14, 0.4);
  const rs = run(F.startFollow("person", far.box, 0), [[far], [near], [near], [mid], [far], [far]]);
  assert.ok(rs[0].cmd.vx > 0);
  assert.ok(rs[1].stop && !rs[1].cmd && !rs[1].end);         // the stop, sent once
  assert.strictEqual(rs[1].why, "holding: person close");
  assert.ok(!rs[2].stop && !rs[2].cmd && rs[2].st.holding);    // still close: nothing, no stop spam
  assert.ok(!rs[3].cmd && rs[3].st.holding);                   // 0.40: hysteresis keeps holding
  assert.ok(!rs[4].cmd && rs[4].st.holding);                   // small for one tick: not yet
  assert.ok(rs[5].cmd && rs[5].cmd.vx > 0 && !rs[5].st.holding);  // two ticks in a row: walk again
});

test("a flickering box never restarts the walk while holding", () => {
  const near = person(0.42, 0.1, 0.16, 0.5), small = person(0.45, 0.3, 0.1, 0.3);
  const rs = run(F.startFollow("person", near.box, 0), [[near], [small], [near], [small], [near], [small]]);
  assert.ok(rs.slice(1).every((r) => r.st.holding && !(r.cmd && r.cmd.vx > 0)));
});

test("ends when the target is lost for more than a second", () => {
  const rs = run(F.startFollow("person", far.box, 0), [[far], [], [], [], [], []]);
  assert.ok(!rs[1].stop && !rs[1].cmd);                        // brief gap: wait, the last walk runs out
  const last = rs[rs.length - 1];
  assert.ok(last.stop && /lost/.test(last.end));
  assert.ok(rs.length <= 5);                                   // within ~1.4 s of the last sighting
});

test("someone else close ends the follow, even when the target is far", () => {
  const other = person(0.75, 0.0, 0.2, 0.6, 0.35);
  const rs = run(F.startFollow("person", far.box, 0), [[far], [far, other]]);
  assert.ok(rs[1].stop && /someone else/.test(rs[1].end));
  // following a chair: a close person ends it too
  const chair = { label: "chair", score: 0.6, box: { x: 0.45, y: 0.4, w: 0.1, h: 0.1 } };
  const rc = run(F.startFollow("chair", chair.box, 0), [[chair, other]]);
  assert.ok(rc[0].end);
  // a duplicate box of the target person itself is not "someone else"
  const dup = person(0.42, 0.1, 0.16, 0.5);
  const rd = run(F.startFollow("person", dup.box, 0), [[dup, person(0.425, 0.1, 0.15, 0.49, 0.4)]]);
  assert.ok(!rd[0].end && rd[0].stop);
});

test("stale detections or a frozen picture stop it", () => {
  const st = F.startFollow("person", far.box, 0);
  const r = F.followStep(st, { now: 1500, dets: [far], detAt: 100, frameAt: 100 });
  assert.ok(r.end && r.stop && /stalled/.test(r.end));
  const rs = run(F.startFollow("person", far.box, 0), Array(8).fill([far]), { frozen: true });
  const last = rs[rs.length - 1];
  assert.ok(/frozen/.test(last.end) && last.stop);
  assert.ok(rs.length <= 7);  // ~1.5 s after the first unanswered move
});

test("never runs past the time limit", () => {
  const st = F.startFollow("person", far.box, 0);
  const r = F.followStep(st, { now: F.FOLLOW.MAX_MS + 1, dets: [far], detAt: F.FOLLOW.MAX_MS, frameAt: F.FOLLOW.MAX_MS });
  assert.ok(r.end && r.stop);
});

test("re-finds the same object: overlap first, then the nearest centre, same label only", () => {
  const last = { x: 0.4, y: 0.3, w: 0.1, h: 0.3 };
  const a = person(0.41, 0.3, 0.1, 0.3), b = person(0.1, 0.3, 0.1, 0.3), chair = { label: "chair", score: 0.9, box: last };
  assert.strictEqual(F.match([b, a, chair], "person", last), a);
  assert.strictEqual(F.match([b], "person", last), null);
  const moved = person(0.52, 0.32, 0.05, 0.2);  // no overlap, but close by
  assert.strictEqual(F.match([moved], "person", last), moved);
});

test("rough distance: people from box height, anything else a stated 2 m", () => {
  assert.strictEqual(F.roughDistance("person", { x: 0.4, y: 0.2, w: 0.1, h: 0.5 }).m, 2.7);
  assert.strictEqual(F.roughDistance("person", { x: 0.4, y: 0, w: 0.3, h: 1 }).m, 1.35 < 1 ? 1 : 1.4);
  assert.ok(/height/.test(F.roughDistance("person", { x: 0, y: 0, w: 0.1, h: 0.4 }).how));
  const chair = F.roughDistance("chair", { x: 0, y: 0, w: 0.1, h: 0.4 });
  assert.ok(chair.m === 2 && /fixed/.test(chair.how));
  assert.strictEqual(F.roughDistance("person", { x: 0, y: 0, w: 0.01, h: 0.02 }).m, 2);  // too small to measure
});

test("a box inside the target and no taller is the target; a taller one in front is someone else", () => {
  const t = person(0.4, 0.05, 0.2, 0.5);
  const torso = person(0.42, 0.05, 0.16, 0.46, 0.5);     // upper-body duplicate: low IoU, inside, no taller
  const front = person(0.38, 0.0, 0.26, 0.7, 0.5);       // someone stepping in front: taller box
  assert.ok(F.partOfTarget(torso.box, t.box));
  assert.ok(!F.partOfTarget(front.box, t.box));
  const r = F.followStep(F.startFollow("person", t.box, 0), { now: 350, dets: [t, torso], detAt: 300, frameAt: 300 });
  assert.ok(!r.end && r.stop);                            // close target: hold, not "someone else"
  const r2 = F.followStep(F.startFollow("person", t.box, 0), { now: 350, dets: [t, front], detAt: 300, frameAt: 300 });
  assert.ok(r2.end && /someone else/.test(r2.end));
});

test("someone else close counts from a low score (fisheye people often score 0.2-0.4)", () => {
  const t = person(0.45, 0.3, 0.1, 0.3);
  const faint = person(0.75, 0.0, 0.2, 0.6, 0.16);
  const r = F.followStep(F.startFollow("person", t.box, 0), { now: 350, dets: [t, faint], detAt: 300, frameAt: 300 });
  assert.ok(r.end && r.stop && /someone else/.test(r.end));
});

test("the two detection passes merge: one box per thing, the crop's edge never shrinks a whole-frame box", () => {
  const c = { x: 0.25, y: 0.1, w: 0.5, h: 0.75 };
  const fullPerson = person(0.45, 0.2, 0.1, 0.5, 0.18);
  const zoomPerson = person(0.451, 0.205, 0.098, 0.49, 0.62);       // same person, sharper in the centre pass
  const cutPerson = person(0.7, 0.3, 0.05, 0.4, 0.5);               // runs into the crop's right edge (0.75)
  const fullCut = person(0.7, 0.25, 0.12, 0.6, 0.25);
  const dog = { label: "dog", score: 0.81, box: { x: 0.4, y: 0.6, w: 0.05, h: 0.1 } };
  const out = F.mergePasses([fullPerson, fullCut], [zoomPerson, cutPerson, dog], c);
  assert.strictEqual(out.length, 3);
  assert.strictEqual(out[0], zoomPerson);                            // higher score, not cut: its box
  assert.deepStrictEqual(out[1].box, fullCut.box);                  // cut by the crop: whole-frame shape...
  assert.strictEqual(out[1].score, 0.5);                            // ...with the better score
  assert.strictEqual(out[2], dog);                                   // only the centre pass saw it
  const weakCut = person(0.72, 0.5, 0.03, 0.2, 0.2);                // new, cut and weak: dropped
  assert.strictEqual(F.mergePasses([], [weakCut], c).length, 0);
});

test("animals: a followed dog is held at ~1.5 m by its feet; any other dog that close ends the follow", () => {
  const dog = (y, h, score = 0.8) => ({ label: "dog", score, box: { x: 0.45, y, w: 0.05, h } });
  const rs = run(F.startFollow("dog", dog(0.38, 0.09).box, 0), [[dog(0.38, 0.09)], [dog(0.5, 0.19)], [dog(0.5, 0.19)]]);
  assert.ok(rs[0].cmd && rs[0].cmd.vx > 0);                     // bottom 0.47: ~3 m, walk
  assert.ok(rs[1].stop && rs[1].st.holding && /holding: dog close/.test(rs[1].why));  // bottom 0.69: ~1.5 m
  const t = person(0.45, 0.3, 0.1, 0.3);
  const r = F.followStep(F.startFollow("person", t.box, 0), { now: 350, dets: [t, { label: "dog", score: 0.3, box: { x: 0.2, y: 0.6, w: 0.06, h: 0.15 } }], detAt: 300, frameAt: 300 });
  assert.ok(r.end && r.stop && /animal/.test(r.end));
  const r2 = F.followStep(F.startFollow("person", t.box, 0), { now: 350, dets: [t, { label: "dog", score: 0.8, box: { x: 0.2, y: 0.4, w: 0.04, h: 0.12 } }], detAt: 300, frameAt: 300 });
  assert.ok(!r2.end);                                            // bottom 0.52: ~2.5 m, fine
});

test("a followed object is held when its foot on the floor gets near, even if its box is small", () => {
  const bag = (y, h) => ({ label: "suitcase", score: 0.6, box: { x: 0.46, y, w: 0.08, h } });
  const rs = run(F.startFollow("suitcase", bag(0.45, 0.12).box, 0), [[bag(0.45, 0.12)], [bag(0.62, 0.16)]]);
  assert.ok(rs[0].cmd && rs[0].cmd.vx > 0 && rs[1].stop && rs[1].st.holding);
});

test("smoothView: jitter is damped, a blink is held, a one-frame ghost never shows", () => {
  const need = (d) => (d.label === "person" ? 0.15 : 0.35);
  const chair = (x, score = 0.5) => ({ label: "chair", score, box: { x, y: 0.5, w: 0.2, h: 0.3 } });
  let v = F.smoothView([], [chair(0.3)], 0, need);
  assert.strictEqual(v[0].on, false);  // one frame is not enough
  v = F.smoothView(v, [chair(0.31)], 250, need);
  assert.strictEqual(v[0].on, true);
  const x0 = v[0].box.x;
  v = F.smoothView(v, [chair(0.33)], 500, need);  // a 2% jitter moves the drawn box well under that
  assert.ok(v[0].box.x - x0 < 0.01, v[0].box.x);
  v = F.smoothView(v, [chair(0.31, 0.3)], 750, need);  // score dips under 0.35 for a frame: still drawn
  assert.ok(v[0].on && v[0].score > 0.35);
  v = F.smoothView(v, [], 1000, need);  // missed one frame: held
  assert.ok(v[0].on && v[0].held);
  v = F.smoothView(v, [], 1000 + 250 + F.VIEW.KEEP_MS, need);  // gone for good
  assert.strictEqual(v.length, 0);
  const ghost = F.smoothView(F.smoothView([], [chair(0.6, 0.4)], 0, need), [], 250, need);
  assert.strictEqual(ghost.length, 0);
  assert.strictEqual(F.smoothView([], [chair(0.3, 0.8)], 0, need)[0].on, true);  // a clear detection shows at once
});

test("smoothView: a real move is followed, not lagged", () => {
  const need = () => 0.15;
  const p = (x) => ({ label: "person", score: 0.7, box: { x, y: 0.2, w: 0.2, h: 0.6 } });
  let v = F.smoothView([], [p(0.3)], 0, need);
  v = F.smoothView(v, [p(0.4)], 250, need);  // half its width in one frame
  assert.ok(v[0].box.x > 0.37, v[0].box.x);
  v = F.smoothView(v, [p(0.4), { label: "dog", score: 0.7, box: { x: 0.4, y: 0.2, w: 0.2, h: 0.6 } }], 500, need);
  assert.deepStrictEqual(v.map((k) => k.label).sort(), ["dog", "person"]);  // other classes never merge
});
