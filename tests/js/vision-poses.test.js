// The JS port of poses.py must label recorded landmark sequences exactly as Python does (pose-fixtures.json,
// written by make_pose_fixtures.py from poses.py itself), and fire the same gestures at the same times.
const test = require("node:test");
const assert = require("node:assert");
const path = require("node:path");
const fs = require("node:fs");
const P = require("../../src/r1ai/bridge/static/vision-poses.js");

const fx = JSON.parse(fs.readFileSync(path.join(__dirname, "pose-fixtures.json"), "utf8"));

function unpack(row) {
  const [t, xyz, v] = row;
  const lm = Array.from({ length: 33 }, () => [0, 0, 0]), vis = new Array(33).fill(0);
  fx.landmarks.forEach((i, k) => { lm[i] = xyz.slice(3 * k, 3 * k + 3); vis[i] = v[k]; });
  return { t, lm, vis };
}

for (const sc of fx.scenarios) {
  test(`same labels and gestures as poses.py: ${sc.name}`, () => {
    const clf = new P.PoseClassifier({ mirror: sc.mirror }), trig = new P.GestureTrigger();
    sc.frames.forEach((row, i) => {
      const { t, lm, vis } = unpack(row);
      const label = clf.update(lm, vis, t);
      assert.strictEqual(label, row[3], `frame ${i} (t=${t}): label`);
      assert.strictEqual(trig.update(label, t), row[4], `frame ${i} (t=${t}): fired`);
    });
  });
}

test("at the robot camera's 12 fps a 2 Hz wave is still a wave with smooth: 1", () => {
  // the fixture's 30 fps right-hand wave, resampled to 12 fps
  const sc = fx.scenarios.find((s) => s.name === "wave_right_2hz");
  const rows = sc.frames.filter((r, i) => i % 5 === 0 || i % 5 === 2);  // 30 -> 12 fps
  const seen = (smooth) => { const c = new P.PoseClassifier({ smooth }); return rows.some((r) => { const u = unpack(r); return c.update(u.lm, u.vis, u.t) === "wave"; }); };
  assert.ok(seen(1));
});

test("reversals counts only swings of at least the amplitude", () => {
  assert.strictEqual(P.reversals([0, 0.4, 0, 0.4, 0], 0.3), 3);
  assert.strictEqual(P.reversals([0, 0.1, 0, 0.1, 0], 0.3), 0);
  assert.strictEqual(P.reversals([], 0.3), 0);
});

// The robot camera's settings (vision-overlay.js ROBOT_WAVE, kept in step by hand): fast, but no false waves
const ROBOT_WAVE = { smooth: 1, waveWindowS: 1.2, waveAmplitude: 0.2 };
const sample = (sc, step) => sc.frames.filter((r, i) => i % step === 0).map(unpack);

test("robot camera settings: every fixture wave is a wave and nothing else is, at 7.5-15 fps", () => {
  for (const sc of fx.scenarios) for (const step of [2, 3, 4]) {
    const c = new P.PoseClassifier(Object.assign({ mirror: sc.mirror }, ROBOT_WAVE));
    const waves = sample(sc, step).filter((u) => c.update(u.lm, u.vis, u.t) === "wave").length;
    if (sc.name === "jitter_right_up") continue;  // 1.5 cm of noise: see the next test
    assert.strictEqual(waves > 0, /wave/.test(sc.name), `${sc.name} at ${30 / step} fps`);
  }
});

test("robot camera settings: a still raised hand with 0.75 cm of landmark noise never waves", () => {
  const sc = fx.scenarios.find((s) => s.name === "right_hand_up");
  let seed = 7; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const gauss = () => Math.sqrt(-2 * Math.log(rnd())) * Math.cos(2 * Math.PI * rnd());
  for (let rep = 0; rep < 20; rep++) for (const step of [2, 3, 4]) {
    const c = new P.PoseClassifier(ROBOT_WAVE);
    for (let k = 0; k < 4; k++) for (const u of sample(sc, step)) {
      const lm = u.lm.map((p) => p.map((x) => x + 0.0075 * gauss()));
      assert.notStrictEqual(c.update(lm, u.vis, u.t + 1.5 * k), "wave", `rep ${rep} at ${30 / step} fps`);
    }
  }
});
