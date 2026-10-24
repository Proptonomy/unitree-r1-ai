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
