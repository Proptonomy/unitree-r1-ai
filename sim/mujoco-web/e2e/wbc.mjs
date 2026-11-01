// Sim-to-sim check of our own leg policy (tools/wbc, milestone C in docs/whole-body-control.md): the pack made by
// tools/wbc/make_pack.py runs in this sim's physics (Unitree's r1_air.xml, motor-space ankle damping), picked by hand
// while Follow mode drives it from a SPARE simulator bridge (never 8765). It stands, walks from the bridge's sticks,
// turns, reaches low, stretches up, keeps standing with the arms streamed (T-pose), walks with them, and stops.
//   (cd tools/wbc && .venv/bin/python make_pack.py policies/r1wbc_v1.onnx)
//   .venv/bin/r1ai bridge --backend sim --port 8793 --sim-battery 100 --allow-performances --allow-modes &
//   (cd sim/mujoco-web && R1AI_BRIDGE_URL=http://127.0.0.1:8793 npx vite --port 5197 --strictPort &)
//   PLAYWRIGHT_DIR=~/.cache/r1ai-pw/node_modules node sim/mujoco-web/e2e/wbc.mjs http://127.0.0.1:5197 http://127.0.0.1:8793
// POLICY=r1ai_wbc/<name> picks another pack. Prints a JSON report; screenshots go to $SHOTS (default: the temp dir).
import { execFileSync } from "child_process";
import { createRequire } from "module";
import { mkdirSync } from "fs";
import { tmpdir } from "os";
import { fileURLToPath } from "url";
const require = createRequire((process.env.PLAYWRIGHT_DIR || new URL("../node_modules/", import.meta.url).pathname).replace(/\/?$/, "/"));
const { chromium } = require("playwright");
const [, , sim = "http://127.0.0.1:5196", bridge = "http://127.0.0.1:8793"] = process.argv;
if (/:8765\b/.test(bridge)) throw new Error("never the real robot's bridge");
const POLICY = process.env.POLICY || "r1ai_wbc/r1wbc_v1";
const SHOTS = (process.env.SHOTS || tmpdir()) + "/";
mkdirSync(SHOTS, { recursive: true });
const REPO = fileURLToPath(new URL("../../../", import.meta.url));
const rep = { policy: POLICY, checks: {}, measured: {}, errors: [] };
const ok = (k, v, extra) => { rep.checks[k] = extra === undefined ? !!v : [!!v, extra]; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const post = async (p, body) => (await fetch(bridge + p, { method: "POST", headers: { "content-type": "application/json" },
                                                         body: JSON.stringify(body ?? {}) })).json();
const tpose = JSON.parse(execFileSync(REPO + ".venv/bin/python", ["-c",
  "import json,sys; sys.path.insert(0,'tests'); from landmarks import human; " +
  "lm,vis=human({'left':((0,1,0),(0,1,0)),'right':((0,-1,0),(0,-1,0))}); print(json.dumps({'world':lm.tolist(),'vis':vis.tolist()}))"],
  { cwd: REPO }).toString());

const browser = await chromium.launch({ headless: !process.env.HEADED, channel: process.env.CHANNEL || "chrome",
                                        args: ["--use-angle=metal"] });
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
const page = await ctx.newPage();
page.on("pageerror", (e) => rep.errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error") rep.errors.push(m.text()); });
const S = () => page.evaluate(() => window.r1sim.status());
const I = () => page.evaluate(() => window.r1sim.inspect());
const F = () => page.evaluate(() => window.r1sim.follow());
const remote = (c) => page.evaluate((c) => window.r1sim.remote(c), c);
const shot = (n) => page.screenshot({ path: `${SHOTS}wbc-${n}.png` });
const until = async (what, fn, ms = 20000) => {
  const t0 = Date.now();
  for (;;) { const v = await fn().catch(() => null); if (v) return v; if (Date.now() - t0 > ms) throw new Error(`timed out: ${what}`); await sleep(100); }
};
let posing = false;
const poseLoop = async () => { while (posing) { await post("/api/arms/pose", tpose).catch(() => {}); await sleep(50); } };
let walking = null;
const walkLoop = async () => { while (walking) { await post("/api/walk", walking).catch(() => {}); await sleep(200); } };
// samples the robot for `ms` (wall time): lowest / last base height, lean from the policy's own gravity term, and
// whether the policy is still ours; the sim's own speed estimate at the end
let fell = false;
const watch = async (ms) => {
  const t0 = Date.now(); let zmin = Infinity, s, i;
  while (Date.now() - t0 < ms) {
    i = await I(); s = await S();
    zmin = Math.min(zmin, i.baseZ);
    if (i.baseZ < 0.4 || s.policy !== POLICY) fell = true;
    await sleep(100);
  }
  const g = i.terms.find((t) => t.name === "gravity")?.vals ?? [0, 0, -1];
  return { zmin: +zmin.toFixed(3), z: +i.baseZ.toFixed(3), lean: +Math.atan2(g[0], -g[2]).toFixed(3),
           cmd: i.terms.find((t) => t.name.startsWith("cmd"))?.vals.map((v) => +v.toFixed(3)),
           speed: s.speed.map((v) => +v.toFixed(3)), rtf: s.rtf, policy: s.policy };
};
const xy = async () => (await I()).baseXY;

try {
  await post("/api/stop");
  await post("/api/rooted", { rooted: true });
  await page.goto(sim);
  await until("830 running", async () => { const s = await S(); return s?.state === "policy" && s.policies.length && s; }, 60000);
  const have = (await S()).policies.some((p) => p.name === POLICY);
  ok(`pack imported (${POLICY})`, have);
  if (!have) throw new Error(`${POLICY} not imported: run tools/wbc/make_pack.py`);
  await page.selectOption("#sel-policy", POLICY);
  await until("our policy loaded", async () => { const s = await S(); return s.policy === POLICY && s.state === "policy"; }, 15000);
  ok("follow still on", (await F()).active);
  await page.getByRole("button", { name: "Got it" }).click({ timeout: 3000 }).catch(() => {});   // the pack's notice

  const stand = await watch(3000);
  rep.measured.stand = stand;
  ok("stands (base z > 0.6 m for 3 s)", stand.zmin > 0.6, stand.z);
  await shot("standing");

  // walk from the bridge: vx 0.3 -> stick ly 0.5 -> command 0.5 x 0.4 = 0.2 m/s
  let p0 = await xy();
  walking = { vx: 0.3, vy: 0, wz: 0, duration: 0.4 };
  void walkLoop();
  await until("sticks from the bridge", async () => (await F()).sticks, 5000);
  const walk = await watch(5000);
  walk.moved_m = +Math.hypot(...(await xy()).map((v, i) => v - p0[i])).toFixed(3);
  rep.measured.walk = walk;
  ok("walks forward from the bridge's sticks (moved > 0.4 m in 5 s, upright)", walk.moved_m > 0.4 && walk.zmin > 0.55, walk);
  await shot("walking");
  walking = null;
  await post("/api/stop");
  await watch(1500);

  // turn in place
  walking = { vx: 0, vy: 0, wz: 0.5, duration: 0.4 };
  void walkLoop();
  await until("turn sticks", async () => (await F()).sticks, 5000);
  const turn = await watch(3000);
  rep.measured.turn = turn;
  // the Wi-Fi rule turns wz 0.5 into a stick of 0.25 here, so the command is 0.25 rad/s: check against what was fed
  ok("turns (yaw rate > half the command, same sign, upright)", turn.speed[2] * turn.cmd[2] > 0 &&
     Math.abs(turn.speed[2]) > 0.5 * Math.abs(turn.cmd[2]) && turn.zmin > 0.55, turn);
  walking = null;
  await post("/api/stop");
  await watch(1500);

  // reach low, stretch up, stand
  await remote("L1+X");
  const low = await watch(4000);
  rep.measured.reach_low = low;
  ok("reach low: pelvis 0.52 m (+-0.05), leaning forward 0.4 rad (+-0.15)", Math.abs(low.z - 0.52) < 0.05 && Math.abs(low.lean - 0.4) < 0.15, low);
  await shot("reach-low");
  await remote("L1+Y");
  const up = await watch(4000);
  rep.measured.stretch_up = up;
  ok("stretch up: pelvis 0.73 m (+-0.04)", Math.abs(up.z - 0.73) < 0.04, up);
  await remote("L1+B");
  rep.measured.stand_again = await watch(3000);

  // arms streamed from the webcam pose (weight 1): the arm-SDK client blends them in, our policy keeps the legs
  posing = true; void poseLoop();
  await until("arm weight 1", async () => (await S()).armSdk >= 0.999, 8000);
  const arms = await watch(3000);
  const q = (await I()).jointQ;
  rep.measured.arms_out = { ...arms, L: +q.left_shoulder_roll_joint.toFixed(2), R: +q.right_shoulder_roll_joint.toFixed(2) };
  ok("arms out (T-pose), our policy kept, standing", arms.policy === POLICY && q.left_shoulder_roll_joint > 1.2 &&
     q.right_shoulder_roll_joint < -1.2 && arms.zmin > 0.6, rep.measured.arms_out);
  await shot("arms-out");
  p0 = await xy();
  walking = { vx: 0.3, vy: 0, wz: 0, duration: 0.4 };
  void walkLoop();
  await until("sticks with arms out", async () => (await F()).sticks, 5000);
  const armWalk = await watch(5000);
  armWalk.moved_m = +Math.hypot(...(await xy()).map((v, i) => v - p0[i])).toFixed(3);
  rep.measured.walk_arms_out = armWalk;
  ok("walks with the arms out (moved > 0.4 m in 5 s)", armWalk.moved_m > 0.4 && armWalk.zmin > 0.55, armWalk);
  await shot("walking-arms-out");
  walking = null;

  // STOP
  posing = false;
  await post("/api/stop");
  await until("sticks centred by STOP", async () => (await F()).sticks === null, 4000);
  const after = await watch(3000);
  rep.measured.after_stop = after;
  ok("STOP: stands still, our policy kept", after.policy === POLICY && Math.abs(after.speed[0]) < 0.1 && after.zmin > 0.6, after);
  ok("never fell or lost the policy", !fell);
} catch (e) {
  rep.errors.push(String(e?.stack || e));
  await shot("failure").catch(() => {});
} finally {
  walking = null; posing = false;
  await post("/api/stop").catch(() => {});
  await browser.close();
  rep.shots = SHOTS;
  console.log(JSON.stringify(rep, null, 1));
}
