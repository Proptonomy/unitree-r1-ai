// Follow-mode check for the physics sim: a fresh browser profile loads the page (packs auto-imported from the dev
// server's folder), the R1 AIR stands, walks when the bridge walks, takes the arms when a webcam pose is posted,
// switches 830 -> 831 at weight 1, and stops on STOP. Run it against a SPARE simulator bridge (never 8765, never a
// sim someone is using): the sim's dev server must proxy that bridge.
//   .venv/bin/r1ai bridge --backend sim --port 8793 --sim-battery 100 --allow-performances --allow-modes &
//   (cd sim/mujoco-web && R1AI_BRIDGE_URL=http://127.0.0.1:8793 npx vite &)
//   PLAYWRIGHT_DIR=~/.cache/r1ai-pw/node_modules node sim/mujoco-web/e2e/follow.mjs http://127.0.0.1:5196 http://127.0.0.1:8793
// Prints a JSON report; screenshots go to $SHOTS (default: the temp dir). HEADED=1 runs a visible Chrome window.
// DUMMY=1: the packs are zero-weight stand-ins (no Unitree weights at hand), which cannot balance: the hoist holds the
// robot up and "stands" only means "hangs above 0.4 m"; walking speeds are then meaningless (plumbing only).
import { execFileSync } from "child_process";
import { createRequire } from "module";
import { mkdirSync } from "fs";
import { tmpdir } from "os";
import { fileURLToPath } from "url";
const require = createRequire((process.env.PLAYWRIGHT_DIR || new URL("../node_modules/", import.meta.url).pathname).replace(/\/?$/, "/"));
const { chromium } = require("playwright");
const [, , sim = "http://127.0.0.1:5196", bridge = "http://127.0.0.1:8793"] = process.argv;
if (/:8765\b/.test(bridge)) throw new Error("never the real robot's bridge");
const SHOTS = (process.env.SHOTS || tmpdir()) + "/";
mkdirSync(SHOTS, { recursive: true });
const REPO = fileURLToPath(new URL("../../../", import.meta.url));
const rep = { checks: {}, measured: {}, errors: [] };
const ok = (k, v, extra) => { rep.checks[k] = extra === undefined ? !!v : [!!v, extra]; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const post = async (p, body) => (await fetch(bridge + p, { method: "POST", headers: { "content-type": "application/json" },
                                                         body: JSON.stringify(body ?? {}) })).json();
// a T-pose from the bridge tests' landmark helper (tests/landmarks.py)
const tpose = JSON.parse(execFileSync(REPO + ".venv/bin/python", ["-c",
  "import json,sys; sys.path.insert(0,'tests'); from landmarks import human; " +
  "lm,vis=human({'left':((0,1,0),(0,1,0)),'right':((0,-1,0),(0,-1,0))}); print(json.dumps({'world':lm.tolist(),'vis':vis.tolist()}))"],
  { cwd: REPO }).toString());

const browser = await chromium.launch({ headless: !process.env.HEADED, channel: process.env.CHANNEL || "chrome",
                                        args: ["--use-angle=metal"] });   // headless Chrome on macOS has no WebGL without it
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
const page = await ctx.newPage();
page.on("pageerror", (e) => rep.errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error") rep.errors.push(m.text()); });
const S = () => page.evaluate(() => window.r1sim.status());
const I = () => page.evaluate(() => window.r1sim.inspect());
const F = () => page.evaluate(() => window.r1sim.follow());
const shot = (n) => page.screenshot({ path: `${SHOTS}physics-${n}.png` });
const until = async (what, fn, ms = 20000) => {
  const t0 = Date.now();
  for (;;) { const v = await fn().catch(() => null); if (v) return v; if (Date.now() - t0 > ms) throw new Error(`timed out: ${what}`); await sleep(100); }
};
// streams the T-pose like the viewer's Arms mode (~20 Hz) until stopped
let posing = false;
const poseLoop = async () => { while (posing) { await post("/api/arms/pose", tpose).catch(() => {}); await sleep(50); } };
// streams a walk like the viewer's keys: 0.4 s capped walks every 200 ms
let walking = null;
const walkLoop = async () => { while (walking) { await post("/api/walk", walking).catch(() => {}); await sleep(200); } };
const xy = async () => (await I()).baseXY;
const DUMMY = !!process.env.DUMMY, Z_UP = DUMMY ? 0.4 : 0.6;
const rtf = [];

try {
  await post("/api/stop");
  await post("/api/rooted", { rooted: true });   // the simulator's stand-in for our on-robot arm relay
  await page.goto(sim);
  ok("cross-origin isolated", await page.evaluate(() => crossOriginIsolated));
  const st0 = await until("830 running", async () => { const s = await S(); return s?.policy === "locomotion_20dofs/locomotion_20dofs" && s.state === "policy" && s; }, 60000);
  ok("packs auto-imported (bundle + loose zip + extracted folder)", st0.packs.length >= 4, st0.packs.map((p) => p.id));
  ok("R1 AIR body", st0.model === "R1 Air · 20-DOF", st0.model);
  await until("following", async () => (await F()).active);
  ok("follow on by default", true);
  if (DUMMY) { await page.keyboard.press("h"); rep.measured.hoist = "on (dummy nets)"; }
  await sleep(3000);
  const z0 = (await I()).baseZ;
  ok(`stands (base z > ${Z_UP} m after 3 s)`, z0 > Z_UP, z0.toFixed(3));
  await shot("standing");

  // walk
  const p0 = await xy();
  walking = { vx: 0.3, vy: 0, wz: 0, duration: 0.4 };
  void walkLoop();
  const sticks = await until("sticks from the bridge", async () => (await F()).sticks, 5000);
  ok("walk -> sticks like the Wi-Fi backend (vx 0.3 -> ly 0.5)", Math.abs(sticks[0] - 0.5) < 1e-6, sticks);
  const cmd = await until("830 fed a command", async () => { const s = await S(); return s.command[0] > 0 && s.command; }, 5000);
  ok("830 gets the forward command", cmd[0] > 0, cmd);
  await sleep(4000);
  const s1 = await S(); rtf.push(s1.rtf);
  rep.measured.walk830 = { cmd: s1.command, speed: s1.speed, moved_m: Math.hypot(...(await xy()).map((v, i) => v - p0[i])) };
  await shot("walking");
  walking = null;
  await until("sticks centred after the walk", async () => (await F()).sticks === null, 3000);

  // arms
  posing = true; void poseLoop();
  const t831 = Date.now();
  const sAll = await until("831 at weight 1", async () => { const s = await S(); return s.policy.endsWith("831_alljoint") && s; }, 8000);
  rep.measured.weight1_to_831_s = (Date.now() - t831) / 1000;
  ok("weight 1 -> 831 all-joint (state kept, still policy)", sAll.state === "policy", sAll.policy);
  await sleep(2500);
  const q = (await I()).jointQ;
  ok("arms out like the T-pose (shoulder roll L > 1.2, R < -1.2)", q.left_shoulder_roll_joint > 1.2 && q.right_shoulder_roll_joint < -1.2,
     { L: q.left_shoulder_roll_joint.toFixed(2), R: q.right_shoulder_roll_joint.toFixed(2) });
  ok("still standing with the arms out", (await I()).baseZ > Z_UP, (await I()).baseZ.toFixed(3));
  await shot("arms-out");
  // walk with the arms streamed: 831 all-joint zeroes the command
  walking = { vx: 0.3, vy: 0, wz: 0, duration: 0.4 };
  void walkLoop();
  await until("sticks while arms", async () => (await F()).sticks, 5000);
  await sleep(1500);
  const sA = await S(); rtf.push(sA.rtf);
  ok("831 all-joint ignores the sticks (command 0 with the stick held)", sA.command.every((v) => v === 0) && (await F()).sticks[0] > 0,
     { sticks: (await F()).sticks, command: sA.command, speed: sA.speed });
  // the legs-only toggle
  await page.selectOption("#sel-arms", "legs");
  const sL = await until("831 legs-only", async () => { const s = await S(); return /831_legs_new|loco23000/.test(s.policy) && s; }, 8000);
  await until("legs net fed a command", async () => (await S()).command[0] > 0, 4000).catch(() => null);
  await sleep(1500);
  const sL2 = await S(); rtf.push(sL2.rtf);
  ok("legs-only 831 gets the sticks", sL2.command[0] > 0, { policy: sL.policy, command: sL2.command, speed: sL2.speed });
  await shot("arms-out-legs-net");
  walking = null;

  // STOP
  await sleep(300);
  walking = { vx: 0.3, vy: 0, wz: 0, duration: 2.0 };
  await post("/api/walk", walking); walking = null;
  await until("walking again", async () => (await F()).sticks, 3000);
  posing = false;
  const tStop = Date.now();
  await post("/api/stop");
  await until("sticks centred by STOP", async () => (await F()).sticks === null, 4000);
  rep.measured.stop_to_centred_s = (Date.now() - tStop) / 1000;
  await until("command 0 after STOP", async () => (await S()).command.every((v) => v === 0), 3000);
  ok("STOP -> zero command", true, `${rep.measured.stop_to_centred_s.toFixed(2)} s`);
  const back = await until("back to 830 when the weight is 0", async () => { const s = await S(); return s.policy === "locomotion_20dofs/locomotion_20dofs" && !s.armSdk && s; }, 6000);
  ok("arms released -> 830", !!back);
  await sleep(1500);
  ok("standing after it all", (await I()).baseZ > Z_UP, (await I()).baseZ.toFixed(3));
  // a policy picked by hand while following stays picked
  const pick = (await S()).policies.find((p) => p.name !== "locomotion_20dofs/locomotion_20dofs")?.name;
  await page.selectOption("#sel-policy", pick);
  await until("hand-picked policy loaded", async () => (await S()).policy === pick, 8000);
  await sleep(3000);
  ok("a hand-picked policy stays while following", (await S()).policy === pick, pick);
  rtf.push((await S()).rtf);
  rep.measured.rtf = rtf.map((v) => +v.toFixed(2));
} catch (e) {
  rep.errors.push(String(e));
  await shot("failure").catch(() => {});
} finally {
  posing = false; walking = null;
  await post("/api/stop").catch(() => {});
  await browser.close();
}
rep.shots = SHOTS;
console.log(JSON.stringify(rep, null, 1));
