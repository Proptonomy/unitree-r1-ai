// A task played from a laptop's keyboard by a script: real key events on the real page, reading only where things are drawn, as eyes would. Nothing here talks to the simulation
// except through the page's own /pose. Scored and recorded by the server's real check.
//
//   cd <a folder with playwright-core in node_modules>; node <this file> <http base url> <screenshot prefix> [task]
import { createRequire } from "module";
const require = createRequire(process.cwd() + "/");
const { chromium } = require("playwright-core");
const [,, url, prefix, taskId = "laundry_to_basket"] = process.argv;

const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await (await browser.newContext({ viewport: { width: 800, height: 500 } })).newPage();
const errs = []; page.on("pageerror", (e) => errs.push(String(e))); page.on("console", (m) => { if (m.type() === "error") errs.push(m.text()); });
await page.goto(url + "?play=desktop");
await page.waitForFunction(() => window.__sceneEpoch !== undefined, null, { timeout: 120000 });
const before = await page.evaluate(() => window.__sceneEpoch);
// Choosing the task with a real click, in the page's own list.
await page.waitForSelector(`#tasks button[data-task="${taskId}"]`, { timeout: 30000 });
await page.click(`#tasks button[data-task="${taskId}"]`);
await page.waitForFunction((b) => window.__sceneEpoch !== b, before, { timeout: 60000 });
await page.evaluate(() => { document.getElementById("ui").style.visibility = "hidden"; });
// A software renderer on a busy machine draws a picture or two a second, and where things are drawn is what this script steers by. So nothing is drawn while it steers, only for the
// screenshots: the input, the poses and the simulation are what's under test, and a real laptop has a GPU.
const shot = async (path) => { await page.evaluate(() => { window.__stage.world.visible = true; }); await page.waitForTimeout(1200); await page.screenshot({ path }); await page.evaluate(() => { window.__stage.world.visible = false; }); };
const GRASP = { left: [0.157, -0.082, 0.022], right: [0.157, 0.082, 0.022] };

const see = (names) => page.evaluate(([names, GRASP]) => {
  const s = window.__stage, out = {};
  const rot = (q, v) => { const [x, y, z, w] = q; const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])]; return [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]]; };
  for (const n of names) { const b = s.byName[n]; out[n] = b ? b.position.toArray() : null; }
  out.pelvis = s.pelvis.position.toArray(); const q = s.pelvis.quaternion; out.yaw = Math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
  for (const side of ["left", "right"]) { const w = s.byName[`${side}_wrist_yaw_link`]; const r = rot(w.quaternion.toArray(), GRASP[side]); const p = w.position; out[`grasp_${side}`] = [p.x + r[0], p.y + r[1], p.z + r[2]]; }
  out.task = window.__status?.task; out.holding = window.__status?.holding; out.resets = window.__status?.resets;
  return out;
}, [names, GRASP]);

async function holdKeys(keys, ms) {
  for (const k of keys) await page.keyboard.down(k);
  await page.waitForTimeout(ms);
  for (const k of keys) await page.keyboard.up(k);
}

// Move the grasp point of a hand towards a point in the world, by arrow keys, watching it: arrows right/left, up/down, Z/X reach. In the robot's own frame, as a person facing its way sees it.
async function handTo(side, target, { tol = 0.04, timeout = 25000, label = "" } = {}) {
  const t0 = Date.now();
  let e = [9, 9, 9], err = 9;
  while (Date.now() - t0 < timeout) {
    const w = await see([]);
    const g = w[`grasp_${side}`];
    const d = [target[0] - g[0], target[1] - g[1], target[2] - g[2]];
    const c = Math.cos(w.yaw), s = Math.sin(w.yaw);
    e = [c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]];     // forward, left, up
    err = Math.hypot(...e);
    if (err < tol) break;
    const keys = [];
    if (e[0] > tol / 2) keys.push("KeyX"); if (e[0] < -tol / 2) keys.push("KeyZ");
    if (e[1] > tol / 2) keys.push("ArrowLeft"); if (e[1] < -tol / 2) keys.push("ArrowRight");
    if (e[2] > tol / 2) keys.push("ArrowUp"); if (e[2] < -tol / 2) keys.push("ArrowDown");
    await holdKeys(keys, Math.min(420, Math.max(70, Math.max(...e.map(Math.abs)) / 0.45 * 700)));
    await page.waitForTimeout(160);
  }
  console.log(`  hand ${label}: ${(err * 100).toFixed(1)} cm off after ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  return err;
}

async function walkTo(x, y, { timeout = 30000, tol = 0.09 } = {}) {
  const t0 = Date.now();
  let err = 9;
  while (Date.now() - t0 < timeout) {
    const w = await see([]);
    const d = [x - w.pelvis[0], y - w.pelvis[1]];
    const c = Math.cos(w.yaw), s = Math.sin(w.yaw);
    const f = c * d[0] + s * d[1], l = -s * d[0] + c * d[1];
    err = Math.hypot(f, l);
    if (err < tol) break;
    const keys = ["ShiftLeft"];
    if (f > tol / 2) keys.push("KeyW"); if (f < -tol / 2) keys.push("KeyS");
    if (l > tol / 2) keys.push("KeyA"); if (l < -tol / 2) keys.push("KeyD");
    await holdKeys(keys, Math.min(500, 150 + 900 * err));
    await page.waitForTimeout(600);
  }
  console.log(`  walked: ${(err * 100).toFixed(1)} cm from (${x}, ${y}) after ${((Date.now() - t0) / 1000).toFixed(1)} s`);
}

async function waitRunning() {
  await page.waitForFunction(() => window.__status?.task?.phase === "running", null, { timeout: 90000 });
  console.log("  the timer is running");
}

const plans = {
  async laundry_to_basket() {
    const near = await see(["laundry"]);
    const table = near.laundry;
    console.log("  laundry drawn at", table.map((v) => +v.toFixed(2)));
    await handTo("right", [table[0] - 0.02, table[1] - 0.02, table[2] + 0.1], { label: "above the laundry" });
    await shot(`${prefix}_1_above.png`);
    await handTo("right", [table[0] - 0.02, table[1] - 0.02, table[2] + 0.055], { tol: 0.03, label: "on it" });
    await page.keyboard.press("KeyG");     // keep it closed
    await page.waitForTimeout(700);
    console.log("  holding:", (await see([])).holding);
    await holdKeys(["ArrowUp"], 500);
    await page.waitForTimeout(300);
    await walkTo(2.42, 4.08);
    await shot(`${prefix}_2_carried.png`);
    await handTo("right", [2.42, 4.4, 0.72], { label: "over the basket", timeout: 15000, tol: 0.06 });
    await shot(`${prefix}_3_over.png`);
    await page.keyboard.press("KeyG");     // let go
  },
};

await waitRunning();
await shot(`${prefix}_0_start.png`);
await plans[taskId]();
const t0 = Date.now();
while (Date.now() - t0 < 25000) {
  const t = (await see([])).task;
  if (t?.result) break;
  await page.waitForTimeout(300);
}
const end = await see(["laundry"]);
await page.evaluate(() => { document.getElementById("ui").style.visibility = "visible"; window.__stage.world.visible = true; });
await page.waitForTimeout(600);
await page.screenshot({ path: `${prefix}_4_end.png` });
console.log("task:", JSON.stringify(end.task));
console.log("resets", end.resets, "errors", errs.slice(0, 3));
await browser.close();
process.exit(end.task?.result?.success ? 0 : 1);
