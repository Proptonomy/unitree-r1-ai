// Behaviour check for the viewer: drives one page through every feature on a SPARE simulator bridge and records
// every POST it sends, so a run before a change and one after can be compared request by request.
// Never point it at a bridge that drives a real robot, or at a sim someone is using (8765).
//   HOME=$(mktemp -d) R1AI_WEB_CACHE=~/.cache/r1ai/web uv run r1ai bridge --backend sim --port 8790 --sim-seed 7 \
//     --sim-battery 100 --allow-performances --allow-modes &
//   node web/e2e/parity.mjs http://127.0.0.1:8790 / before   (then again after the change, tag "after")
// Prints a JSON report (checks: true/false or [ok, detail]); screenshots go to $SHOTS (default: the temp dir).
import { createRequire } from "module";
import { mkdirSync } from "fs";
import { tmpdir } from "os";
// Playwright is not a dependency of web/: point PLAYWRIGHT_DIR at any node_modules that has it (or install it there).
const require = createRequire((process.env.PLAYWRIGHT_DIR || new URL("../node_modules/", import.meta.url).pathname).replace(/\/?$/, "/"));
const { chromium } = require("playwright");
const [, , base, path, tag, W = "1440", H = "900"] = process.argv;
const SHOTS = (process.env.SHOTS || tmpdir()) + "/";
mkdirSync(SHOTS, { recursive: true });
const rep = { tag, checks: {}, errors: [], dialogs: 0 };
const ok = (k, v, extra) => { rep.checks[k] = extra === undefined ? !!v : [!!v, extra]; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const api = async (p, body) => (await fetch(base + p, body ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) } : {})).json();

const browser = await chromium.launch({ channel: "chrome", headless: true });
const ctx = await browser.newContext({ viewport: { width: +W, height: +H } });
await ctx.addInitScript(() => { try { localStorage.clear(); } catch {} });
const page = await ctx.newPage();
const posts = [];
page.on("request", (r) => { if (r.method() === "POST") posts.push({ t: Date.now(), url: new URL(r.url()).pathname, body: r.postData() }); });
page.on("pageerror", (e) => rep.errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error" && !/404|Failed to load resource/.test(m.text())) rep.errors.push(m.text()); });
page.on("dialog", async (d) => { rep.dialogs++; await d.dismiss(); });
const since = (t0, url) => posts.filter((p) => p.t >= t0 && (!url || p.url === url));
const shot = (n) => page.screenshot({ path: `${SHOTS}${tag}-${n}.png` });
const visible = (sel) => page.locator(sel).first().isVisible().catch(() => false);

await api("/api/stop", {});
await page.goto(base + path);
await page.waitForSelector("#stop");
await sleep(6000);  // camera, detector, first state polls
await shot("start");
// gestures and the drive pad are folded by default; 3rd person is the default view, and the checks below need the camera
if (await page.locator("#viewToggle[aria-pressed=true]").count()) await page.locator("#viewToggle").click();
if (await page.locator("#actsFold[aria-expanded=false]").count()) await page.locator("#actsFold").click();
if (await page.locator("#driveFold[aria-expanded=false]").count()) await page.locator("#driveFold").click();

// --- status pills
for (const id of ["conn", "mode", "battery", "armsPill", "att"]) ok("pill:" + id, await visible("#" + id), (await page.locator("#" + id).textContent().catch(() => "")).trim());

// --- driving: hold W, release, the readout
await page.locator("body").click({ position: { x: 720, y: 600 } }).catch(() => {});
await page.keyboard.press("Escape");  // the click may have opened the object popup
let t0 = Date.now();
await page.keyboard.down("w");
await sleep(1000);
const cmdHeld = (await page.locator("#cmdText").textContent()).trim();
await page.keyboard.up("w");
await sleep(400);
const walks = since(t0, "/api/walk"), stops = since(t0, "/api/stop");
ok("drive:W walks every ~200 ms", walks.length >= 3 && walks.length <= 7, walks.length);
ok("drive:walk body", walks[0] && JSON.parse(walks[0].body).duration === 0.4 && JSON.parse(walks[0].body).vx === 0.3, walks[0]?.body);
ok("drive:release stops", stops.length >= 1 && stops[0].t > walks[walks.length - 1].t - 250);
ok("drive:readout while held", /FWD 0\.30 m\/s/.test(cmdHeld), cmdHeld);
ok("drive:readout idle after", (await page.locator("#cmdText").textContent()).trim() === "idle");

// two keys: W+Q combine
t0 = Date.now();
await page.keyboard.down("w"); await page.keyboard.down("q"); await sleep(500);
const combo = since(t0, "/api/walk").pop();
await page.keyboard.up("q"); await page.keyboard.up("w"); await sleep(300);
ok("drive:W+Q combined", combo && JSON.parse(combo.body).wz === 0.5 && JSON.parse(combo.body).vx === 0.3, combo?.body);

// space = STOP while holding
t0 = Date.now();
await page.keyboard.down("d"); await sleep(450);
await page.keyboard.press(" ");
await sleep(500);
const afterSpace = since(t0 + 450, "/api/walk").filter((p) => p.t > since(t0, "/api/stop")[0]?.t + 50);
ok("drive:space stops and clears held", since(t0, "/api/stop").length >= 1 && afterSpace.length === 0, afterSpace.length);
await page.keyboard.up("d");

// modifiers never drive
t0 = Date.now();
await page.keyboard.down("Meta"); await page.keyboard.down("w"); await sleep(500); await page.keyboard.up("w"); await page.keyboard.up("Meta");
ok("drive:Cmd+W does not drive", since(t0, "/api/walk").length === 0);

// typing in a text field never drives, space there types
t0 = Date.now();
await page.locator("#pilotGoal").click().catch(() => {});
const goalVisible = await visible("#pilotGoal");
await page.keyboard.type("wasd q e");
await sleep(400);
ok("drive:typing does not drive", goalVisible && since(t0, "/api/walk").length === 0 && since(t0, "/api/stop").length === 0, await page.locator("#pilotGoal").inputValue().catch(() => "?"));
await page.locator("#pilotGoal").fill("").catch(() => {});
await page.locator("#pilotGoal").blur().catch(() => {});

// a key released after focus moved into a text field still stops
t0 = Date.now();
await page.keyboard.down("w"); await sleep(400);
await page.locator("#pilotGoal").focus().catch(() => {});
await page.keyboard.up("w"); await sleep(300);
ok("drive:keyup in a field still stops", since(t0, "/api/stop").length >= 1);
await page.locator("#pilotGoal").blur().catch(() => {});

// focus loss stops
t0 = Date.now();
await page.keyboard.down("w"); await sleep(400);
await page.evaluate(() => dispatchEvent(new Event("blur")));
await sleep(500);
const lastStopB = since(t0, "/api/stop").pop();
ok("drive:window blur stops", lastStopB && since(lastStopB.t + 50, "/api/walk").length === 0);
await page.keyboard.up("w");

// hidden tab stops
t0 = Date.now();
await page.keyboard.down("e"); await sleep(400);
await page.evaluate(() => { Object.defineProperty(document, "hidden", { value: true, configurable: true }); document.dispatchEvent(new Event("visibilitychange")); });
await sleep(500);
const lastStopH = since(t0, "/api/stop").pop();
ok("drive:hidden tab stops", !!lastStopH && since(lastStopH.t + 50, "/api/walk").length === 0);
await page.evaluate(() => { Object.defineProperty(document, "hidden", { value: false, configurable: true }); document.dispatchEvent(new Event("visibilitychange")); });
await page.keyboard.up("e");

// the pad: pointer down drives, pointer up stops
t0 = Date.now();
const wKey = page.locator('[data-k="w"]');
const box = await wKey.boundingBox();
await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
await page.mouse.down(); await sleep(600); await page.mouse.up(); await sleep(300);
ok("drive:pad press/release", since(t0, "/api/walk").length >= 2 && since(t0, "/api/stop").length >= 1);

// STOP button
t0 = Date.now();
await page.locator("#stop").click();
await sleep(200);
ok("stop:button posts /api/stop", since(t0, "/api/stop").length === 1);

// --- H hides the HUD; STOP stays, and space still stops
await page.keyboard.press("h");
await sleep(300);
await shot("hidden-hud");
ok("hud:H hides the cards", !(await visible("#aiPanel")) && !(await visible("#actsPanel")));
ok("hud:STOP visible with HUD hidden", await visible("#stop"));
const sb = await page.locator("#stop").boundingBox();
ok("hud:STOP fully on screen", sb && sb.x >= 0 && sb.y >= 0 && sb.x + sb.width <= +W && sb.y + sb.height <= +H, sb);
t0 = Date.now(); await page.keyboard.press(" "); await sleep(200);
ok("hud:space stops with HUD hidden", since(t0, "/api/stop").length === 1);
await page.keyboard.press("h");
await sleep(300);

// --- gestures
t0 = Date.now();
await page.locator("#gestures button", { hasText: /^Wave$/ }).click();
await sleep(300);
ok("gesture:wave posts", since(t0, "/api/gesture").some((p) => JSON.parse(p.body).name === "wave"));
await sleep(3000);

// --- routines: disabled until standing still, an on-page confirm, never a dialog
ok("routines:shown (allowed)", await visible("#routines"));
const dance = page.locator('[data-routine="dance1"], #routineBtns button').first();
ok("routines:disabled while walking", await dance.isDisabled());
await page.locator('[data-mode="stance"]').click();
await sleep(2500);
ok("routines:enabled in stance", !(await dance.isDisabled()));
await dance.click();
await sleep(200);
ok("routines:confirm on the page", await visible("#routineConfirm"), (await page.locator("#routineAsk").textContent()).trim());
await shot("routine-confirm");
t0 = Date.now();
await page.locator("#routineNo").click();
await sleep(200);
ok("routines:cancel sends nothing", !(await visible("#routineConfirm")) && since(t0, "/api/perform").length === 0);
await dance.click(); await sleep(150);
t0 = Date.now();
await page.locator("#routineYes").click();
await sleep(800);
const perf = since(t0, "/api/perform");
ok("routines:start posts once", perf.length === 1, perf[0]?.body);
const stP = await api("/api/state");
ok("routines:sim performing", !!stP.robot.performing, stP.robot.performing);
await page.locator("#stop").click(); await sleep(1500);
await page.locator('[data-mode="locomotion"]').click();
await sleep(2500);
ok("routines:back to walking", (await api("/api/state")).robot.mode === "locomotion");

// --- map: M opens the large one, Escape closes; Sim view
ok("map:card shown", await visible("#mapPanel"));
await page.keyboard.press("m"); await sleep(500);
ok("map:M opens", await visible("#mapBig"));
await page.locator('#mapBigViews [data-view="sim"], #mapBigViews button:has-text("Sim")').first().click().catch(() => {});
await sleep(800);
await shot("bigmap-sim");
await page.keyboard.press("Escape"); await sleep(300);
ok("map:Escape closes", !(await visible("#mapBig")));
await page.locator('#mapViews [data-view="memory"], #mapViews button:has-text("Memory")').first().click().catch(() => {});
ok("map:3D link", (await page.locator("#map3d").getAttribute("href")) === "/map3d");

// --- sequence drawer: run the default, the chip shows, Stop ends it
await page.locator("#drawerToggle").click(); await sleep(300);
ok("seq:drawer opens", await visible("#drawer"));
t0 = Date.now();
await page.locator("#seqRun").click();
await sleep(700);
ok("seq:run posts", since(t0, "/api/sequence").length === 1);
ok("seq:status chip", await visible("#seqPill"), (await page.locator("#seqPill").textContent()).trim());
await shot("sequence");
await page.locator("#seqStop").click(); await sleep(800);
ok("seq:stop ends", !(await visible("#seqPill")), (await page.locator("#seqStatus").textContent()).trim());
await page.keyboard.press("Escape"); await sleep(200);
ok("seq:Escape closes drawer", !(await visible("#drawer")));

// --- AI view and pilot (the sim bridge may have no model credentials: the error is the thing to compare)
t0 = Date.now();
await page.locator("#analyze").click().catch(() => {});
await sleep(4000);
ok("ai:analyze posts", since(t0, "/api/analyze").length >= 1, (await page.locator("#aiStatus").textContent().catch(() => "")).trim().slice(0, 120));
await page.locator("#pilotGoal").fill("a person");
await page.locator('[data-pmode="find"]').click();
t0 = Date.now();
await page.locator("#pilotGo").click();
await sleep(3000);
const pilotBody = since(t0, "/api/pilot")[0]?.body;
ok("pilot:go posts find", pilotBody && JSON.parse(pilotBody).mode === "find" && JSON.parse(pilotBody).goal === "a person", pilotBody);
ok("pilot:status", true, (await page.locator("#pilotStatus").textContent().catch(() => "")).trim().slice(0, 140));
await shot("pilot");
t0 = Date.now();
await page.locator("#pilotStop").dispatchEvent("click"); await sleep(1200);  // hidden once the run has ended
ok("pilot:stop", since(t0, "/api/stop").length >= 1, (await page.locator("#pilotStatus").textContent().catch(() => "")).trim().slice(0, 140));
await page.locator('[data-pmode="walk"]').click();
await page.locator("#pilotGoal").fill("");

// --- objects: click the biggest person box, the popup, Look at, then Follow and space
const dets = await page.evaluate(() => (window.r1vision ? window.r1vision.dets.filter((d) => d.label === "person") : []));
ok("objects:people detected", dets.length > 0, dets.length);
if (dets.length) {
  const d = dets.sort((a, b) => b.box.h - a.box.h)[0];
  const o = await page.locator("#videoOverlay").boundingBox();
  await page.mouse.click(o.x + (d.box.x + d.box.w / 2) * o.width, o.y + (d.box.y + d.box.h / 2) * o.height);
  await sleep(1200);
  ok("objects:popup", await visible("#objPop"), (await page.locator("#objTitle").textContent()).trim());
  await shot("popup");
  t0 = Date.now();
  await page.locator("#objLook").click(); await sleep(500);
  ok("objects:look at posts a turn", since(t0, "/api/move").length === 1 || /Already facing/.test(await page.locator("#objInfo").textContent()), since(t0, "/api/move")[0]?.body);
  await sleep(2500);
  // follow: click again on a person, Follow, then space ends it
  const d2 = (await page.evaluate(() => window.r1vision.dets.filter((x) => x.label === "person"))).sort((a, b) => b.box.h - a.box.h)[0];
  if (d2) {
    await page.mouse.click(o.x + (d2.box.x + d2.box.w / 2) * o.width, o.y + (d2.box.y + d2.box.h / 2) * o.height);
    await sleep(800);
    await page.locator("#objFollow").click().catch(() => {});
    await sleep(1500);
    ok("follow:bar shown", await visible("#followBar"), (await page.locator("#followBar").textContent()).trim());
    await shot("follow");
    t0 = Date.now();
    await page.keyboard.press(" ");
    await sleep(500);
    ok("follow:space ends it", /STOP \(space\)|ended/.test(await page.locator("#followBar").textContent()) && since(t0, "/api/stop").length >= 1, (await page.locator("#followBar").textContent()).trim());
    // and a STOP click ends a follow too
    const d3 = (await page.evaluate(() => window.r1vision.dets.filter((x) => x.label === "person"))).sort((a, b) => b.box.h - a.box.h)[0];
    if (d3) {
      await sleep(1000);
      await page.mouse.click(o.x + (d3.box.x + d3.box.w / 2) * o.width, o.y + (d3.box.y + d3.box.h / 2) * o.height);
      await sleep(800);
      await page.locator("#objFollow").click().catch(() => {});
      await sleep(800);
      await page.locator("#stop").click();
      await sleep(400);
      ok("follow:STOP button ends it", /STOP/.test(await page.locator("#followText, #followWhy").allTextContents().then((a) => a.join(" "))), (await page.locator("#followBar").textContent()).trim());
      // pilot Go ends a follow (another control took over)
      await sleep(4500);
      const d4 = (await page.evaluate(() => window.r1vision.dets.filter((x) => x.label === "person"))).sort((a, b) => b.box.h - a.box.h)[0];
      if (d4) {
        await page.mouse.click(o.x + (d4.box.x + d4.box.w / 2) * o.width, o.y + (d4.box.y + d4.box.h / 2) * o.height);
        await sleep(800);
        await page.locator("#objFollow").click().catch(() => {});
        await sleep(600);
        await page.locator("#pad").dispatchEvent("pointerdown");
        await sleep(300);
        ok("follow:pad ends it", /manual driving/.test(await page.locator("#followBar").textContent()), (await page.locator("#followBar").textContent()).trim());
        await page.locator("#stop").click();
      }
    }
  }
  // Walk to from the popup fills the pilot goal and presses Go (the page's own pilot form)
  await sleep(4500);
  const d5 = (await page.evaluate(() => window.r1vision.dets.filter((x) => x.label === "person"))).sort((a, b) => b.box.h - a.box.h)[0];
  if (d5) {
    await page.keyboard.press("h"); await sleep(200);  // with the HUD hidden: Walk to shows it again
    await page.mouse.click(o.x + (d5.box.x + d5.box.w / 2) * o.width, o.y + (d5.box.y + d5.box.h / 2) * o.height);
    await sleep(800);
    t0 = Date.now();
    await page.locator("#objWalk").click().catch(() => {});
    await sleep(800);
    const wb = since(t0, "/api/pilot")[0]?.body;
    ok("walkto:starts the pilot with the goal", wb && /^the person /.test(JSON.parse(wb).goal), wb);
    ok("walkto:shows the HUD", await visible("#aiPanel"));
    await page.locator("#stop").click(); await sleep(600);
  }
}

// --- wave back toggle and skeletons
await page.locator("#waveToggle").click(); await sleep(300);
ok("wave:toggle toast", await visible("#objToast"), (await page.locator("#objToast").textContent()).trim());
await page.locator("#waveToggle").click(); await sleep(200);
await page.keyboard.press("k"); await sleep(1500);
ok("skeletons:K toggles", (await page.locator("#skelToggle").getAttribute("aria-pressed")) === "true");
await shot("skeletons");
await page.keyboard.press("k");
// --- objects off (O)
await page.keyboard.press("o"); await sleep(300);
ok("objects:O switches off", (await page.locator("#objToggle").getAttribute("aria-pressed")) === "false");
await page.keyboard.press("o"); await sleep(300);
// --- Me opens its panel (no webcam headless)
await page.locator("#meToggle").click(); await sleep(1500);
ok("me:panel", await visible("#mePanel"), (await page.locator("#meLabel").textContent()).trim());
await page.locator("#meClose").click().catch(() => {});

ok("no browser dialogs", rep.dialogs === 0);
await api("/api/stop", {});
await shot("end");
console.log(JSON.stringify(rep, null, 1));
await browser.close();
