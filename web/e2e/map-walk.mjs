// Click-to-Walk-to regression on a SPARE simulator. Never use the active 8765 bridge.
// Pilot POSTs are intercepted: no AI requests or autonomous movement are made.
// PLAYWRIGHT_DIR=<node_modules> node web/e2e/map-walk.mjs http://127.0.0.1:8790 /tmp/shots
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
import assert from "node:assert/strict";
const require = createRequire((process.env.PLAYWRIGHT_DIR || new URL("../node_modules/", import.meta.url).pathname).replace(/\/?$/, "/"));
const { chromium } = require("playwright");
const base = process.argv[2], shots = process.argv[3] || "/tmp/r1-map-walk-qa";
assert(base && new URL(base).port !== "8765", "Use a spare simulator bridge");
const api = async (p, body) => {
  const r = await fetch(base + p, body ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) } : {});
  assert(r.ok, `${p}: ${r.status}`); return r.json();
};
assert.equal((await api("/api/state")).robot.backend, "sim");
mkdirSync(shots, { recursive: true });
await api("/api/stop", {});
await api("/api/memory/reset", {});
await api("/api/memory/landmark", { label: "Test chair", bearing_deg: 0, distance_m: 2 });
const chosen = await api("/api/memory/landmark", { label: "Test chair", bearing_deg: 90, distance_m: 3 });
const browser = await chromium.launch({ channel: "chrome", headless: true });
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 });
await context.addInitScript(() => localStorage.clear());
const page = await context.newPage(), requests = [], errors = [];
page.on("pageerror", (e) => errors.push(e.message));
await page.route("**/api/pilot", async (route) => {
  if (route.request().method() !== "POST") return route.continue();
  requests.push(JSON.parse(route.request().postData()));
  await route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: "Test refusal: route unavailable" }) });
});
await page.goto(base);
await page.waitForSelector("#mapObject option[value='landmark:2']", { state: "attached" });
await page.waitForFunction(() => document.querySelector("#cam").naturalWidth > 0);
const card = page.locator('[data-map-actions="card"]');
await page.locator("#mapModeBtn").click();

async function clickMap(canvas, source, obj, data, touch = false, surface = page) {
  const box = await canvas.boundingBox(); assert(box);
  let x0, x1, y0, y1, minSpan;
  if (source === "memory") {
    const points = [[0, 0], ...data.path.map((p) => [p[0], p[1]]), ...data.landmarks.map((l) => [l.x, l.y]), [data.pose.x, data.pose.y]];
    x0 = Math.min(...points.map((p) => -p[1])); x1 = Math.max(...points.map((p) => -p[1]));
    y0 = Math.min(...points.map((p) => p[0])); y1 = Math.max(...points.map((p) => p[0])); minSpan = 3;
  } else { [x0, x1, y0, y1] = data.room; minSpan = 2; }
  const s = Math.min((box.width - 20) / Math.max(x1 - x0, minSpan), (box.height - 20) / Math.max(y1 - y0, minSpan));
  const wx = source === "memory" ? -obj.y : obj.pos[0], wy = source === "memory" ? obj.x : obj.pos[1];
  const x = box.x + box.width / 2 + (wx - (x0 + x1) / 2) * s;
  const y = box.y + box.height / 2 - (wy - (y0 + y1) / 2) * s;
  if (touch) await surface.touchscreen.tap(x, y); else await surface.mouse.click(x, y);
}

await clickMap(page.locator("#memMap"), "memory", chosen, await api("/api/memory"));
await page.waitForFunction(() => document.querySelector("#mapObject").value === "landmark:2");
assert.equal(requests.length, 0, "Selection alone must never start walking");
const smallMap = await page.locator("#mapPanel").boundingBox();
const smallAction = await card.getByRole("button", { name: "Walk to", exact: true }).boundingBox();
assert(smallAction && smallAction.y >= smallMap.y && smallAction.y + smallAction.height < smallMap.y + smallMap.height,
  "Small map Walk to must stay visible without scrolling");
await page.screenshot({ path: `${shots}/map-walk-memory-desktop.png` });
await page.locator('[data-pmode="find"]').click();
await page.locator("#engineMenu").click();
await page.locator('[data-engine="gemini"]').click();
await page.evaluate(() => { document.querySelector("#pilotGoal").dataset.targetBox = JSON.stringify({ x: 0.1, y: 0.1, w: 0.2, h: 0.2 }); });
await card.getByRole("button", { name: "Walk to", exact: true }).click();
await page.waitForFunction(() => document.querySelector("#pilotStatus").textContent.includes("Test refusal"));
assert.equal(requests.length, 1);
assert.equal(requests[0].mode, "walk"); assert.equal(requests[0].engine, "gemini");
assert.equal(requests[0].map_target.source, "memory"); assert.equal(requests[0].map_target.key, String(chosen.id));
assert.equal(requests[0].map_target.label, "Test chair"); assert.equal(requests[0].max_forward_m, 5);
assert.equal(requests[0].target_box, undefined);

await page.locator("#pilotGoal").fill("the glass door");
await page.locator("#pilotGo").click();
await page.waitForTimeout(150);
assert.equal(requests.length, 2); assert.equal(requests[1].map_target, undefined);
assert.equal(requests[1].target_box, undefined);
await page.locator("#stop").click();

await page.locator("#mapEnlarge").click();
const big = page.locator("#mapBig"), canvas = page.locator("#mapBigCanvas");
const bounds = await canvas.boundingBox(); assert(bounds);
await page.mouse.move(bounds.x + 30, bounds.y + 30); await page.mouse.down();
await page.mouse.move(bounds.x + 65, bounds.y + 50, { steps: 6 }); await page.mouse.up();
assert.equal(await page.locator("#mapBigObject").inputValue(), "landmark:2", "Dragging must not pick another object");
await canvas.dispatchEvent("pointerdown", { pointerId: 21, pointerType: "touch", button: 0, clientX: bounds.x + 50, clientY: bounds.y + 50 });
await canvas.dispatchEvent("pointerdown", { pointerId: 22, pointerType: "touch", button: 0, clientX: bounds.x + 90, clientY: bounds.y + 50 });
await canvas.dispatchEvent("pointerup", { pointerId: 21, pointerType: "touch", button: 0, clientX: bounds.x + 50, clientY: bounds.y + 50 });
await canvas.dispatchEvent("pointerup", { pointerId: 22, pointerType: "touch", button: 0, clientX: bounds.x + 90, clientY: bounds.y + 50 });
assert.equal(await page.locator("#mapBigObject").inputValue(), "landmark:2", "Pinching must not select an object");
await big.getByRole("radio", { name: "Sim", exact: true }).click();
assert.equal(await page.locator("#mapBigObject").inputValue(), "", "Changing views clears selection");
await big.getByRole("radio", { name: "Whole", exact: true }).click();
const world = await api("/api/sim/world"), pillar = world.pillars[0];
await clickMap(canvas, "sim", pillar, world);
await page.waitForFunction(() => document.querySelector("#mapBigObject").value === "pillar:0");
await page.screenshot({ path: `${shots}/map-walk-sim-desktop.png` });
await big.getByRole("button", { name: "Walk to", exact: true }).click();
await page.waitForTimeout(200);
assert.equal(requests.length, 3); assert.equal(requests[2].map_target.source, "sim");
assert.equal(requests[2].map_target.key, "0"); assert.equal(requests[2].map_target.kind, "pillar");
assert.equal(requests[2].map_target.x, undefined, "Browser positions must not become trusted navigation coordinates");
assert.equal(await big.isVisible(), false);

await page.locator("#mapViews").getByRole("radio", { name: "Memory", exact: true }).click();
await page.locator("#mapObject").selectOption("landmark:2");
await api("/api/memory/reset", {});
await page.waitForFunction(() => document.querySelector("#mapObject").value === "");
assert.equal(await card.getByRole("button", { name: "Walk to", exact: true }).count(), 0);
assert.deepEqual(errors, []);
await context.close();

// Phone layout, touch-sized picking on a high-DPI canvas, with the real map geometry.
const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
const mobile = await phone.newPage();
await mobile.goto(base);
await mobile.locator("#mapEnlarge").click();
await mobile.locator("#mapBigViews").getByRole("radio", { name: "Sim", exact: true }).click();
await mobile.locator("#mapBig").getByRole("radio", { name: "Whole", exact: true }).click();
await clickMap(mobile.locator("#mapBigCanvas"), "sim", pillar, world, true, mobile);
await mobile.waitForFunction(() => document.querySelector("#mapBigObject").value === "pillar:0");
await mobile.screenshot({ path: `${shots}/map-walk-sim-phone.png` });
const action = await mobile.locator('#mapBig [data-map-actions="big"]').getByRole("button", { name: "Walk to", exact: true }).boundingBox();
assert(action && action.x >= 0 && action.y >= 0 && action.x + action.width <= 390 && action.y + action.height <= 844, "Phone Walk to must fit on screen");
await phone.close();
await browser.close();
console.log(JSON.stringify({ passed: true, pilotRequests: requests.length, errors, screenshots: shots }));
