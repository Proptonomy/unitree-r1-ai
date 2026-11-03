// Contrast of the viewer's text over real camera frames (WCAG ratio, worst pixel under each panel, its scrim
// composited), while the sim robot turns 45 degrees between samples. Same spare bridge as parity.mjs:
//   node web/e2e/contrast.mjs http://127.0.0.1:8790 / 1280 720 8
// Lines marked LOW are under 4.5:1; the metadata grey (#8a8682) is allowed down to 3:1, as in the Proptonomy design system.
import { createRequire } from "module";
import { mkdirSync } from "fs";
import { tmpdir } from "os";
// Playwright is not a dependency of web/: point PLAYWRIGHT_DIR at any node_modules that has it (or install it there).
const require = createRequire((process.env.PLAYWRIGHT_DIR || new URL("../node_modules/", import.meta.url).pathname).replace(/\/?$/, "/"));
const { chromium } = require("playwright");
const [, , base, path = "/", W = "1440", H = "900", turns = "8"] = process.argv;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await browser.newPage({ viewport: { width: +W, height: +H } });
await page.goto(base + path);
await sleep(5000);
const worst = {};
for (let i = 0; i < +turns; i++) {
  const res = await page.evaluate(async () => {
    const img = new Image();
    img.src = "/api/frame.jpg?t=" + Date.now();
    await img.decode();
    const o = document.getElementById("videoOverlay").getBoundingClientRect();
    const c = document.createElement("canvas");
    c.width = Math.round(o.width); c.height = Math.round(o.height);
    const g = c.getContext("2d");
    g.drawImage(img, 0, 0, c.width, c.height);
    const px = g.getImageData(0, 0, c.width, c.height).data;
    const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    const L = (r, gg, b) => 0.2126 * lin(r) + 0.7152 * lin(gg) + 0.0722 * lin(b);
    const parse = (s) => { const m = s.match(/rgba?\(([^)]+)\)/); if (!m) return null; const p = m[1].split(/[ ,/]+/).filter(Boolean).map(Number); return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 }; };
    const out = {};
    const els = [...document.querySelectorAll(".glass, .pill, .tool, #cmd")].filter((e) => e.offsetParent !== null && getComputedStyle(e).visibility !== "hidden");
    for (const e of els) {
      const bg = parse(getComputedStyle(e).backgroundColor);
      if (!bg || bg.a === 0) continue;
      const r = e.getBoundingClientRect();
      const x0 = Math.max(0, Math.floor(r.left - o.left)), y0 = Math.max(0, Math.floor(r.top - o.top));
      const x1 = Math.min(c.width, Math.ceil(r.right - o.left)), y1 = Math.min(c.height, Math.ceil(r.bottom - o.top));
      let worstPx = { r: 0, g: 0, b: 0 }, wl = -1;  // outside the picture: the black letterbox
      for (let y = y0; y < y1; y += 2) for (let x = x0; x < x1; x += 2) {
        const k = (y * c.width + x) * 4, l = L(px[k], px[k + 1], px[k + 2]);
        if (l > wl) { wl = l; worstPx = { r: px[k], g: px[k + 1], b: px[k + 2] }; }
      }
      const comp = { r: bg.r * bg.a + worstPx.r * (1 - bg.a), g: bg.g * bg.a + worstPx.g * (1 - bg.a), b: bg.b * bg.a + worstPx.b * (1 - bg.a) };
      const Lbg = L(comp.r, comp.g, comp.b);
      // every text colour inside the element (its own and its descendants' with text)
      const inks = new Set();
      for (const t of [e, ...e.querySelectorAll("*")]) {
        if (![...t.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
        if (t !== e && t.closest(".btn.primary, .btn.danger, .pill.bad, .tool[aria-pressed=true], #pilotStatus[data-result], .confirm, #cmd.live, .brand .logo, [class*='bg-']") && t.closest(".btn.primary, .btn.danger, .pill.bad, .tool[aria-pressed=true], #pilotStatus[data-result], .confirm, #cmd.live, .brand .logo, [class*='bg-']") !== e) continue;  // on its own opaque fill
        if (t.offsetParent === null) continue;
        inks.add(getComputedStyle(t).color);
      }
      const name = e.id || e.className.split(" ").slice(0, 2).join(".");
      for (const ink of inks) {
        const p = parse(ink);
        if (!p) continue;
        const Lt = L(p.r * p.a + comp.r * (1 - p.a), p.g * p.a + comp.g * (1 - p.a), p.b * p.a + comp.b * (1 - p.a));
        const cr = (Math.max(Lt, Lbg) + 0.05) / (Math.min(Lt, Lbg) + 0.05);
        const key = name + " | " + ink;
        if (!(key in out) || cr < out[key].cr) out[key] = { cr: Math.round(cr * 100) / 100, bgAlpha: bg.a, worstPx };
      }
    }
    return out;
  });
  for (const [k, v] of Object.entries(res)) if (!(k in worst) || v.cr < worst[k].cr) worst[k] = v;
  await fetch(base + "/api/move", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ turn_deg: 45 }) });
  await sleep(3500);
}
const rows = Object.entries(worst).sort((a, b) => a[1].cr - b[1].cr);
for (const [k, v] of rows) console.log(String(v.cr).padStart(6), v.cr < 4.5 ? "LOW " : "    ", k, "scrim", v.bgAlpha, "over", JSON.stringify(v.worstPx));
await browser.close();
