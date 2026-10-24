// Objects on the live camera: boxes from an on-device detector (MediaPipe Tasks Vision, Apache-2.0) running in a
// worker (vision-worker.js), so a slow detection never delays driving or STOP.
// Hooks from index.html: #cam (the MJPEG <img>), #videoOverlay (exactly over the visible picture), #popupLayer,
// #overlayTools (status bar), window.r1 = { post, q, headers, css, $, held, stopAll }.
// Nothing here moves the robot.
const { css, $ } = window.r1;
const TASKS_VISION = "0.10.35";  // keep in step with scripts/fetch_web_models.sh
const GCS = "https://storage.googleapis.com/mediapipe-models";
const SOURCES = {
  libs: [["local", location.origin + "/vendor/tasks-vision/" + TASKS_VISION], ["CDN", "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + TASKS_VISION]],
  models: {  // [the bridge's cached copy, the internet]
    lite2: [location.origin + "/vendor/models/efficientdet_lite2.tflite", GCS + "/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite"],
    lite0: [location.origin + "/vendor/models/efficientdet_lite0.tflite", GCS + "/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite"],
    seg: [location.origin + "/vendor/models/magic_touch.tflite", GCS + "/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite"],
  },
  scoreThreshold: 0.3,  // people on the fisheye often score 0.3-0.5; "someone close" must not miss them
};
const SHOW_MIN = 0.35;      // boxes drawn from this score (people from 0.3)
const DETECT_W = 480;       // frames go to the detector at this width (the model resamples to 320-448 anyway)
const MIN_PERIOD_MS = 66;   // at most ~15 detections a second
const OBJ_KEY = "r1ai.viewer.objects";
// A person this tall in the frame (fraction of its height) is about 3 m away on the robot's fisheye (photos from
// 2026-10-24: 0.40 ~ 3.5 m, 0.50 ~ 2.5-3 m, 0.63 ~ 2 m, 0.8-1.0 within 1.5 m). Drawn red as "close".
const CLOSE_PERSON_H = 0.45;

const link = document.createElement("link");
link.rel = "stylesheet"; link.href = "/static/vision-overlay.css";
document.head.append(link);

const cam = $("cam"), overlay = $("videoOverlay");
const canvas = document.createElement("canvas");
canvas.id = "objects";
canvas.setAttribute("aria-label", "Objects detected on the camera view");
overlay.append(canvas);
const toggle = document.createElement("button");
toggle.id = "objToggle"; toggle.className = "tool"; toggle.title = "Show or hide detected objects (O)";
toggle.innerHTML = '<svg class="ico" viewBox="0 0 24 24"><rect x="3" y="5" width="11" height="9" rx="1.5"/><rect x="10" y="10" width="11" height="9" rx="1.5"/></svg><span class="lbl">Objects</span><kbd>O</kbd>';
const statPill = document.createElement("span");
statPill.id = "objStat"; statPill.className = "pill"; statPill.hidden = true;
$("overlayTools").append(statPill, toggle);

const stats = { fps: 0, ms: 0, delegate: null, model: null, from: null, skipped: [], error: null, frames: 0 };
let objectsOn = true;
try { objectsOn = localStorage.getItem(OBJ_KEY) !== "off"; } catch (e) {}
let worker = null, ready = false, busy = false, busySince = 0, lastSent = 0;
let dets = [], detAt = -1e9, frameAt = -1e9, lastSig = null;
// read-only view for the viewer tests and for debugging in the console
window.r1vision = { stats, get dets() { return dets; }, get detAt() { return detAt; }, get frameAt() { return frameAt; } };

const pct = (v) => Math.round(v * 100) + "%";
const shown = (d) => d.score >= (d.label === "person" ? 0.3 : SHOW_MIN);
const personClose = (d) => d.label === "person" && d.score >= 0.3 && d.box.h >= CLOSE_PERSON_H;

// --- drawing: the canvas fills #videoOverlay, which index.html keeps exactly over the letterboxed picture
function picture() {
  let w = overlay.clientWidth, h = overlay.clientHeight;
  if (!w || !h) {  // fallback: compute the object-fit: contain rect from #cam
    const nw = cam.naturalWidth, nh = cam.naturalHeight;
    if (!nw || !nh || !cam.clientWidth) return null;
    const s = Math.min(cam.clientWidth / nw, cam.clientHeight / nh);
    w = nw * s; h = nh * s;
  }
  return { w, h };
}
function fitCanvas(r) {
  const dpr = window.devicePixelRatio || 1, W = Math.round(r.w * dpr), H = Math.round(r.h * dpr);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  return dpr;
}
function boxLabel(g, x, y, text, fg, bg, minY) {
  g.font = "600 11px -apple-system, BlinkMacSystemFont, system-ui, sans-serif";
  const w = g.measureText(text).width + 10, h = 18, ty = y - h - 2 < minY ? Math.max(y, minY) + 2 : y - h - 2;
  g.fillStyle = bg; g.beginPath(); if (g.roundRect) g.roundRect(x, ty, w, h, 5); else g.rect(x, ty, w, h); g.fill();
  g.fillStyle = fg; g.fillText(text, x + 5, ty + 12.5);
}
function draw() {
  const r = picture(), g = canvas.getContext("2d");
  g.setTransform(1, 0, 0, 1, 0, 0);
  if (!r) { g.clearRect(0, 0, canvas.width, canvas.height); return; }
  const dpr = fitCanvas(r);
  g.clearRect(0, 0, canvas.width, canvas.height);
  if (!objectsOn) return;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const acc = css("--accent") || "#64d2ff", danger = css("--danger") || "#ff453a";
  // the status bar floats over the top of the video on a wide screen: keep labels below it
  const minY = Math.max(0, $("topbar").getBoundingClientRect().bottom - overlay.getBoundingClientRect().top);
  for (const d of dets) {
    if (!shown(d)) continue;
    const x = d.box.x * r.w, y = d.box.y * r.h, w = d.box.w * r.w, h = d.box.h * r.h, close = personClose(d);
    g.lineWidth = 4; g.strokeStyle = "rgba(0,0,0,0.5)"; g.strokeRect(x, y, w, h);  // halo: readable on bright video
    g.lineWidth = 2; g.strokeStyle = close ? danger : acc; g.strokeRect(x, y, w, h);
    boxLabel(g, x, y, `${d.label} ${pct(d.score)}${close ? " · close" : ""}`, close ? "#fff" : "#111", close ? danger : acc, minY);
  }
}
if ("ResizeObserver" in window) new ResizeObserver(draw).observe(overlay);
addEventListener("r1:videorect", draw);

// --- detector worker
function setStat(text, bad) {
  statPill.hidden = false; statPill.textContent = text; statPill.className = "pill" + (bad ? " bad" : "");
}
function startWorker() {
  if (worker) return;
  if (!window.Worker || !window.OffscreenCanvas) { stats.error = "this browser cannot run the detector"; setStat("objects: unsupported", true); return; }
  try { worker = new Worker("/static/vision-worker.js", { type: "module" }); }
  catch (e) { stats.error = String(e); setStat("objects: unavailable", true); return; }
  setStat("objects: loading…");
  worker.onmessage = onWorker;
  worker.onerror = (e) => { stats.error = e.message || "worker failed"; setStat("objects: failed", true); ready = false; };
  worker.postMessage({ type: "init", sources: SOURCES });
}
let fpsCount = 0, fpsT = performance.now();
const msHist = [];
function onWorker(ev) {
  const m = ev.data;
  if (m.type === "ready") {
    ready = true; Object.assign(stats, { delegate: m.delegate, model: m.model, from: m.from, skipped: m.skipped || [], error: null });
    setStat(`objects ${m.delegate}`);
    statPill.title = `EfficientDet-${m.model} on the ${m.delegate}, loaded from ${m.from === "local" ? "the bridge" : "the internet"}` + (stats.skipped.length ? ` (${stats.skipped.join("; ")})` : "");
    pump(); return;
  }
  if (m.type === "det") {
    busy = false;
    if (!objectsOn) return;
    dets = m.dets; detAt = m.t; stats.frames++;
    if (m.sig !== lastSig) { lastSig = m.sig; frameAt = m.t; }
    msHist.push(m.ms); if (msHist.length > 30) msHist.shift();
    fpsCount++;
    const now = performance.now();
    if (now - fpsT >= 1000) {
      stats.fps = Math.round(fpsCount * 10000 / (now - fpsT)) / 10; fpsCount = 0; fpsT = now;
      stats.ms = Math.round([...msHist].sort((a, b) => a - b)[msHist.length >> 1]);
      setStat(`objects ${Math.round(stats.fps)} fps`);
    }
    draw();
    dispatchEvent(new CustomEvent("r1:detections", { detail: { dets, t: m.t } }));
    setTimeout(pump, Math.max(0, MIN_PERIOD_MS - (performance.now() - m.t)));
    return;
  }
  if (m.type === "error") {
    if (m.of === "detect") { busy = false; return; }
    if (m.of !== "init") { dispatchEvent(new CustomEvent("r1:visionerror", { detail: m })); return; }
    stats.error = m.error; setStat("objects: no model", true);
  }
}
async function grab(width) {
  const w = Math.min(width, cam.naturalWidth), h = Math.round(w * cam.naturalHeight / cam.naturalWidth);
  return createImageBitmap(cam, { resizeWidth: w, resizeHeight: h, resizeQuality: "medium" });
}
async function pump() {
  const now = performance.now();
  if (busy && now - busySince > 3000) busy = false;  // a lost reply must not stop detection for good
  if (!objectsOn || !ready || busy || document.hidden || $("camPanel").hidden || !cam.naturalWidth) return;
  if (now - lastSent < MIN_PERIOD_MS) { setTimeout(pump, MIN_PERIOD_MS - (now - lastSent) + 1); return; }  // timers can fire a bit early
  busy = true; busySince = lastSent = now;
  try {
    const bitmap = await grab(DETECT_W);
    worker.postMessage({ type: "detect", bitmap, t: now }, [bitmap]);
  } catch (e) { busy = false; }
}
setInterval(pump, 250);  // restarts the loop after a pause (hidden tab, camera reconnect); results chain the rest

// --- Objects toggle (O): off stops detection and clears the boxes
function setObjects(on) {
  objectsOn = on;
  try { localStorage.setItem(OBJ_KEY, on ? "on" : "off"); } catch (e) {}
  toggle.setAttribute("aria-pressed", String(on));
  document.body.classList.toggle("objects-on", on);
  if (!on) { dets = []; setStat("objects off"); dispatchEvent(new CustomEvent("r1:objectsoff")); }
  else { startWorker(); if (ready) setStat(`objects ${stats.delegate}`); pump(); }
  draw();
}
toggle.onclick = () => setObjects(!objectsOn);
addEventListener("keydown", (e) => {
  if (e.key !== "o" && e.key !== "O") return;
  const t = e.target;  // same rule as the page's typingIn(): never act while typing
  if (t && t.closest && (t.closest("textarea, select, [contenteditable]") || (t.tagName === "INPUT" && !["checkbox", "radio", "button", "submit", "reset", "range"].includes(t.type)))) return;
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  setObjects(!objectsOn);
});

setObjects(objectsOn);
