// Objects on the live camera: boxes from an on-device detector (MediaPipe Tasks Vision, Apache-2.0) running in a
// worker (vision-worker.js), so a slow detection never delays driving or STOP.
// Hooks from index.html: #cam (the MJPEG <img>), #videoOverlay (exactly over the visible picture), #popupLayer,
// #overlayTools (status bar), window.r1 = { post, q, headers, css, $, held, stopAll }.
// Nothing here moves the robot unless the person presses an action in the popup (Look at, Walk to, Follow).
const { css, $, post, q, headers, held, stopAll } = window.r1;
await import("/static/vision-follow.js");  // pure helpers (bearing, matching, Follow decision): window.R1Follow
await import("/static/vision-poses.js");   // poses -> gestures, ported from poses.py: window.R1Poses
const F = window.R1Follow, PZ = window.R1Poses;
const TASKS_VISION = "0.10.35";  // keep in step with scripts/fetch_web_models.sh
const GCS = "https://storage.googleapis.com/mediapipe-models";
const SOURCES = {
  libs: [["local", location.origin + "/vendor/tasks-vision/" + TASKS_VISION], ["CDN", "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + TASKS_VISION]],
  models: {  // [the bridge's cached copy, the internet]
    lite2: [location.origin + "/vendor/models/efficientdet_lite2.tflite", GCS + "/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite"],
    lite0: [location.origin + "/vendor/models/efficientdet_lite0.tflite", GCS + "/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite"],
    seg: [location.origin + "/vendor/models/magic_touch.tflite", GCS + "/interactive_segmenter/magic_touch/float32/1/magic_touch.tflite"],
    pose: [location.origin + "/vendor/models/pose_landmarker_lite.task", GCS + "/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"],
  },
  detectWidth: 480,       // each pass goes to the detector at this width (the model resamples to 448 anyway)
  crop: { x: 0.25, y: 0.1, w: 0.5, h: 0.75 },  // the centre pass: ±36° around straight ahead, from above head height to ~1 m ahead on the floor
  scoreThreshold: 0.12,  // the worker returns everything from here; MIN_SCORE below decides what counts
};
// What counts, per class. People and animals count from a low score: a person close and unboxed is the case the
// "close" warning and Follow rely on, and on the fisheye people often score 0.15-0.4 even close up. On the robot's
// photos every person box from 0.15 up was on a real person (or a second box on one); the background noise (books,
// plants) stays under 0.12. Everything else from 0.35, to keep the clutter down. Together with the worker's 2x centre
// pass (venue sim 2026-10-24, one person 1-5 m away, 112 poses x 12 frames): people 2-3 m ahead outdoors boxed in
// 100% of frames (was 42% at 0.3 without the centre pass), 4-5 m 100% (was 19%); a small dog 1-3.4 m away 100%
// (was 0% outdoors).
const MIN_SCORE = { person: 0.15, dog: 0.2, cat: 0.2 };
const SHOW_MIN = 0.35;
const HOLD_MS = 1100;  // keep a person box that flickered out during a turn for up to ~1.1 s so Follow doesn't drop track
const DETECT_W = 480;       // click-to-segment frames
const GRAB_W = 960;         // detection frames: the worker makes a whole picture and a 2x centre crop from these
const MIN_PERIOD_MS = 66;   // at most ~15 detections a second while Follow, skeletons or Wave back need them fast...
const IDLE_PERIOD_MS = 250; // ...otherwise ~4: the boxes are only to look at then
const OBJ_KEY = "r1ai.viewer.objects";
// A person this tall in the frame (fraction of its height) is about 3 m away on the robot's fisheye (photos from
// 2026-10-24: 0.40 ~ 3.5 m, 0.50 ~ 2.5-3 m, 0.63 ~ 2 m, 0.8-1.0 within 1.5 m). A dog or cat counts as close from
// about 1.5 m (by where its box meets the floor; vision-follow.js). Both are drawn red as "close".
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
toggle.id = "objToggle"; toggle.className = "tool"; toggle.title = "Show or hide detected objects (O). The number is how many are in view.";
toggle.innerHTML = '<svg class="ico" viewBox="0 0 24 24"><rect x="3" y="5" width="11" height="9" rx="1.5"/><rect x="10" y="10" width="11" height="9" rx="1.5"/></svg><span class="lbl">Objects</span><span class="objstat" id="objStat"></span><span class="objcount" id="objCount" aria-label="objects in view"></span>';
// the shortcut lives in the title: a <kbd>O</kbd> badge read as a zero object count
// the detector's state (loading, fps, failed) rides on the button, not in a pill of its own
const statPill = toggle.querySelector("#objStat");
const TOGGLE_TITLE = toggle.title;
let statDetail = "";
const skelToggle = document.createElement("button");
skelToggle.id = "skelToggle"; skelToggle.className = "tool"; skelToggle.title = "Show skeletons on the people in view (K)";
skelToggle.innerHTML = '<svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="4.5" r="2"/><path d="M12 7v7M7 10l5-2 5 2M9 21l3-7 3 7"/></svg><kbd>K</kbd>';
skelToggle.setAttribute("aria-label", "Skeletons (K)");
const waveToggle = document.createElement("button");
waveToggle.id = "waveToggle"; waveToggle.className = "tool";
waveToggle.title = "Wave back: when someone in view waves at the robot, it plays its wave gesture (then waits 10 s). Gestures only, never walking. Off after a reload.";
waveToggle.innerHTML = '<svg class="ico" viewBox="0 0 24 24"><path d="M7 11V6a1.5 1.5 0 0 1 3 0v4M10 10V4.5a1.5 1.5 0 0 1 3 0V10M13 10V5.5a1.5 1.5 0 0 1 3 0V12M16 9.5a1.5 1.5 0 0 1 3 0V14a7 7 0 0 1-12 4l-3-4.5a1.5 1.5 0 0 1 2.5-1.6L7 13"/></svg>';
waveToggle.setAttribute("aria-label", "Wave back");  // icon only: the status bar is full; the title explains it
$("overlayTools").append(waveToggle, skelToggle, toggle);

const stats = { fps: 0, ms: 0, delegate: null, model: null, from: null, skipped: [], error: null, frames: 0 };
let objectsOn = true;
try { objectsOn = localStorage.getItem(OBJ_KEY) !== "off"; } catch (e) {}
let worker = null, ready = false, busy = false, busySince = 0, lastSent = 0;
let dets = [], detAt = -1e9, frameAt = -1e9, lastSig = null;
let view = [];  // what is drawn: F.smoothView tracks over the detections (dets stays raw for Follow)
// read-only view for the viewer tests and for debugging in the console
window.r1vision = { stats, get dets() { return dets; }, get view() { return view; }, get detAt() { return detAt; }, get frameAt() { return frameAt; }, get following() { return follow ? follow.st : null; } };

const pct = (v) => Math.round(v * 100) + "%";
const need = (d) => MIN_SCORE[d.label] ?? SHOW_MIN;
const shown = (d) => d.score >= need(d);
const period = () => follow || skeletonsOn || waveBackOn ? MIN_PERIOD_MS : IDLE_PERIOD_MS;
const personClose = (d) => d.label === "person" && d.score >= MIN_SCORE.person && d.box.h >= CLOSE_PERSON_H;
let sel = null;  // the clicked object: {id, label, score, box, clickBox, name, maskCanvas}
let follow = null;  // {st, timer}: a running Follow (see below)

// A weak box mostly inside a stronger one of the same class is a second box on the same thing: drop it.
function dedupe(ds) {
  return ds.filter((d) => d.score >= 0.3 || !ds.some((o) => o !== d && o.label === d.label && o.score > d.score && inside(d.box, o.box) > 0.7));
}
function inside(b, o) {
  const w = Math.min(b.x + b.w, o.x + o.w) - Math.max(b.x, o.x), h = Math.min(b.y + b.h, o.y + o.h) - Math.max(b.y, o.y);
  return w > 0 && h > 0 ? (w * h) / (b.w * b.h || 1) : 0;
}

// Extract a 12-bin normalized RGB appearance signature from the inner 50% of a bounding box on #cam
const sigCanvas = document.createElement("canvas");
sigCanvas.width = 16; sigCanvas.height = 16;
const sigCtx = sigCanvas.getContext("2d", { willReadFrequently: true });
function computeBoxSig(box) {
  try {
    const nw = cam.naturalWidth, nh = cam.naturalHeight;
    if (!nw || !nh) return null;
    const sx = Math.max(0, Math.min(nw - 2, (box.x + box.w * 0.25) * nw));
    const sy = Math.max(0, Math.min(nh - 2, (box.y + box.h * 0.2) * nh));
    const sw = Math.max(2, Math.min(nw - sx, box.w * 0.5 * nw));
    const sh = Math.max(2, Math.min(nh - sy, box.h * 0.6 * nh));
    sigCtx.drawImage(cam, sx, sy, sw, sh, 0, 0, 16, 16);
    const data = sigCtx.getImageData(0, 0, 16, 16).data;
    const hist = new Array(12).fill(0);
    for (let i = 0; i < data.length; i += 4) {
      hist[Math.min(3, data[i] >> 6)]++;
      hist[4 + Math.min(3, data[i + 1] >> 6)]++;
      hist[8 + Math.min(3, data[i + 2] >> 6)]++;
    }
    const norm = Math.hypot(...hist) || 1;
    return hist.map((v) => Math.round((v / norm) * 1000) / 1000);
  } catch (e) {
    return null;
  }
}

// People who drop out of one frame (scores flicker around the threshold) are kept for HOLD_MS where they were,
// marked held, unless a current person box overlaps them.
let recentPeople = [];  // [{d, t}]
function withHeld(cur, t) {
  for (const d of cur) {
    if (!d.sig) d.sig = computeBoxSig(d.box);
  }
  const people = cur.filter((d) => d.label === "person");
  const held = recentPeople.filter((r) => t - r.t <= HOLD_MS && !people.some((p) => F.iou(p.box, r.d.box) > 0.3))
    .map((r) => Object.assign({}, r.d, { held: true }));
  recentPeople = people.map((d) => ({ d, t })).concat(recentPeople.filter((r) => t - r.t <= HOLD_MS && !people.some((p) => F.iou(p.box, r.d.box) > 0.3)));
  return cur.concat(held);
}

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
  if (skeletonsOn) drawSkeletons(g, r);  // under the boxes
  const target = follow ? follow.st.box : null, ok = css("--ok") || "#34c759";
  const selBox = sel && sel.label ? sel.box : null;
  for (const d of view) {
    if (!d.on) continue;
    const x = d.box.x * r.w, y = d.box.y * r.h, w = d.box.w * r.w, h = d.box.h * r.h, close = personClose(d) || F.animalClose(d);
    const isTarget = target && F.iou(d.box, target) > 0.5;
    const isSelected = selBox && (d.box === selBox || F.iou(d.box, selBox) > 0.5);
    const col = close ? danger : isTarget ? ok : isSelected ? "#ffd60a" : acc;
    g.lineWidth = isTarget || isSelected ? 5 : 4; g.strokeStyle = "rgba(0,0,0,0.55)"; g.strokeRect(x, y, w, h);  // halo: readable on bright video
    if (isSelected) {
      g.fillStyle = "rgba(255, 214, 10, 0.14)";
      g.fillRect(x, y, w, h);
    } else if (isTarget) {
      g.fillStyle = "rgba(52, 199, 89, 0.14)";
      g.fillRect(x, y, w, h);
    }
    if (d.held) g.setLineDash([5, 4]);  // missed in this frame, kept for a moment
    g.lineWidth = isTarget || isSelected ? 3.5 : 2; g.strokeStyle = col; g.strokeRect(x, y, w, h); g.setLineDash([]);
    boxLabel(g, x, y, `${d.label} ${pct(d.score)}${close ? " · close" : ""}${isTarget ? " · following" : isSelected ? " · selected" : ""}`, close ? css("--on-danger") || "#fff" : "#111", col, minY);
  }
  if (sel && !sel.label && sel.box) {  // a clicked thing the detector has no name for: its outline's box
    g.setLineDash([6, 4]); g.lineWidth = 2; g.strokeStyle = acc;
    g.strokeRect(sel.box.x * r.w, sel.box.y * r.h, sel.box.w * r.w, sel.box.h * r.h); g.setLineDash([]);
  }
  // Draw estimated floor path & calibration HUD when Follow is active (or when a target box is selected)
  const activeBox = target || selBox;
  const activeLabel = follow ? follow.st.label : (sel && sel.label);
  if (activeBox && activeLabel) {
    const tx = (activeBox.x + activeBox.w / 2) * r.w;
    const ty = Math.min(r.h - 8, (activeBox.y + activeBox.h) * r.h);
    const sx = r.w * 0.5, sy = r.h - 4;
    const pathCol = target ? ok : "#ffd60a";
    // Curved floor trajectory from robot feet (bottom center) to target base
    g.save();
    g.strokeStyle = pathCol;
    g.lineWidth = 3;
    g.setLineDash([8, 5]);
    g.beginPath();
    g.moveTo(sx, sy);
    g.quadraticCurveTo(sx + (tx - sx) * 0.35, sy - (sy - ty) * 0.55, tx, ty);
    g.stroke();
    g.setLineDash([]);
    // Target floor waypoint ring
    g.fillStyle = pathCol;
    g.beginPath();
    g.arc(tx, ty, 5, 0, Math.PI * 2);
    g.fill();
    const pathInfo = follow && follow.st.path ? follow.st.path : F.buildPathPlan(F.bearingDeg(activeBox.x + activeBox.w / 2), F.estimateDistanceM(activeLabel, activeBox), 1.0, 1.0);
    const calTxt = follow && follow.st.turnGain && Math.abs(follow.st.turnGain - 1) > 0.02 ? ` · cal ${follow.st.turnGain.toFixed(2)}×` : "";
    boxLabel(g, Math.max(8, Math.min(r.w - 150, tx - 55)), Math.min(r.h - 22, ty + 6), `path ~${pathInfo.distance_m.toFixed(1)}m · ${pathInfo.bearing_deg > 0 ? "+" : ""}${pathInfo.bearing_deg}°${calTxt}`, "#111", pathCol, minY);
    g.restore();
  }
}
if ("ResizeObserver" in window) new ResizeObserver(draw).observe(overlay);
addEventListener("r1:videorect", draw);

// --- detector worker
function setStat(text, bad) {
  // "objects 4 fps" -> "4 fps" on the button; the whole status goes in its tooltip
  statPill.textContent = text.replace(/^objects:?\s*/, ""); statPill.classList.toggle("bad", !!bad);
  toggle.title = TOGGLE_TITLE + "\nStatus: " + text + (statDetail ? "\n" + statDetail : "");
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
    statDetail = `EfficientDet-${m.model} on the ${m.delegate}, loaded from ${m.from === "local" ? "the bridge" : "the internet"}` + (stats.skipped.length ? ` (${stats.skipped.join("; ")})` : "");
    pump(); return;
  }
  if (m.type === "det") {
    busy = false;
    if (!objectsOn) return;
    dets = withHeld(dedupe(m.dets.filter(shown)), m.t); detAt = m.t; stats.frames++;
    view = F.smoothView(view, dedupe(m.dets), m.t, need);
    autoRemember(view, m.t);
    onPoses(m.poses, m.t);
    if (m.sig !== lastSig) { lastSig = m.sig; frameAt = m.t; }
    msHist.push(m.ms); if (msHist.length > 30) msHist.shift();
    fpsCount++;
    const now = performance.now();
    if (now - fpsT >= 1000) {
      stats.fps = Math.round(fpsCount * 10000 / (now - fpsT)) / 10; fpsCount = 0; fpsT = now;
      stats.ms = Math.round([...msHist].sort((a, b) => a - b)[msHist.length >> 1]);
      setStat(`objects ${Math.round(stats.fps)} fps`);
    }
    if (sel && sel.label) {  // keep tracking the selected bounding box live while the popup is open
      const t = F.match(dets, sel.label, sel.box, sel.vel);
      if (t) {
        const prevCx = sel.box.x + sel.box.w / 2, prevCy = sel.box.y + sel.box.h / 2;
        const curCx = t.box.x + t.box.w / 2, curCy = t.box.y + t.box.h / 2;
        sel.vel = { vx: (curCx - prevCx) * 0.5, vy: (curCy - prevCy) * 0.5 };
        sel.box = t.box;
        sel.score = t.score;
        if (!pop.hidden) { updatePop(); placePop(); }
      }
    }
    draw();
    const n = view.filter((k) => k.on).length;
    $("objCount").textContent = n ? String(n) : "";
    dispatchEvent(new CustomEvent("r1:detections", { detail: { dets, t: m.t } }));
    setTimeout(pump, Math.max(0, period() - (performance.now() - m.t)));
    return;
  }
  if (m.type === "seg") { onSegment(m); return; }
  if (m.type === "error") {
    if (m.of === "segment") { if (sel && sel.id === m.id) info("Couldn't outline it: " + m.error); return; }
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
  if (now - lastSent < period()) { setTimeout(pump, period() - (now - lastSent) + 1); return; }  // timers can fire a bit early
  busy = true; busySince = lastSent = now;
  try {
    const bitmap = await grab(GRAB_W);
    worker.postMessage({ type: "detect", bitmap, t: now, pose: skeletonsOn || waveBackOn }, [bitmap]);
  } catch (e) { busy = false; }
}
setInterval(pump, 250);  // restarts the loop after a pause (hidden tab, camera reconnect); results chain the rest

// --- the follow banner (in #popupLayer, below STOP)
const bar = document.createElement("div");
bar.id = "followBar"; bar.className = "glass"; bar.hidden = true; bar.setAttribute("role", "status");
bar.innerHTML = '<span id="followText"></span><span id="followWhy"></span><button class="btn" id="followStop">Stop</button>';
$("popupLayer").append(bar);
const B = (id) => bar.querySelector("#" + id);
function placeBar() {  // phone: along the bottom of the video, clear of the battery chip at its top; wide: CSS (under the status bar)
  if (bar.hidden) return;
  if (innerWidth > 760) { bar.style.top = ""; return; }
  const o = overlay.getBoundingClientRect();
  bar.style.top = Math.round(Math.max(8, o.bottom - bar.offsetHeight - 10)) + "px";
}
addEventListener("r1:videorect", placeBar);
addEventListener("resize", placeBar);
addEventListener("scroll", placeBar, { passive: true });

// --- Objects toggle (O): off stops detection and clears the boxes
function setObjects(on) {
  objectsOn = on;
  try { localStorage.setItem(OBJ_KEY, on ? "on" : "off"); } catch (e) {}
  toggle.setAttribute("aria-pressed", String(on));
  document.body.classList.toggle("objects-on", on);
  if (!on) { dets = []; view = []; people = []; $("objCount").textContent = ""; endFollow("objects switched off"); closePop(); setStat("objects off"); dispatchEvent(new CustomEvent("r1:objectsoff")); }
  else { startWorker(); if (ready) setStat(`objects ${stats.delegate}`); pump(); }
  draw();
}
toggle.onclick = () => setObjects(!objectsOn);
addEventListener("keydown", (e) => {
  if (e.key === "Escape") { if (!pop.hidden) closePop(); return; }  // wherever focus is
  if ((e.key === "h" || e.key === "H") && !pop.hidden) closePop();  // hiding the HUD hides the popup too
  if (e.key !== "o" && e.key !== "O") return;
  const t = e.target;  // same rule as the page's typingIn(): never act while typing
  if (t && t.closest && (t.closest("textarea, select, [contenteditable]") || (t.tagName === "INPUT" && !["checkbox", "radio", "button", "submit", "reset", "range"].includes(t.type)))) return;
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  setObjects(!objectsOn);
});

// --- click: pick the box under the pointer, outline the object there (interactive segmenter), open the popup
const pop = document.createElement("div");
pop.id = "objPop"; pop.className = "glass"; pop.hidden = true;
pop.setAttribute("role", "dialog"); pop.setAttribute("aria-labelledby", "objTitle");
pop.innerHTML = `
  <div class="objhead"><h2 id="objTitle">Object</h2><button class="icon" id="objClose" aria-label="Close object actions">✕</button></div>
  <div id="objWhere"></div>
  <div class="objactions">
    <button class="btn" id="objLook" title="Turn toward it (one turn, approximate)">Look at</button>
    <button class="btn" id="objWalk" title="Start the AI pilot toward it">Walk to</button>
    <button class="btn" id="objDescribe" title="Ask the vision model what it is">Describe</button>
    <button class="btn" id="objRemember" title="Put it on the memory map">Remember</button>
    <button class="btn" id="objFollow">Follow</button>
  </div>
  <div id="objDesc"></div>
  <div id="objInfo" class="objinfo" role="status"></div>`;
$("popupLayer").append(pop);
const P = (id) => pop.querySelector("#" + id);

let segSeq = 0;
function pickBoxAt(u, v) {
  let hit = null;
  // 1. Exact hit inside a detected bounding box (prefer people first, then smallest box)
  for (const d of view) {
    if (!d.on) continue;
    const b = d.box;
    if (u >= b.x && u <= b.x + b.w && v >= b.y && v <= b.y + b.h) {
      if (!hit || (d.label === "person" && hit.label !== "person") || (d.label === hit.label && b.w * b.h < hit.box.w * hit.box.h)) {
        hit = d;
      }
    }
  }
  if (hit) return hit;
  // 2. Generous snap margin (6% of frame) around moving bounding boxes so clicking near a walking person still grabs their box
  let bestDist = 0.08;
  for (const d of view) {
    if (!d.on) continue;
    const b = d.box;
    const dx = u < b.x ? b.x - u : u > b.x + b.w ? u - (b.x + b.w) : 0;
    const dy = v < b.y ? b.y - v : v > b.y + b.h ? v - (b.y + b.h) : 0;
    const dist = Math.hypot(dx, dy);
    if (dist < bestDist) {
      bestDist = dist;
      hit = d;
    }
  }
  return hit;
}

canvas.addEventListener("click", async (e) => {
  if (!objectsOn) return;
  const rect = canvas.getBoundingClientRect();
  const u = (e.clientX - rect.left) / rect.width, v = (e.clientY - rect.top) / rect.height;
  if (!(u >= 0 && u <= 1 && v >= 0 && v <= 1)) return;
  const hit = pickBoxAt(u, v);
  const id = ++segSeq;
  if (hit) {
    // Bounding-box selection: lock directly onto the detected rectangle (no photoshop brush mask)
    sel = { id, label: hit.label, score: hit.score, box: hit.box, vel: { vx: 0, vy: 0 }, clickBox: hit.box, name: null, maskCanvas: null };
    openPop();
    draw();
    return;
  }
  sel = { id, label: null, score: null, box: null, clickBox: { x: u, y: v, w: 0, h: 0 }, name: null, maskCanvas: null };
  openPop();
  info("Click inside a detected bounding box rectangle to Follow or Walk to it.");
  draw();
});
function onSegment(m) {
  if (!sel || sel.id !== m.id) return;
  const { w, h, mask } = m;
  let x0 = w, y0 = h, x1 = -1, y1 = -1, n = 0;
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d"), img = g.createImageData(w, h), px = img.data;
  const mm = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(css("--accent")) || [0, "64", "d2", "ff"];
  const R = parseInt(mm[1], 16), G = parseInt(mm[2], 16), B = parseInt(mm[3], 16);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (!mask[i]) continue;
    n++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    const edge = x === 0 || y === 0 || x === w - 1 || y === h - 1 || !mask[i - 1] || !mask[i + 1] || !mask[i - w] || !mask[i + w];
    px[i * 4] = edge ? 255 : R; px[i * 4 + 1] = edge ? 255 : G; px[i * 4 + 2] = edge ? 255 : B; px[i * 4 + 3] = edge ? 255 : 70;
  }
  if (!n || n > 0.6 * w * h) { info(sel.label ? "" : "Couldn't find an object there."); return; }  // nothing, or the whole floor
  g.putImageData(img, 0, 0);
  sel.maskCanvas = c;
  info("");
  if (!sel.box) sel.box = { x: x0 / w, y: y0 / h, w: (x1 - x0 + 1) / w, h: (y1 - y0 + 1) / h };  // no detector box: the outline's
  placePop(); updatePop(); draw();
  const id = sel.id;
  setTimeout(() => { if (sel && sel.id === id) { sel.maskCanvas = null; draw(); } }, 6000);
}

// --- popup
function info(text, cls) { const i = P("objInfo"); i.textContent = text; i.className = "objinfo" + (cls ? " " + cls : ""); }
function openPop() {
  pop.hidden = false;
  info(sel.box ? "" : "Outlining…");
  P("objDesc").replaceChildren();
  updatePop(); placePop();
}
function updatePop() {
  if (!sel) return;
  P("objTitle").textContent = sel.label ? `${sel.name || sel.label} ${pct(sel.score)}` : (sel.name || "Object");
  const b = sel.box, deg = b ? Math.round(F.bearingDeg(b.x + b.w / 2)) : 0;
  // people only: a rough distance from box height (fitted to the robot's photos, ±30%), labelled as such
  // (small boxes are far and their height jitters, so only "far" there)
  const dist = b && sel.label === "person" ? (b.h >= 0.2 ? ` · ~${F.roughDistance("person", b).m} m (rough, from box height)` : " · far (over ~7 m)") : "";
  P("objWhere").textContent = b ? `${F.whereWords(b)} · ${Math.abs(deg)}° ${deg >= 0 ? "left" : "right"} (approx.)${dist}` : "";
  for (const id of ["objLook", "objWalk", "objDescribe", "objRemember"]) P(id).disabled = !b;
  P("objFollow").disabled = !sel.label;
  P("objFollow").title = sel.label ? "Turn toward it and walk while it is far; stops when it is close or lost, or someone else is close"
    : "Follow needs an object the detector recognises (a box)";
}
function placePop() {
  if (!sel || pop.hidden) return;
  const o = overlay.getBoundingClientRect(), b = sel.box || sel.clickBox;
  const ax = o.left + b.x * o.width, ay = o.top + b.y * o.height, bw = b.w * o.width;
  const pw = pop.offsetWidth, ph = pop.offsetHeight, m = 16;
  if (innerWidth <= 760) {  // phone: the video is short; put the actions right under it instead of over the object
    pop.style.left = Math.round((innerWidth - pw) / 2) + "px";
    pop.style.top = Math.round(Math.min(o.bottom + 8, innerHeight - ph - m)) + "px";
    return;
  }
  // right of the object, left of it, then below or above it; the first spot that covers none of the status bar,
  // the memory map, STOP or the drive pad wins (else the one that covers least)
  const keep = keepClear(), clampX = (x) => Math.min(Math.max(m, x), innerWidth - pw - m);
  const top = Math.max(m, $("topbar").getBoundingClientRect().bottom + 8), clampY = (y) => Math.min(Math.max(top, y), innerHeight - ph - m);
  const cx = clampX(ax + bw / 2 - pw / 2), bh = b.h * o.height;
  const spots = [[ax + bw + 10, ay], [ax - pw - 10, ay], [cx, ay + bh + 10], [cx, ay - ph - 10]]
    .map(([x, y]) => [clampX(x), clampY(y)]);
  let best = spots[0], bestCover = Infinity;
  for (const [x, y] of spots) {
    const cover = keep.reduce((a, k) => a + Math.max(0, Math.min(x + pw, k.right) - Math.max(x, k.left)) * Math.max(0, Math.min(y + ph, k.bottom) - Math.max(y, k.top)), 0);
    if (cover < bestCover) { best = [x, y]; bestCover = cover; }
    if (!cover) break;
  }
  pop.style.left = Math.round(best[0]) + "px"; pop.style.top = Math.round(best[1]) + "px";
}
function keepClear() {  // what the popup must not cover: status chips, the memory map, STOP, the drive pad
  return ["topbar", "mapPanel", "stopWrap", "pad"].map((id) => $(id)).filter((e) => e && !e.hidden && e.offsetParent !== null)
    .map((e) => e.getBoundingClientRect());
}
function closePop() { pop.hidden = true; sel = null; draw(); }
P("objClose").onclick = closePop;
document.addEventListener("pointerdown", (e) => {
  if (!pop.hidden && !pop.contains(e.target) && e.target !== canvas) closePop();
}, true);
addEventListener("r1:videorect", placePop);

// Look at: one turn toward it; bearing from the box centre and the approximate field of view
P("objLook").onclick = async () => {
  if (!sel || !sel.box) return;
  endFollow("Look at");
  const deg = F.lookTurnDeg(sel.box);
  if (!deg) { info("Already facing it."); return; }
  info(`Turning ${Math.abs(deg)}° ${deg > 0 ? "left" : "right"} (approximate)…`);
  const d = await post("/api/move", { turn_deg: deg });
  if (d && d.detail) info(d.detail, "bad");
};

// Walk to: the page's own AI pilot form, so it runs with the chosen engine and its log shows in the AI card
P("objWalk").onclick = () => {
  if (!sel || !sel.box) return;
  const name = sel.name || sel.label;
  if (!name) { info("Click a detected bounding box first.", "bad"); return; }
  const b = sel.box;
  const bDeg = Math.round(F.bearingDeg(b.x + b.w / 2) * 10) / 10;
  const dM = F.estimateDistanceM(sel.label || name, b);
  const goal = `the ${name} ${F.whereWords(b)}`;
  endFollow("Walk to");
  if (document.body.classList.contains("clean")) dispatchEvent(new CustomEvent("r1:showhud"));  // show the HUD: the pilot log is in the AI card
  const card = $("aiPanel");
  if (card.classList.contains("folded")) card.querySelector(".fold").click();
  const walkMode = document.querySelector('[data-pmode="walk"]');
  if (walkMode && walkMode.getAttribute("aria-pressed") !== "true") walkMode.click();  // not the turn-only Find mode
  const goalInput = $("pilotGoal");
  goalInput.value = goal;
  goalInput.dataset.targetBox = JSON.stringify({
    x: b.x, y: b.y, w: b.w, h: b.h,
    label: sel.label || name,
    bearing_deg: bDeg,
    distance_m: dM,
  });
  $("pilotGo").click();
  info(`AI pilot: walking to “${goal}” (~${dM} m, ${bDeg > 0 ? "+" : ""}${bDeg}°). Reference crop sent to AI.`, "ok");
};

// Describe: the fast vision model looks at a crop around the box
P("objDescribe").onclick = async () => {
  if (!sel || !sel.box) return;
  const id = sel.id, b = sel.box;
  info("Looking…");
  P("objDescribe").disabled = true;
  try {
    const r = await fetch(q("/api/describe"), { method: "POST", headers, body: JSON.stringify({ x: b.x, y: b.y, w: b.w, h: b.h, label: sel.label || "" }), signal: AbortSignal.timeout(30000) });
    const d = await r.json().catch(() => ({}));
    if (!sel || sel.id !== id) return;
    if (!r.ok) { info(d.detail || r.statusText, "bad"); return; }
    sel.name = d.description.name;
    const t = document.createElement("div"); t.textContent = d.description.description;
    const meta = document.createElement("div"); meta.className = "meta"; meta.textContent = `${d.model} · ${d.seconds} s`;
    P("objDesc").replaceChildren(t, meta);
    info("");
    updatePop(); placePop();
  } catch (e) { if (sel && sel.id === id) info(String(e), "bad"); }
  finally { if (sel && sel.id === id) P("objDescribe").disabled = false; }
};

// Remember: put it on the memory map, at its bearing and a rough distance
P("objRemember").onclick = async () => {
  if (!sel || !sel.box) return;
  const label = sel.name || sel.label;
  if (!label) { info("Press Describe first, so it has a name on the map."); return; }
  const d = rememberBody(label, sel.label, sel.box);
  const r = await post("/api/memory/landmark", d);
  if (r && r.detail) info(r.detail, "bad");
  else if (r) info(`On the map: ${label}, ~${d.distance_m} m ${Math.abs(Math.round(d.bearing_deg))}° ${d.bearing_deg >= 0 ? "left" : "right"}${r.seen > 1 ? ` (seen ${r.seen}×)` : ""}.`, "ok");
};
// 3rd person: what the detector tracks steadily goes on the memory map by itself (and so into the 3D view and the
// chat's answers). One key per track, so a person seen for a minute is one landmark that follows them, not sixty.
// Distance: the bridge measures it along the bearing in the live depth map; this floor-contact guess (too far for
// things on a desk) is the fallback, and people keep their box-height estimate (the map has no walking people).
const AUTO = { MIN_HITS: 3, PERSON_HITS: 5, EVERY_MS: 4000, MIN_SCORE: 0.5 };
const autoPage = Math.random().toString(36).slice(2, 7);
let autoSeq = 0;
function autoRemember(tracks, t) {
  if (!$("world3d")) return;
  for (const k of tracks) {
    const person = k.label === "person";
    if (!k.on || k.held || k.hits < (person ? AUTO.PERSON_HITS : AUTO.MIN_HITS) || (!person && k.score < AUTO.MIN_SCORE)) continue;
    if (k.lmAt && t - k.lmAt < AUTO.EVERY_MS) continue;
    k.lmKey = k.lmKey || `${autoPage}-${++autoSeq}`; k.lmAt = t;  // tracks are copied frame to frame, so both carry over
    const body = {
      label: k.label, key: k.lmKey, source: "detector-auto", note: "tracked by the object detector", snap: !person,
      bearing_deg: Math.round(F.bearingDeg(k.box.x + k.box.w / 2) * 10) / 10,
      distance_m: Math.round(F.estimateDistanceM(k.label, k.box) * 10) / 10,
    };
    // not window.r1.post: a background write must not clear or raise the viewer's error line
    fetch(q("/api/memory/landmark"), { method: "POST", headers, body: JSON.stringify(body), signal: AbortSignal.timeout(3000) }).catch(() => {});
  }
}
function rememberBody(label, detLabel, box) {
  const dist = F.roughDistance(detLabel || "", box);
  return { label, bearing_deg: Math.round(F.bearingDeg(box.x + box.w / 2) * 10) / 10, distance_m: dist.m, source: "detector", note: dist.how };
}

// --- Follow: a client-side loop. Every tick re-finds the object and asks vision-follow.js what to do; that
// decision stops on anything odd (close, lost, someone else close, stale or frozen video, time limit). Opt-in per click.
const FOLLOW_TICK_MS = 350;
const DRIVE_KEYS = new Set(["w", "a", "s", "d", "q", "e"]);
let followBusy = false;  // never queue a walk behind a slow one
P("objFollow").onclick = async () => {
  if (!sel || !sel.label) return;
  if (held.size) { info("Let go of the drive keys first.", "bad"); return; }
  try {
    const st = await (await fetch(q("/api/pilot"), { signal: AbortSignal.timeout(2000) })).json();
    if (st.running) { info("The AI pilot is driving; stop it first.", "bad"); return; }
  } catch (e) { info("Bridge not responding; not following.", "bad"); return; }
  if (!sel || held.size) return;  // closed, or someone started driving while we asked
  endFollow(null);
  const initBox = sel.box, initLabel = sel.label, initSig = sel.sig || computeBoxSig(initBox);
  follow = { st: F.startFollow(initLabel, initBox, performance.now(), initSig), refCropB64: null, aiBox: null, aiBusy: false, lastAiAt: 0 };
  // Capture the reference crop of the exact clicked object on the bridge and place its initial waypoint on the map
  post("/api/locate-target", { label: initLabel, x: initBox.x, y: initBox.y, w: initBox.w, h: initBox.h })
    .then((res) => { if (follow && res && res.ref_crop_b64) follow.refCropB64 = res.ref_crop_b64; })
    .catch(() => {});
  post("/api/memory/landmark", {
    label: initLabel,
    bearing_deg: Math.round(F.bearingDeg(initBox.x + initBox.w / 2) * 10) / 10,
    distance_m: F.estimateDistanceM(initLabel, initBox),
    source: "follow-target",
    note: "tracked target",
  }).catch(() => {});
  follow.timer = setInterval(followTick, FOLLOW_TICK_MS);
  B("followText").textContent = `Following ${initLabel}`;
  bar.classList.remove("ended"); bar.hidden = false; placeBar();
  closePop();
  followTick();
};
async function followTick() {
  if (!follow) return;
  if (held.size) { endFollow("manual driving"); return; }  // a held drive key always wins
  const f = follow;
  const now = performance.now();
  const aiBox = f.aiBox && now - f.aiBoxAt < 900 ? f.aiBox : null;
  const r = F.followStep(f.st, { now, dets, detAt, frameAt, aiBox });
  f.st = r.st;
  const p = f.st.path;
  const pathStr = p ? ` (~${p.distance_m.toFixed(1)} m, ${p.bearing_deg > 0 ? "+" : ""}${p.bearing_deg}°${Math.abs((f.st.turnGain || 1) - 1) > 0.02 ? `, cal ${f.st.turnGain.toFixed(2)}×` : ""})` : "";
  B("followWhy").textContent = r.why + pathStr;
  draw();
  // When local detector misses a tick (or every 1.4 s to verify track), ask the AI model with the reference crop + path estimate
  if (!f.aiBusy && f.refCropB64 && ((f.st.missedTicks || 0) >= 1 || now - f.lastAiAt > 1400)) {
    f.aiBusy = true;
    f.lastAiAt = now;
    post("/api/locate-target", {
      label: f.st.label,
      ref_crop_b64: f.refCropB64,
      expected_bearing_deg: p ? p.bearing_deg : 0,
      expected_distance_m: p ? p.distance_m : 2.5,
    }).then((res) => {
      if (follow === f && res && res.visible && res.box) {
        f.aiBox = res.box;
        f.aiBoxAt = performance.now();
      }
    }).catch(() => {}).finally(() => { f.aiBusy = false; });
  }
  if (r.end) { endFollow(r.end); return; }
  if (r.stop) stopAll();
  if (!r.cmd || followBusy) return;
  followBusy = true;
  let d;
  try { d = await post("/api/walk", { vx: r.cmd.vx, vy: 0, wz: r.cmd.wz, duration: F.FOLLOW.WALK_S }); } finally { followBusy = false; }
  if (follow !== f) { stopAll(); return; }  // ended while this walk was on its way: make sure it doesn't run on
  // Robot state arrives about once a second over Wi-Fi, so the bridge sometimes refuses one walk for "no fresh robot
  // state" or "waited too long": the robot just doesn't move on that tick. Ride that out for 2.5 s.
  if (d && d.detail && /no fresh robot state|waited too long/.test(d.detail)) {
    if (f.staleSince == null) f.staleSince = performance.now();
    if (performance.now() - f.staleSince > 2500) endFollow("no fresh robot state for 2.5 s");
    return;
  }
  f.staleSince = null;
  if (!d || d.detail) endFollow("the bridge refused the walk" + (d && d.detail ? ": " + d.detail : ""));
}
let endedTimer = 0;
function endFollow(why) {
  if (!follow) return;
  clearInterval(follow.timer);
  follow = null;
  stopAll();  // the page's STOP: clears held keys too
  draw();
  if (!why) { bar.hidden = true; return; }
  B("followText").textContent = "Follow ended";
  B("followWhy").textContent = why;
  bar.classList.add("ended");
  clearTimeout(endedTimer);
  endedTimer = setTimeout(() => { if (!follow) bar.hidden = true; }, 4000);
}
B("followStop").onclick = () => endFollow("stopped");
// everything that means "stop" or "someone else is driving" ends a follow
$("stop").addEventListener("click", () => endFollow("STOP"));
["pilotGo", "pilotStop", "seqRun", "seqStop"].forEach((id) => { const b = $(id); if (b) b.addEventListener("click", () => endFollow("another control took over")); });
$("pad").addEventListener("pointerdown", () => endFollow("manual driving"));
addEventListener("blur", () => endFollow("window lost focus"));
document.addEventListener("visibilitychange", () => { if (document.hidden) endFollow("tab hidden"); });
addEventListener("keydown", (e) => {
  if (e.key === "Escape") { endFollow("Escape"); return; }  // wherever focus is
  const t = e.target;
  if (t && t.closest && (t.closest("textarea, select, [contenteditable]") || (t.tagName === "INPUT" && !["checkbox", "radio", "button", "submit", "reset", "range"].includes(t.type)))) return;
  if (e.key === " ") endFollow("STOP (space)");
  else if (DRIVE_KEYS.has(e.key.toLowerCase())) endFollow("manual driving");
}, true);

// --- skeletons (K) and Wave back. Poses come with the detections for the two biggest people (vision-worker.js);
// each person is tracked by box overlap and has its own PoseClassifier (vision-poses.js, the rules of r1ai poses).
const SKEL_KEY = "r1ai.viewer.skeletons";
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [0, 11], [0, 12]];
const WAVE_BACK_COOLDOWN_S = 10;
// The robot camera reads waves with poses.py's rule, retuned for speed and for people a few metres away on the
// fisheye (pose lite on a crop, 6-10 fps): no 3-frame smoothing (it flattens a 2 Hz wave at this frame rate), a
// 1.2 s window, a swing of 0.2 shoulder widths (the pose model sees a smaller swing there than a webcam does;
// poses.py: 0.3) and a 0.25 s hold (poses.py: 0.4). On the venue sim (seed 7, 150 s, 6 waves, the viewer's real
// worker): every wave answered, 1.3-1.8 s from the first swing, no false ones. A still raised hand with 0.75 cm
// of landmark noise (the sim pipeline measures 0.5 cm) never counts; with 1 cm, 1 run in 60. tests/js has both.
const ROBOT_WAVE = { smooth: 1, waveWindowS: 1.2, waveAmplitude: 0.2 };
const ROBOT_WAVE_HOLD_S = 0.25;
let skeletonsOn = false, waveBackOn = false, lastWaveBack = -1e9, waveBusy = false;
try { skeletonsOn = localStorage.getItem(SKEL_KEY) === "on"; } catch (e) {}
let people = [];  // tracks: {box, clf, trig, t, lm, label}
function onPoses(poses, t) {
  if (!poses || poses.error) { if (poses && poses.error) setStat("skeletons: " + poses.error.slice(0, 40), true); return; }
  const now = t / 1000;
  for (const p of poses) {
    if (!plausible(p)) continue;
    let tr = people.find((k) => F.iou(k.box, p.box) > 0.3);
    if (!tr) {
      tr = { clf: new PZ.PoseClassifier(ROBOT_WAVE), trig: newWaveTrigger() };
      people.push(tr);
    }
    const lm = [], vis = [];
    for (let i = 0; i < 33; i++) { lm.push([p.world[3 * i], p.world[3 * i + 1], p.world[3 * i + 2]]); vis.push(p.lm[3 * i + 2]); }
    Object.assign(tr, { box: p.box, t: now, lm: p.lm, world: lm, vis });
    tr.label = tr.clf.update(lm, vis, now);
    if (waveBackOn && tr.trig.update(tr.label, now) === "wave") waveBack(tr);
  }
  people = people.filter((k) => now - k.t < 1.5);  // gone for 1.5 s: forget them (and their wave history)
}
function newWaveTrigger() { return new PZ.GestureTrigger({ allowed: ["wave"], cooldownS: WAVE_BACK_COOLDOWN_S, waveHoldS: ROBOT_WAVE_HOLD_S }); }
// A pose is used only if it looks like the person in the box: both shoulders seen and most seen joints inside the
// (padded) box. A crop with two people in it can give a few joints of the neighbour (a stray half skeleton).
const BODY = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26];
function plausible(p) {
  const L = p.lm, b = p.box, padX = b.w * 0.3, padY = b.h * 0.1;
  if (L[3 * 11 + 2] < 0.5 || L[3 * 12 + 2] < 0.5) return false;
  const seen = BODY.filter((i) => L[3 * i + 2] >= 0.5);
  const inside = seen.filter((i) => L[3 * i] >= b.x - padX && L[3 * i] <= b.x + b.w + padX && L[3 * i + 1] >= b.y - padY && L[3 * i + 1] <= b.y + b.h + padY);
  return seen.length >= 6 && inside.length >= 0.8 * seen.length;
}
function drawSkeletons(g, r) {
  const ok = css("--ok") || "#34c759", acc = css("--accent") || "#64d2ff";
  for (const k of people) {
    if (!k.lm || detAt / 1000 - k.t > 0.4) continue;
    const L = k.lm, P = (i) => [L[3 * i] * r.w, L[3 * i + 1] * r.h], seen = (i) => L[3 * i + 2] >= 0.5;
    const col = k.label === "wave" ? ok : acc;
    g.lineCap = "round";
    for (const [a, b] of BONES) {
      if (!seen(a) || !seen(b)) continue;
      const [x0, y0] = P(a), [x1, y1] = P(b);
      g.lineWidth = 5; g.strokeStyle = "rgba(0,0,0,0.45)"; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
      g.lineWidth = 2.5; g.strokeStyle = col; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    }
    for (const i of [0, 11, 12, 13, 14, 15, 16, 23, 24]) {
      if (!seen(i)) continue;
      const [x, y] = P(i);
      g.fillStyle = col; g.beginPath(); g.arc(x, y, i === 0 ? 4 : 3, 0, 7); g.fill();
    }
    if (k.label === "wave") {  // the only pose that matters on the robot's camera
      const [x, y] = P(0);
      boxLabel(g, x - 20, y - 14, "waving", "#111", col, 0);
    }
  }
}
function setSkeletons(on) {
  skeletonsOn = on;
  try { localStorage.setItem(SKEL_KEY, on ? "on" : "off"); } catch (e) {}
  skelToggle.setAttribute("aria-pressed", String(on));
  if (on && !objectsOn) setObjects(true);  // poses come with the detections
  draw();
}
function setWaveBack(on) {
  waveBackOn = on;
  waveToggle.setAttribute("aria-pressed", String(on));
  if (on && !objectsOn) setObjects(true);
  for (const k of people) k.trig = newWaveTrigger();  // no stale waves
  toast(on ? "Wave back on: the robot waves when someone in view waves at it." : "Wave back off.");
}
skelToggle.onclick = () => setSkeletons(!skeletonsOn);
waveToggle.onclick = () => setWaveBack(!waveBackOn);
addEventListener("r1:objectsoff", () => { people = []; if (waveBackOn) setWaveBack(false); });
addEventListener("keydown", (e) => {
  if (e.key !== "k" && e.key !== "K") return;
  const t = e.target;
  if (t && t.closest && (t.closest("textarea, select, [contenteditable]") || (t.tagName === "INPUT" && !["checkbox", "radio", "button", "submit", "reset", "range"].includes(t.type)))) return;
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  setSkeletons(!skeletonsOn);
});

// Wave back: only the wave gesture, never while something else drives the robot, then WAVE_BACK_COOLDOWN_S
async function waveBack(tr) {
  const now = performance.now() / 1000;
  if (waveBusy || now - lastWaveBack < WAVE_BACK_COOLDOWN_S) return;
  const why = await busyElsewhere();
  if (why) { toast(`Someone waved; not waving back: ${why}.`); return; }
  waveBusy = true; lastWaveBack = now;
  toast("Someone waved: waving back.", "ok");
  try {
    const d = await post("/api/gesture", { name: "wave" });
    if (d && d.detail) toast("Wave back refused: " + d.detail, "bad");
  } finally { waveBusy = false; lastWaveBack = performance.now() / 1000; }  // the cooldown counts from the answer
}
async function busyElsewhere() {
  if (follow) return "Follow is running";
  if (held.size) return "someone is driving";
  try {
    const [pl, sq] = await Promise.all([q("/api/pilot"), q("/api/sequence")].map((u) => fetch(u, { signal: AbortSignal.timeout(2000) }).then((r) => r.json())));
    if (pl.running) return "the AI pilot is driving";
    if (sq.running) return "a sequence is running";
  } catch (e) { return "the bridge is not answering"; }
  return "";
}

// a short message under the status bar (in #popupLayer)
const toastEl = document.createElement("div");
toastEl.id = "objToast"; toastEl.className = "glass"; toastEl.hidden = true; toastEl.setAttribute("role", "status");
$("popupLayer").append(toastEl);
let toastTimer = 0;
function toast(text, cls) {
  toastEl.textContent = text; toastEl.className = "glass" + (cls ? " " + cls : ""); toastEl.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { toastEl.hidden = true; }, 4000);
}

skelToggle.setAttribute("aria-pressed", String(skeletonsOn));
waveToggle.setAttribute("aria-pressed", "false");
window.r1vision.sources = SOURCES;
const { setupMe } = await import("/static/vision-me.js");
setupMe({ $, css, post, q, headers, PZ, BONES, busyElsewhere, toast });
window.r1vision.people = (full) => people.map((k) => Object.assign({ box: k.box, label: k.label, t: k.t }, full ? { world: k.world, vis: k.vis, lm: k.lm } : {}));
setObjects(objectsOn);
