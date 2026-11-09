// The page: the connection to the Mac, the menus, the headset's poses, the keyboard's. stage.js draws; panel3d.js is the menu inside VR; desktop.js is the stand-in for a person.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Stage } from "./stage.js";
import { Panel3D } from "./panel3d.js";
import { Desktop } from "./desktop.js";

const $ = (id) => document.getElementById(id);
// Poses a second, as the way up allows. 45 of them are 110 KB/s, more than a poor line has, and everything behind them waits. A dropped pose costs nothing; a queue of them is old hands.
const POSE_RATES = [45, 30, 20, 12, 8, 4];
let poseLevel = 0, poseChanged = 0, poseCalm = 0;
function poseQueue(u, now) {
  if (u > 0.25 && now - poseChanged > 700 && poseLevel < POSE_RATES.length - 1) { poseLevel++; poseChanged = poseCalm = now; }
  else if (u > 0.08) poseCalm = now;
  else if (poseLevel && now - poseCalm > 4000 && now - poseChanged > 1500) { poseLevel--; poseChanged = poseCalm = now; }
}
const sendHz = () => POSE_RATES[poseLevel];
// A hand as 16-bit numbers: millimetres, and quaternions over 32767. 470 bytes where JSON took 1200, and nothing Mapper or a recording could miss.
function packHand(h) {
  if (!h) return null;
  const a = new Int16Array(25 * 7);
  for (let j = 0; j < 25; j++) {
    for (let k = 0; k < 3; k++) a[j * 7 + k] = Math.max(-32768, Math.min(32767, Math.round(h[j * 7 + k] * 1000)));
    for (let k = 3; k < 7; k++) a[j * 7 + k] = Math.round(h[j * 7 + k] * 32767);
  }
  return btoa(String.fromCharCode(...new Uint8Array(a.buffer)));
}
let lastStats = 0;
function poseMessage(m) {
  const now = performance.now();
  const out = { type: "pose", id: clientId, e: stage.texturesDone ? stage.epoch : -1, c: +(now / 1000).toFixed(3), head: m.head.map((x) => +x.toFixed(4)), left: packHand(m.left), right: packHand(m.right) };
  if (m.who) out.who = m.who;
  if (m.menu) out.menu = true;
  if (now - lastStats > 1000) { lastStats = now; out.stats = { ...stats(), hands: (m.left ? 1 : 0) + (m.right ? 1 : 0) }; }
  return JSON.stringify(out);
}

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.xr.enabled = true;
document.body.appendChild(renderer.domElement);

const scene3 = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.03, 90);
camera.position.set(1.4, 1.45, 0.5);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.0, -1.1);
// Every browser shows what the person in the headset sees, following their head. ?view=side: the free camera, a view from the side.
const params = new URLSearchParams(location.search);
const guestView = params.get("view") !== "side";
if (guestView) { camera.position.set(0, 1.65, 0.02); camera.fov = 75; camera.updateProjectionMatrix(); }
controls.update();
addEventListener("resize", () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });

const stage = new Stage(scene3, renderer);
window.__stage = stage;
const panel = new Panel3D(scene3, press);
window.__panel = panel;
const desktop = new Desktop(camera, renderer.domElement);
window.__desktop = desktop;
stage.place(null);

// your own hands: VR hides them, and you have to see what the robot is copying
const handDots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.008, 10, 8), new THREE.MeshStandardMaterial({ color: 0xd9794a }), 50);
handDots.frustumCulled = false;
handDots.count = 0;
scene3.add(handDots);
const mat = new THREE.Matrix4();

// VR has no error messages, so nobody goes in before the robot is here.
let sceneReady = false, xrReady = false, sceneMessage = null;
let menu = null, task = null, clientId = null, lastFrameS = null, lastAck = 0, statusLine = "";
const canEnter = () => { $("enter").disabled = !(sceneReady && xrReady); $("play").disabled = !sceneReady; };

async function refreshMenu() {
  try {
    const r = await fetch("menu");
    if (!r.ok) return;
    menu = await r.json();
    showMenu();
  } catch { /* the status line says we've lost the Mac */ }
}

function options(sel, items, value) {
  sel.replaceChildren(...items.map((it) => { const o = document.createElement("option"); o.value = it.id; o.textContent = it.label; return o; }));
  sel.value = value ?? "";
}

function showMenu() {
  if (!menu) return;
  options($("world"), menu.worlds.map((w) => ({ id: w.id, label: w.name + (w.private ? " (private)" : "") })), menu.world);
  options($("robot"), menu.robots.map((r) => ({ id: r.id, label: r.name })), menu.robot);
  $("robotRow").hidden = menu.robots.length < 2;
  $("rooms").replaceChildren(...menu.stations.map((s) => {
    const b = document.createElement("button");
    b.textContent = s.id.replace(/^station_/, "").replace(/_/g, " ");
    b.title = s.label;
    b.className = s.id === menu.station ? "here" : "";
    b.onclick = () => press({ station: s.id });
    return b;
  }));
  $("tasks").replaceChildren(...menu.tasks.map((t) => {
    const b = document.createElement("button");
    b.textContent = t.title;
    b.dataset.task = t.id;
    b.className = t.id === menu.task ? "here" : "";
    b.onclick = () => press({ task: t.id });
    return b;
  }));
  $("tasksBox").hidden = !menu.tasks.length;
}

async function press(action) {
  $("what").textContent = "";
  try {
    const r = await fetch("select", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(action) });
    const got = await r.json();
    if (!got.ok) { $("what").textContent = got.why; statusLine = got.why; }
  } catch (e) { $("what").textContent = `Couldn't ask the Mac: ${e.message}`; }
}
window.__press = press;

function showTask() {
  const box = $("taskNow");
  box.hidden = !task;
  if (!task) return;
  $("taskTitle").textContent = task.title;
  let text = "", state = "";
  if (task.result) {
    const r = task.result;
    state = r.success ? "good" : "bad";
    text = r.success ? `Done in ${r.seconds.toFixed(1)} s` : ({ time: "Out of time", fell: "The robot fell", left: "Stopped" }[r.reason] || r.reason);
    text += ` · ${r.counted} of ${r.needed} needed${r.saved ? " · recorded" : ""}`;
  } else if (task.phase === "countdown") text = `Starting in ${Math.ceil(task.left)}…`;
  else if (task.phase === "waiting") text = desktop.active ? "Starting…" : "Waiting for a person: press Play with keyboard and mouse, or Enter VR";
  else text = `${Math.floor(task.left / 60)}:${String(Math.floor(task.left % 60)).padStart(2, "0")} left · ${task.counted} of ${task.needed} needed`;
  $("taskState").textContent = text;
  $("taskState").className = state;
  $("bar").style.width = `${100 * Math.min(1, task.counted / Math.max(1, task.needed))}%`;
}

async function onScene(m) {
  sceneMessage = m;
  $("loading").hidden = false;
  $("loading").textContent = `Loading ${m.title}…`;
  try {
    const done = await stage.load(m, (l) => { $("loading").textContent = `Loading ${m.title}: ${l.kind}, ${(l.bytes / 1e6).toFixed(1)} MB`; },
      (n, of) => { $("loading").hidden = n >= of; $("loading").textContent = `Its light and colours: ${n} of ${of}`; });
    if (!done) return;
    stage.place(m.origin);
    sceneReady = true;
    window.__sceneEpoch = m.epoch;
    canEnter();
    $("loading").hidden = stage.texturesDone;
    if (!stage.texturesDone) $("loading").textContent = "Its light and colours are on their way…";
    $("private").hidden = !m.private;
    $("what").textContent = m.origin?.what || "";
    if (!renderer.xr.isPresenting && !guestView) { camera.position.set(1.4 * (m.origin?.camera ?? 1), 1.45, 0.5); controls.update(); }
  } catch (e) {
    $("loading").textContent = `Couldn't load ${m.title}: ${e.message}. Retrying…`;
    setTimeout(() => { if (sceneMessage === m) onScene(m); }, 1500);
  }
  refreshMenu();
}

let originEpoch = "";
function onMessage(m) {
  if (m.type === "scene") { if (m.you) clientId = m.you; onScene(m); }
  else if (m.type === "hello") clientId = m.id;
  else if (m.type === "menu_changed") refreshMenu();
  else if (m.type === "task") { task = m.task; showTask(); }
  else if (m.type === "frame") onFrame(m);
  else if (m.type === "status") {
    const key = `${m.origin?.station}|${m.origin?.epoch}`;
    if (key !== originEpoch) { originEpoch = key; if (m.origin && m.origin.epoch === stage.epoch) stage.place(m.origin); refreshMenu(); }
    task = m.task; showTask();
    const w = m.wrist && m.wrist.left ? `wrist error ${(m.wrist.left.median * 100).toFixed(1)} cm` : "";
    const link = m.links?.find((l) => l.id === clientId);
    const speed = link ? ` · ${link.hz} pictures/s${link.lag_ms != null ? `, ${link.lag_ms} ms` : ""}` : "";
    statusLine = `${m.loading || m.error || (m.walking ? "Walking with you" : m.seen ? "Following your hands" : "Ready")}${w ? " · " + w : ""} · resets ${m.resets} · ${window.__transport}${speed}`;
    $("status").textContent = statusLine;
    window.__status = m;
  }
}

let frameBase = null;
function onFrame(fr) {
  // How long frames are queueing on the way down: arrival less sending, above the least it has been, with no need for the two clocks to agree. The Mac turns this page's pictures down by it.
  const now = performance.now();
  const gap = now / 1000 - fr.s;
  frameBase = frameBase === null ? gap : Math.min(frameBase + 0.00001, gap);
  const queued = gap - frameBase;
  if (clientId && now - lastAck > 500) {
    lastAck = now;
    sendAck(JSON.stringify({ type: "ack", id: clientId, q: +queued.toFixed(3) }));
  }
  poseQueue(fr.u ?? 0, now);
  if (!stage.frame(fr)) return;
  lastFrameS = fr.s;
  if (!renderer.xr.isPresenting && !desktop.active) watchPerson(fr);
}

// The socket first. Safari can refuse wss:// to a self-signed certificate after the warning was accepted, and that
// must not end a demo: plain requests to the same address do the same job.
let send = () => {}, sendAck = () => {};
window.__transport = "none";
function connectSocket() {
  const sock = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  let opened = false;
  const patience = setTimeout(() => sock.close(), 4000);
  sock.onopen = () => {
    opened = true;
    clearTimeout(patience);
    window.__transport = "socket";
    // A stall loses poses, not time: 16 KB is a fifth of a second at 80 KB/s. It was 256 KB, three seconds of old hands at that rate.
    send = (txt) => { if (sock.readyState === WebSocket.OPEN && sock.bufferedAmount < 1 << 14) sock.send(txt); };
    sendAck = send;
    $("status").textContent = "Connected. Waiting for your hands.";
  };
  sock.onmessage = (ev) => onMessage(JSON.parse(ev.data));
  sock.onclose = () => {
    clearTimeout(patience);
    send = sendAck = () => {};
    if (sceneReady && window.__transport === "socket") { $("status").textContent = "Lost the Mac, retrying…"; setTimeout(connectSocket, 1000); }
    else connectRequests();
  };
}

async function connectRequests() {
  $("status").textContent = "Connecting…";
  try {
    const r = await fetch("scene");
    if (r.status === 403) { $("status").textContent = await r.text(); return; }
    if (!r.ok) throw new Error(r.status);
    onMessage(await r.json());
  } catch {
    $("status").textContent = "Can't reach the Mac, retrying…";
    setTimeout(connectRequests, 1000);
    return;
  }
  window.__transport = "requests";
  const events = new EventSource("events");
  events.onmessage = (ev) => onMessage(JSON.parse(ev.data));
  events.onerror = () => { $("status").textContent = "Lost the Mac, retrying…"; };
  let posting = false;       // one at a time: a stall loses poses, not time
  send = (txt) => {
    if (posting) return;
    posting = true;
    fetch("pose", { method: "POST", headers: { "Content-Type": "application/json" }, body: txt }).catch(() => {}).finally(() => { posting = false; });
  };
  sendAck = (txt) => { fetch("ack", { method: "POST", headers: { "Content-Type": "application/json" }, body: txt }).catch(() => {}); };
  $("status").textContent = "Connected. Waiting for your hands.";
}

if (params.get("transport") === "requests") connectRequests();
else connectSocket();

// In a browser, not the headset: the person's head and hands as the Mac has them.
function watchPerson(fr) {
  if (guestView && fr.h) {
    controls.enabled = false;
    camera.position.set(fr.h[0], fr.h[1], fr.h[2]);
    camera.quaternion.set(fr.h[3], fr.h[4], fr.h[5], fr.h[6]);
  }
  let n = 0;
  for (const pts of fr.d || []) {
    for (let j = 0; j + 2 < pts.length && n < 50; j += 3) handDots.setMatrixAt(n++, mat.makeTranslation(pts[j], pts[j + 1], pts[j + 2]));
  }
  handDots.count = n;
  handDots.instanceMatrix.needsUpdate = true;
}

let session = null, ref = null, lastSend = 0, sent = 0, xrCount = 0, xrFrom = 0, xrRate = 0;
const poses = new Float32Array(16 * 25);
const v = new THREE.Vector3(), q = new THREE.Quaternion(), s1 = new THREE.Vector3(1, 1, 1);

function handOut(frame, hand) {
  // 25 joints as x y z qx qy qz qw, or null if any is lost this frame
  if (!frame.fillPoses([...hand.values()], ref, poses)) return null;
  const out = new Array(25 * 7);
  for (let j = 0; j < 25; j++) {
    mat.fromArray(poses, j * 16);
    mat.decompose(v, q, s1.set(1, 1, 1));
    out.splice(j * 7, 7, +v.x.toFixed(4), +v.y.toFixed(4), +v.z.toFixed(4), +q.x.toFixed(4), +q.y.toFixed(4), +q.z.toFixed(4), +q.w.toFixed(4));
  }
  return out;
}

const stats = () => ({ pictures_per_s: stage.rate.rate, pictures: stage.rate.frames, last_picture_ms: Math.round(performance.now() - stage.rate.last), xr_fps: xrRate, sent: ++sent, transport: window.__transport });

function xrFrame(time, frame) {
  if (!frame || !ref) return;
  const pose = frame.getViewerPose(ref);
  if (!pose) return;
  const hands = {}, tips = [];
  let dots = 0;
  for (const src of frame.session.inputSources) {
    if (!src.hand || (src.handedness !== "left" && src.handedness !== "right")) continue;
    const out = handOut(frame, src.hand);
    if (!out) continue;
    hands[src.handedness] = out;
    tips.push([out[9 * 7], out[9 * 7 + 1], out[9 * 7 + 2]]);
    for (let j = 0; j < 25 && dots < 50; j++) {
      handDots.setMatrixAt(dots++, mat.makeTranslation(out[j * 7], out[j * 7 + 1], out[j * 7 + 2]));
    }
  }
  handDots.count = dots;
  handDots.instanceMatrix.needsUpdate = true;
  xrCount++;
  if (time - xrFrom > 1000) { xrRate = Math.round(xrCount * 1000 / (time - xrFrom)); xrCount = 0; xrFrom = time; }
  window.__xrStats = { frames: (window.__xrStats?.frames || 0) + 1, hands: Object.keys(hands).length };
  const p = pose.transform.position, o = pose.transform.orientation;
  const yaw = Math.atan2(2 * (o.w * o.y + o.x * o.z), 1 - 2 * (o.y * o.y + o.x * o.x));
  panel.set(menu, task, statusLine);
  window.__tips = tips;
  panel.update(time, { x: p.x, y: p.y, z: p.z, yaw }, tips, true);
  if (time - lastSend >= 1000 / sendHz()) {
    lastSend = time;
    send(poseMessage({ head: [p.x, p.y, p.z, o.x, o.y, o.z, o.w], left: hands.left, right: hands.right, menu: panel.looked(p, o) }));
  }
}

// On its own clock, not the drawing's: a laptop that draws 3 pictures a second still has a person, and poses that stop for half a second mean nobody's there.
let lastTime = 0, lastDesktopSend = 0;
setInterval(() => { if (desktop.active && !renderer.xr.isPresenting) desktopFrame(performance.now()); }, 25);
function desktopFrame(time) {
  const dt = Math.min(0.1, Math.max(0, (time - lastTime) / 1000));
  lastTime = time;
  const m = desktop.update(dt);
  handDots.count = 0;
  let dots = 0;
  for (const j of [m.left, m.right]) for (let i = 0; i < 25 && dots < 50; i++) handDots.setMatrixAt(dots++, mat.makeTranslation(j[i * 7], j[i * 7 + 1], j[i * 7 + 2]));
  handDots.count = dots;
  handDots.instanceMatrix.needsUpdate = true;
  if (time - lastDesktopSend >= 1000 / sendHz()) {
    lastDesktopSend = time;
    send(poseMessage(m));
  }
  $("handNow").textContent = desktop.describe();
  handDots.visible = !shoulderView;     // where "you" are is behind this camera's robot: dots there would mean nothing
  if (shoulderView) overTheShoulder();
}

// On a laptop you look past the robot's back at nothing its hands are doing, with no depth to go by. So by default the picture comes from over its shoulder. It's only the camera: what's sent is
// still where "you" are, 1.1 m behind it. V for your own eyes, as in the headset.
let shoulderView = params.get("eyes") === null;
const camAt = new THREE.Vector3(), lookAt = new THREE.Vector3(), up = new THREE.Vector3();
function overTheShoulder() {
  const p = stage.pelvis;
  if (!p) return;
  stage.world.updateMatrixWorld();
  const yaw = 2 * Math.atan2(p.quaternion.z, p.quaternion.w);
  const c = Math.cos(yaw), s = Math.sin(yaw);
  camAt.set(p.position.x - 0.62 * c + 0.28 * s, p.position.y - 0.62 * s - 0.28 * c, 1.42).applyMatrix4(stage.world.matrixWorld);
  lookAt.set(p.position.x + 0.5 * c, p.position.y + 0.5 * s, 0.86).applyMatrix4(stage.world.matrixWorld);
  camera.position.lerp(camAt, 0.12);
  camera.up.copy(up.set(0, 1, 0));
  camera.lookAt(lookAt);
}
addEventListener("keydown", (ev) => {
  if (!desktop.active) return;
  if (ev.code === "KeyV" && !ev.repeat) shoulderView = !shoulderView;
  if (ev.code === "KeyM" && !ev.repeat) $("ui").classList.toggle("small");
});

renderer.setAnimationLoop((time, frame) => {
  stage.animate();
  xrFrame(time, frame);
  renderer.render(scene3, camera);
});

const READY = "Press Enter VR and allow hand tracking.";
async function enter() {
  try {
    if (desktop.active) stopDesktop();
    session = await navigator.xr.requestSession("immersive-vr", { optionalFeatures: ["local-floor", "hand-tracking"] });
    session.addEventListener("end", () => { session = null; ref = null; handDots.count = 0; panel.update(0, { x: 0, y: 0, z: 0, yaw: 0 }, [], false); $("note").textContent = READY; });
    // A look and a pinch at the panel. Whether Safari reports this with hand tracking on hasn't been seen on a headset; a finger on the panel works regardless.
    session.addEventListener("select", (ev) => {
      if (!ref) return;
      const pose = ev.frame.getPose(ev.inputSource.targetRaySpace, ref);
      if (!pose) return;
      const m4 = new THREE.Matrix4().fromArray(pose.transform.matrix);
      const origin = new THREE.Vector3().setFromMatrixPosition(m4);
      const dir = new THREE.Vector3(0, 0, -1).transformDirection(m4);
      panel.ray(origin, dir, performance.now());
    });
    // No floor from this headset: guess it, so the robot still stands on something rather than the session failing.
    let floor = true;
    try { ref = await session.requestReferenceSpace("local-floor"); }
    catch { floor = false; ref = (await session.requestReferenceSpace("local")).getOffsetReferenceSpace(new XRRigidTransform({ y: -1.5 })); }
    renderer.xr.setReferenceSpaceType(floor ? "local-floor" : "local");
    await renderer.xr.setSession(session);
    if (!floor) renderer.xr.setReferenceSpace(ref);
    window.__floor = floor;
    $("note").textContent = "In VR. Press the Digital Crown to leave.";
  } catch (e) {
    $("note").textContent = `Could not enter VR: ${e.message}`;
  }
}
$("enter").onclick = enter;

function startDesktop() {
  if (session) return;
  controls.enabled = false;
  desktop.start();
  camera.fov = 75; camera.updateProjectionMatrix();
  document.body.classList.add("playing");
  $("play").textContent = "Stop playing";
  $("help").hidden = false;
}
function stopDesktop() {
  desktop.stop();
  handDots.visible = true;
  document.body.classList.remove("playing");
  $("play").textContent = "Play with keyboard and mouse";
  $("help").hidden = true;
}
$("play").onclick = () => { if (desktop.active) stopDesktop(); else startDesktop(); };
if (params.get("play") === "desktop") startDesktop();

$("world").onchange = (ev) => press({ world: ev.target.value, task: null });
$("robot").onchange = (ev) => press({ robot: ev.target.value });
$("stop").onclick = () => press({ task: null });
$("again").onclick = () => press({ again: true });

(async () => {
  const ok = navigator.xr && await navigator.xr.isSessionSupported("immersive-vr").catch(() => false);
  xrReady = !!ok;
  canEnter();
  $("note").textContent = ok ? READY : "No headset here: this page plays with keyboard and mouse, or watches.";
  if (navigator.xr) {
    const ar = await navigator.xr.isSessionSupported("immersive-ar").catch(() => false);
    window.__arSupported = ar;
    if (ok) $("note").textContent += ar ? " This browser also reports immersive-ar." : "";
  }
})();
