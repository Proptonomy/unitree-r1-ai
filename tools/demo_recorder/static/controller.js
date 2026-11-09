// The Mac's page: every camera's live picture with its pose, one Record button for all of them, the outcome of each
// take, and the Mac's own camera as one of the cameras.
import { Link } from "./sync.js";
import { Camera, ROLES, fmt } from "./camera.js";

const $ = (id) => document.getElementById(id);
const tiles = $("tiles");
const remote = new Map();          // client id -> {el, last}
let take = null, takeT0 = 0, lastTake = null, info = null;

// ---- the Mac's own camera ----
const mine = document.createElement("div");
mine.className = "tile local";
tiles.appendChild(mine);
const mac = new Camera(mine, { preview: false, facing: "user", defaultName: "mac", defaultRole: "side", storeKey: "rec.mac." });

// ---- the controller's link ----
const link = new Link(onMessage);
link.setHello({ type: "hello", kind: "ctl", name: "controller" });

function onMessage(m) {
  if (m.type === "_open") { $("conn").textContent = "connected"; $("conn").className = "pill ok"; }
  else if (m.type === "_closed") { $("conn").textContent = "server not running"; $("conn").className = "pill warn"; }
  else if (m.type === "roster") roster(m);
  else if (m.type === "preview" || m.type === "status") update(m);
  else if (m.type === "avp") avpState(m);
  else if (m.type === "start") started(m);
  else if (m.type === "stop") stopped(m);
}

function roster(m) {
  const cams = m.clients.filter((c) => c.kind === "cam" && c.id !== mac.id);
  for (const id of [...remote.keys()]) if (!cams.find((c) => c.id === id)) { remote.get(id).el.remove(); remote.delete(id); }
  for (const c of cams) tile(c.id).name = c;
  for (const [id, t] of remote) label(t, cams.find((c) => c.id === id));
  if (m.take && !take) started({ ...m.take, type: "start" });
  if (!m.take && take) stopped({});
}

function tile(id) {
  if (!remote.has(id)) {
    const el = document.createElement("div");
    el.className = "tile";
    el.innerHTML = `<div class="stage"><img alt=""><div class="badge"><span class="dot"></span><span class="state">waiting for picture</span></div></div>
      <div class="camctl"><div class="who"></div><div class="stats mono"></div></div>`;
    tiles.appendChild(el);
    remote.set(id, { el, last: null });
  }
  return remote.get(id);
}
function label(t, c) {
  if (!c) return;
  t.el.querySelector(".who").innerHTML = `<b>${esc(c.name)}</b> <span class="muted">${esc(ROLES[c.role] || c.role || "")}</span>`;
}
function update(m) {
  if (m.id === mac.id) return;
  const t = tile(m.id); t.last = { ...t.last, ...m };
  label(t, m);
  if (m.jpg) t.el.querySelector("img").src = m.jpg;
  const st = t.last.state || "ready";
  t.el.dataset.state = st;
  t.el.querySelector(".state").textContent =
    st === "rec" ? `REC · ${t.last.mb ?? 0} MB sent` : st === "saved" ? `saved · ${t.last.msg || ""}` : (t.last.msg ? `${st} · ${t.last.msg}` : st);
  if (m.type === "preview")
    t.el.querySelector(".stats").textContent = `${m.res} · ${m.fps} fps · pose ${m.pose_fps}/s · hands ${m.hands}${m.body ? " + body" : ""} · clock ±${m.rtt == null ? "?" : Math.round(m.rtt / 2)} ms`;
}

// ---- the Vision Pro ----
function avpState(m) {
  const el = $("avp");
  el.classList.toggle("muted", !m.connected);
  if (!m.connected) { el.textContent = "not connected: open AVP Capture on the headset, same Wi-Fi"; return; }
  const fake = m.source && m.source !== "arkit" ? ` · ${esc(m.source.toUpperCase())}, not a person` : "";
  const space = m.space_open ? "" : " · capture space closed, no hands";
  const seen = m.left_seen == null ? "" : ` · seen L ${Math.round(m.left_seen * 100)}% R ${Math.round(m.right_seen * 100)}%`;
  const step = m.out_of_step ? " · NOT IN STEP: the headset hasn't confirmed (retrying)" : "";
  el.textContent = `hands ${Math.round(m.hand_hz)}/s · head ${Math.round(m.head_hz)}/s${seen} · round trip ${m.rtt_ms ?? "?"} ms${m.recording ? " · REC" : ""}${space}${fake}${step}`;
}

// ---- takes ----
function started(m) {
  take = m.take; takeT0 = performance.now() + Math.max(0, link.local(m.at) - performance.now());
  $("rec").classList.add("on"); $("outcome").classList.add("hidden");
  $("recInfo").textContent = `Take ${m.take}: clap once now.`;
}
function stopped() {
  if (take) lastTake = take;
  take = null; $("rec").classList.remove("on"); $("recTxt").textContent = "Record";
  if (lastTake) { $("outcome").classList.remove("hidden"); $("recInfo").textContent = `Saved ${lastTake}: how did it go?`; $("note").value = ""; }
  setTimeout(loadTakes, 1500);
}
function toggle() {
  if (take) { link.send({ type: "stop" }); return; }
  const notReady = [mac, ...remote.values()].filter((c) => (c.state ?? c.last?.state) && !["ready", "saved"].includes(c.state ?? c.last?.state));
  if (notReady.length) $("recInfo").textContent = `Note: ${notReady.length} camera(s) not ready.`;
  link.send({ type: "start", task: $("task").value, note: $("startState").value });
}
$("rec").onclick = toggle;
addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (e.key === "r" || e.key === "R") { e.preventDefault(); toggle(); }
});
for (const b of document.querySelectorAll("#outcome [data-o]")) b.onclick = () => saveOutcome(b.dataset.o);
$("note").addEventListener("keydown", (e) => { if (e.key === "Enter") saveOutcome(null); });
async function saveOutcome(outcome) {
  if (!lastTake) return;
  const body = { note: $("note").value, ...(outcome ? { outcome } : {}) };
  await fetch(`/api/take/${lastTake}/meta`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  for (const b of document.querySelectorAll("#outcome [data-o]")) b.classList.toggle("primary", b.dataset.o === outcome);
  loadTakes();
}
setInterval(() => { if (take) $("recTxt").textContent = `Stop · ${fmt(Math.max(0, performance.now() - takeT0) / 1000)}`; }, 250);

async function loadTakes() {
  const list = await (await fetch("/api/takes")).json();
  $("takes").innerHTML = list.length ? list.map((t) => {
    const vids = Object.entries(t.files).filter(([n]) => /\.(mp4|webm)$/.test(n));
    const poses = Object.entries(t.files).filter(([n]) => n.endsWith(".pose.jsonl"));
    return `<div class="take"><div><b>${esc(t.take)}</b> <span class="tag ${t.outcome || ""}">${t.outcome || "no outcome"}</span></div>
      <div class="muted">${esc(t.task_text)}${t.duration_s ? ` · ${t.duration_s} s` : ""}${t.note ? ` · ${esc(t.note)}` : ""}</div>
      <div class="mono">${vids.map(([n, b]) => `${esc(n)} ${(b / 1e6).toFixed(1)} MB`).join(" · ") || "no video yet"} · pose: ${poses.length}${t.avp ? ` · Vision Pro ${esc(t.avp.source)}, ${t.avp.seconds} s, ${t.avp.lost_packets} lost${t.avp.report ? `, ${esc(t.avp.report.verdict)}` : ""}${t.avp.headset_recording_confirmed === false ? ", NO LOSSLESS COPY: the headset never confirmed" : ""}` : ""}</div>
      ${t.avp?.report ? [...t.avp.report.fails, ...t.avp.report.warnings].map((x) => `<div class="muted">${esc(x)}</div>`).join("") : ""}</div>`;
  }).join("") : `<div class="muted">No takes yet.</div>`;
}

// ---- setup ----
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
(async () => {
  info = await (await fetch("/api/info")).json();
  $("task").innerHTML = Object.entries(info.tasks).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("");
  try { $("task").value = localStorage.getItem("rec.task") || "case_on"; } catch { /* */ }
  $("task").onchange = () => { try { localStorage.setItem("rec.task", $("task").value); } catch { /* */ } };
  const url = info.cam_urls.find((u) => /\/\/(192\.168|10\.|172\.)/.test(u)) || info.cam_urls[0];
  $("camUrl").textContent = url || "no network address found";
  if (url && window.qrcode) {
    const q = qrcode(0, "M"); q.addData(url); q.make();
    $("qr").innerHTML = q.createSvgTag({ cellSize: 4, margin: 2, scalable: true });
  }
  loadTakes();
})();
