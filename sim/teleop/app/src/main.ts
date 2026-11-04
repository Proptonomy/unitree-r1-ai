import "./style.css";
import { HANDS, S, persistTargets, resetTargets, restoreTargets, store, type Frame, type Source, type Status } from "./state";
import { claim, cmd, connect, hello, me, send, sendAction, sinceSend } from "./net";
import { buildScene, nextView, render, showFrame, zoom } from "./view";
import { applyHands, gamepadTick, gripMode, keyboardTick, keys, onWheel, startWebcam, stopWebcam, toggleGrip, webcamTick, kbHands } from "./inputs";
import { episode, noteSaved, renderChips, renderFrame, renderHelp, renderSession, resetEpisode, toast } from "./hud";
import { renderer } from "./view";
import { startReplay } from "./replay";

const $ = (id: string) => document.getElementById(id) as HTMLElement;
let lastFrameT = 0;

// ---------- server messages ----------
function onStatus(m: Status) {
  const prevId = S.status?.id;
  S.status = m;
  if (m.tasks) S.tasks = m.tasks;
  S.task = m.task;
  if (m.id !== prevId) { resetEpisode(); $("done").classList.add("hidden"); }
  if (!m.running && m.home) { resetTargets(m.home); S.ready = true; }
  else if (m.running && !S.ready) S.ready = restoreTargets(m.id);        // a reload mid-episode: carry on in place
  if (m.saved) {
    const ok = / success/.test(m.text) && !/no success/.test(m.text);
    noteSaved(m.task, ok, lastFrameT);
    toast(`Saved · ${ok ? "success" : "no success"}`, ok ? "ok" : "");
  } else if (/^discarded/.test(m.text)) toast("Discarded · same start again", "warn");
  else if (/^SUCCESS/.test(m.text)) { /* the done card says it */ }
  renderChips(); renderSession(); renderName(); renderHelp();
}
function renderName() { $("nameChip").textContent = me.name ? `you · ${me.name}` : "you"; }
function onFrame(fr: Frame) {
  S.frame = fr; lastFrameT = fr.t;
  if (!S.ready && fr.wrists) {      // running, nothing stored for this episode: take the hands where they are
    for (const s of HANDS) S.tgt[s].pos = fr.wrists[s].pos.slice(0, 3) as [number, number, number];
    S.ready = true;
  }
  showFrame(fr);
  // a target pushed into the mattress stays just under where the hand stopped (no wind-up below the bed)
  for (const s of HANDS) { const w = fr.wrists?.[s]; if (w && S.tgt[s].pos[2] < w.pos[2] - 0.02) S.tgt[s].pos[2] = w.pos[2] - 0.02; }
  renderFrame(fr);
}
// ?replay=<episode_id> plays a saved episode (replay.ts) instead of joining the game
const REPLAY = new URLSearchParams(location.search).get("replay");
if (REPLAY) startReplay(REPLAY, { scene: buildScene, frame: onFrame, status: onStatus }, toast);
else connect({
  welcome: () => renderName(),
  scene: buildScene, frame: onFrame, status: onStatus,
  closed: () => { $("rec").textContent = "OFFLINE · start sim/teleop/server.py"; $("rec").classList.remove("on"); S.ready = false; },
});

// ---------- actions ----------
const act = {
  reset: () => { cmd("reset"); $("done").classList.add("hidden"); },
  save: () => { cmd("save"); $("done").classList.add("hidden"); },
  discard: () => { cmd("discard"); $("done").classList.add("hidden"); },
  view: () => toast(`View: ${nextView()}`),
  // every task the server has, in a fixed order (the duvet, then the pillow ones up to the whole swap)
  task: () => {
    const order = ["cover_on", "cover_off", "case_off", "case_on", "case_on_started", "case_swap"];
    const have = order.filter((t) => !Object.keys(S.tasks).length || t in S.tasks);
    S.task = have[(have.indexOf(S.task) + 1) % have.length] ?? "cover_on";
    cmd("reset"); renderChips(); toast(`Task: ${S.tasks[S.task] ?? S.task}`);
  },
};
async function setSource(src: Source) {
  if (src === S.src && (src !== "webcam" || $("cam").style.display === "block")) return;
  S.src = src; store("teleop.src", src);
  if (src === "webcam") { if (!(await startWebcam())) toast("Webcam failed: check the camera permission", "warn"); } else stopWebcam();
  renderChips(); renderHelp();
}
const SOURCES: Source[] = ["keyboard", "webcam", "gamepad"];

// ---------- keys ----------
const modal = (id: string, on?: boolean) => $(id).classList.toggle("hidden", on === undefined ? undefined : !on);
addEventListener("keydown", (e) => {
  const tag = (e.target as HTMLElement).tagName;
  if (tag === "INPUT" || tag === "SELECT") { if (e.key === "Escape") (e.target as HTMLElement).blur(); else return; }
  const k = e.key, lk = k.toLowerCase();
  if (["Tab", " ", "\u00a0", "Backspace", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Enter"].includes(k)) e.preventDefault();
  if (k === "Escape") { for (const id of ["help", "done", "onboard"]) modal(id, false); return; }
  if (k === "?") { renderHelp(); modal("help"); return; }
  if (lk === "l" && !e.repeat) { $("legend").classList.toggle("hidden"); store("teleop.legend", $("legend").classList.contains("hidden") ? "0" : "1"); return; }
  if (e.repeat && [" ", "enter", "backspace", "r", "t", "tab", "v", "m", "h", "i"].includes(lk)) return;
  keys.add(lk);
  if (e.metaKey || e.ctrlKey) return;
  if (k === "Enter") act.save();
  else if (k === "Backspace") act.discard();
  else if (lk === "r") act.reset();
  else if (lk === "t") act.task();
  else if (lk === "v") act.view();
  else if (lk === "i") setSource(SOURCES[(SOURCES.indexOf(S.src) + 1) % SOURCES.length]);
  else if (lk === "m") { S.kbMode = S.kbMode === "two" ? "one" : "two"; store("teleop.kbMode", S.kbMode); renderChips(); renderHelp(); toast(S.kbMode === "two" ? "Two hands: keyboard + trackpad" : "One hand at a time"); }
  else if (lk === "h" && S.src === "keyboard" && S.kbMode === "two") { S.kbHand = S.kbHand === "left" ? "right" : "left"; renderChips(); renderHelp(); toast(`Keyboard → ${S.kbHand} hand`); }
  else if (k === " " || k === "\u00a0") toggleGrip(kbHands(), gripMode(e));     // (Option+Space types U+00A0 on a Mac)
  else if (k === "+" || k === "=") zoom(0.85); else if (k === "-") zoom(1 / 0.85);
  else if (S.kbMode === "one") {
    if (k === "1") S.sel = "left"; else if (k === "2") S.sel = "right"; else if (k === "3") S.sel = "both";
    else if (k === "Tab") S.sel = ({ left: "right", right: "both", both: "left" } as const)[S.sel];
    renderChips();
  }
});
addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
// this page drives only once its user has touched a control (see S.active)
const wake = () => { if (!S.active) { S.active = true; renderChips(); } };
// (not on hover: a pointer merely passing over the view woke a watching tab into someone else's episode)
for (const ev of ["keydown", "pointerdown", "wheel"]) addEventListener(ev, wake, { capture: true });
addEventListener("blur", () => keys.clear());
renderer.domElement.addEventListener("wheel", (e) => onWheel(e, zoom), { passive: false });

// ---------- buttons ----------
$("bReset").onclick = act.reset; $("bSave").onclick = act.save; $("bDiscard").onclick = act.discard;
$("dSave").onclick = act.save; $("dRetry").onclick = act.reset; $("dDiscard").onclick = act.discard; $("dKeep").onclick = () => modal("done", false);
$("bTask").onclick = act.task; $("bView").onclick = act.view;
$("legendHide").onclick = () => { $("legend").classList.add("hidden"); store("teleop.legend", "0"); toast("Controls hidden · L shows them"); };
try { if (localStorage.getItem("teleop.legend") === "0") $("legend").classList.add("hidden"); } catch { /* */ }
$("bHelp").onclick = () => { renderHelp(); modal("help"); };
$("srcChip").onclick = () => setSource(SOURCES[(SOURCES.indexOf(S.src) + 1) % SOURCES.length]);
// two players: claim a hand on its card; a claimed hand takes actions only from its claimer
for (const id of ["handL", "handR"]) $(id).addEventListener("click", (e) => {
  const b = (e.target as HTMLElement).closest("button.claim") as HTMLButtonElement | null; if (!b) return;
  const side = b.dataset.side!, cl = S.status?.claims ?? {} as any;
  const mineNow = (["left", "right"] as const).filter((s) => cl[s]?.client === me.client);
  if (cl[side]?.client === me.client) claim(mineNow.filter((s) => s !== side));
  else if (!cl[side]) { claim([...mineNow, side]); toast(`You drive the ${side} hand`); }
  else toast(`${cl[side].name} drives the ${side} hand`, "warn");
});
$("nameChip").onclick = () => { const i = $("nameEdit") as HTMLInputElement; i.value = me.name; $("nameChip").classList.add("hidden"); i.classList.remove("hidden"); i.focus(); i.select(); };
$("nameEdit").addEventListener("keydown", (e) => {
  const i = e.target as HTMLInputElement;
  if (e.key === "Enter" || e.key === "Escape") {
    if (e.key === "Enter" && i.value.trim()) { hello(i.value.trim()); renderName(); }
    i.classList.add("hidden"); $("nameChip").classList.remove("hidden"); e.stopPropagation();
  }
});
$("modeChip").onclick = () => dispatchEvent(new KeyboardEvent("keydown", { key: "m" }));
for (const b of document.querySelectorAll<HTMLButtonElement>(".choice")) {
  b.onclick = () => { store("teleop.onboarded", "1"); modal("onboard", false); setSource(b.dataset.src as Source); renderHelp(); modal("help", true); };
}
try { if (!REPLAY && !localStorage.getItem("teleop.onboarded")) modal("onboard", true); } catch { /* private mode: skip */ }
if (S.src === "webcam") setSource("webcam").catch(() => {}); else stopWebcam();
renderChips(); renderSession(); renderHelp();
addEventListener("gamepadconnected", () => { renderHelp(); toast("Gamepad connected"); });

// ---------- loop ----------
let lastT = performance.now(), lastPersist = 0;
function tick(now: number) {
  const dt = Math.min(0.1, (now - lastT) / 1000); lastT = now;
  keyboardTick(dt);
  if (S.src === "gamepad") gamepadTick(dt, act);
  if (S.src === "webcam") webcamTick(now);
  if (S.ready && S.active && (S.dirty || sinceSend(now) > 100)) sendAction(now);
  if (now - lastPersist > 250) { persistTargets(); lastPersist = now; }
  render();
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// for scripted checks in the page (pipeline tests): the same surface as the old page
(window as any).teleop = {
  tgt: S.tgt, send, get sel() { return S.sel; }, set sel(v) { S.sel = v; }, get frame() { return S.frame; },
  toggleGrip: (mode: "auto" | "duvet" | "top" = "auto") => toggleGrip(kbHands(), mode), cmd, applyHands, S, episode,
  preview: (fr: Frame) => { showFrame(fr); renderFrame(fr); },     // draw a frame locally (nothing is sent)
};
