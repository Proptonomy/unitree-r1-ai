// The HUD: top bar, hand cards, action points, session panel, score, toasts and the modals.
import { BED, HANDS, S, graspPoint, other, selected, store, type Frame, type Side } from "./state";
import { camQuality } from "./inputs";
import { latencyMs } from "./net";

const $ = (id: string) => document.getElementById(id) as HTMLElement;
const pct = (x: number) => `${Math.round(100 * x)} %`;
const GOAL: Record<string, number> = { cover_on: 0.9, cover_off: 0.1 };

export function toast(text: string, kind: "ok" | "warn" | "" = "") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`; el.textContent = text;
  $("toasts").append(el); setTimeout(() => el.remove(), 2700);
}

// ---------- what a hand holds ----------
export function holdLabel(kind: string | null | undefined, n: number, grip: number, mode: string) {
  if (!grip) return mode === "duvet" ? "Open · duvet grip armed" : "Open";
  if (!n) return "Closed on nothing";
  const names: Record<string, string> = { hem: "Cover opening", cover: "Cover", duvet: "Duvet", stack: "Cover + duvet together" };
  const k = kind ?? "";
  return names[k] ?? k.replace(/[_+]/g, " + ").replace(/\b\w/g, (c) => c.toUpperCase());     // e.g. cover+duvet
}
const holds = (fr: Frame, s: Side, what: string) => !!fr.held?.[s] && (fr.grip_kind?.[s] ?? "").includes(what);
const heightOf = (fr: Frame, s: Side) => { const w = fr.wrists[s]; return graspPoint(s, w.pos, w.quat)[2] - BED.top; };

// ---------- action points: a checklist that ticks itself from the sim state ----------
interface Step { id: string; text: string; hint: () => string; done: (fr: Frame, ep: Episode) => boolean; }
interface Episode { start: number | null; latched: Set<string>; }
export const episode: Episode = { start: null, latched: new Set() };

const gripKeys = (forDuvet: boolean) => {
  const sh = forDuvet ? "Shift+" : "";
  if (S.src === "webcam") return forDuvet ? "pinch (duvet: hold Shift)" : "pinch thumb and index";
  if (S.src === "gamepad") return forDuvet ? "hold X + trigger" : "trigger";
  return S.kbMode === "two" ? `${sh}Space (keyboard hand) or ${sh}click (trackpad hand)` : `${sh}Space or ${sh}click`;
};
const STEPS: Record<string, Step[]> = {
  cover_on: [
    { id: "duvet", text: "Hold the duvet", hint: () => `One hand on an exposed part of the duvet: ${gripKeys(true)}.`, done: (fr) => HANDS.some((s) => holds(fr, s, "duvet")) },
    { id: "opening", text: "Take the cover's opening", hint: () => `Other hand to the cover's open end: ${gripKeys(false)}.`, done: (fr) => HANDS.some((s) => holds(fr, s, "hem")) },
    { id: "mouth", text: "Open the mouth", hint: () => "Lift the opening hand 15 cm or more so the cover gapes.", done: (fr) => HANDS.some((s) => holds(fr, s, "hem") && heightOf(fr, s) > 0.15) },
    { id: "pull", text: "Pull the cover along", hint: () => "Draw the opening along the duvet; let go and re-grip closer in.", done: (fr, ep) => ep.start != null && fr.score.inside >= ep.start + 0.1 },
    { id: "goal", text: "Cover ≥ 90 %, duvet on the bed", hint: () => "Keep the duvet on the mattress while you finish.", done: (fr) => !!fr.score.success },
    { id: "save", text: "Save the episode", hint: () => "Press Enter to save it as a demonstration.", done: () => false },
  ],
  cover_off: [
    { id: "duvet", text: "Hold the duvet", hint: () => `One hand on the duvet: ${gripKeys(true)}.`, done: (fr) => HANDS.some((s) => holds(fr, s, "duvet")) },
    { id: "cover", text: "Take the cover", hint: () => `Other hand on the cover near its closed end: ${gripKeys(false)}.`, done: (fr) => HANDS.some((s) => holds(fr, s, "cover") || holds(fr, s, "hem")) },
    { id: "pull", text: "Pull the cover off", hint: () => "Draw the cover away from the duvet; re-grip as you go.", done: (fr, ep) => ep.start != null && fr.score.inside <= ep.start - 0.1 },
    { id: "goal", text: "Cover ≤ 10 %, duvet on the bed", hint: () => "Keep the duvet on the mattress.", done: (fr) => !!fr.score.success },
    { id: "save", text: "Save the episode", hint: () => "Press Enter to save it as a demonstration.", done: () => false },
  ],
};
export function resetEpisode() { episode.start = null; episode.latched.clear(); }
function renderSteps(fr: Frame) {
  const steps = STEPS[S.task] ?? STEPS.cover_on;
  if (episode.start == null) episode.start = fr.score.inside;
  for (const st of steps) {
    // the server's own state wins when it sends one (an array of {id, done}, or a map id -> done)
    const ss: any = fr.steps;
    const srv: boolean | undefined = Array.isArray(ss) ? ss.find((x: any) => x.id === st.id)?.done : ss?.[st.id];
    if (srv ?? st.done(fr, episode)) episode.latched.add(st.id);
  }
  const cur = steps.find((st) => !episode.latched.has(st.id));
  $("stepList").innerHTML = steps.map((st, i) =>
    `<li class="${episode.latched.has(st.id) ? "done" : st === cur ? "cur" : ""}"><b>${episode.latched.has(st.id) ? "✓" : i + 1}</b><span>${st.text}</span></li>`).join("");
  $("hint").textContent = cur ? cur.hint() : "";
}

// ---------- session stats (this browser, today) ----------
const today = () => new Date().toISOString().slice(0, 10);
interface Session { day: string; saved: Record<string, number>; success: Record<string, number>; seconds: number; }
function loadSession(): Session {
  try { const v = JSON.parse(localStorage.getItem("teleop.session") || "null"); if (v && v.day === today()) return v; } catch { /* none */ }
  return { day: today(), saved: {}, success: {}, seconds: 0 };
}
const session = loadSession();
export function noteSaved(task: string, success: boolean, seconds: number) {
  session.saved[task] = (session.saved[task] || 0) + 1;
  if (success) session.success[task] = (session.success[task] || 0) + 1;
  session.seconds += seconds;
  store("teleop.session", JSON.stringify(session));
  renderSession();
}
export function renderSession() {
  const row = (t: string, label: string) => {
    const n = session.saved[t] || 0, ok = session.success[t] || 0;
    return `<div>${label} <span>${n}</span> saved · <span>${n ? Math.round((100 * ok) / n) : 0} %</span> success</div>`;
  };
  $("sessionBody").innerHTML = row("cover_on", "Cover on") + row("cover_off", "Cover off") + `<div>Recorded <span>${(session.seconds / 60).toFixed(1)}</span> min today</div>`;
}

// ---------- per frame ----------
let shownDoneFor: string | null = null;
export function renderFrame(fr: Frame) {
  const sc = fr.score, goal = GOAL[S.task] ?? 0.9;
  $("clock").textContent = `${fr.t.toFixed(1)} s`;
  const rec = $("rec"); rec.classList.toggle("on", fr.rec.running); rec.textContent = fr.rec.running ? `REC ${fr.rec.rows}` : "STANDBY · move to start";
  const sp = $("speed"); sp.textContent = fr.rec.running ? `${fr.rtf >= 1 ? "1.00" : fr.rtf.toFixed(2)}×` : "paused"; sp.classList.toggle("slow", fr.rec.running && fr.rtf < 0.97);
  sp.title = fr.rtf < 0.97 ? "the Mac can't keep up: slow motion" : "simulation speed";
  const ms = latencyMs(); $("lat").textContent = ms == null ? "–" : `${Math.round(ms)} ms`;
  $("scoreVal").textContent = pct(sc.inside);
  const fill = $("scoreFill"); fill.style.width = `${100 * Math.min(1, sc.inside)}%`; fill.classList.toggle("ok", !!sc.success);
  $("scoreGoal").style.left = `${100 * goal}%`;
  const bed = $("bedVal"); bed.textContent = pct(sc.on_bed); bed.classList.toggle("bad", sc.on_bed < 0.8);
  for (const s of HANDS) renderHand(fr, s);
  renderSteps(fr);
  // the success moment, once per episode
  const id = S.status?.id ?? "";
  if (sc.success && fr.rec.first_success != null && shownDoneFor !== id) {
    shownDoneFor = id;
    $("doneScore").textContent = pct(sc.inside);
    $("doneMeta").textContent = `${S.tasks[S.task] ?? S.task} · done at ${fr.rec.first_success.toFixed(1)} s · duvet ${pct(sc.on_bed)} on the bed`;
    $("done").classList.remove("hidden");
  }
}
function driver(s: Side) {
  if (S.src === "gamepad") return s === "left" ? "left stick" : "right stick";
  if (S.src === "webcam") return camQuality[s] > 0.5 ? "tracked" : "not seen";
  if (S.kbMode === "two") return s === S.kbHand ? "keyboard" : "trackpad";
  return selected().includes(s) ? "active" : "idle";
}
function renderHand(fr: Frame, s: Side) {
  const el = $(s === "left" ? "handL" : "handR"), t = S.tgt[s], n = fr.held?.[s] || 0;
  const h = fr.wrists?.[s] ? heightOf(fr, s) : 0;
  const active = S.src === "keyboard" && (S.kbMode === "two" || selected().includes(s));
  el.classList.toggle("sel", active || (S.src === "webcam" && camQuality[s] > 0.5));
  el.innerHTML = `<div class="head"><span class="name"><i></i>${s === "left" ? "Left" : "Right"}</span><span class="drv">${driver(s)}</span></div>
    <div class="hold ${n ? "on" : ""}">${holdLabel(fr.grip_kind?.[s], n, t.grip, t.mode)}</div>
    <div class="row2"><span>height <b class="mono">${Math.round(100 * h)} cm</b></span><span>${n ? `<b class="mono">${n}</b> pts` : ""}</span></div>
    <div class="gauge"><i style="width:${Math.max(0, Math.min(100, (100 * h) / 0.6))}%"></i></div>`;
}

// ---------- top bar chips ----------
export function renderChips() {
  $("srcChip").textContent = { keyboard: "keyboard + trackpad", gamepad: "gamepad", webcam: "webcam" }[S.src];
  const mc = $("modeChip");
  mc.classList.toggle("hidden", S.src !== "keyboard");
  mc.textContent = S.kbMode === "two" ? `two hands · keys → ${S.kbHand}` : `one hand · ${S.sel}`;
  $("srcChip").classList.toggle("watch", !S.active);
  if (!S.active) $("srcChip").textContent = "watching · touch a control to drive";
  $("taskName").textContent = S.tasks[S.task] ?? S.task.replace("_", " ");
  $("scoreLabel").textContent = S.task === "cover_off" ? "Cover still on" : "Cover on duvet";
}

// ---------- help: the controls for the active input ----------
export function renderHelp() {
  const common: [string, string][] = [["R · ↵ · ⌫", "reset · save · discard"], ["T · V", "switch task · next camera view"], ["right-drag · pinch · + / −", "orbit · zoom"], ["I · ?", "next input source · this help"]];
  const by: Record<string, [string, string][]> = {
    keyboard: S.kbMode === "two" ? [
      [`W A S D`, `move the ${S.kbHand} hand over the bed`], ["E / Q", `${S.kbHand} hand up / down`], ["Z / C", `turn the ${S.kbHand} hand`],
      ["Space · Shift+Space", `${S.kbHand} hand: grip / grip the duvet`],
      ["trackpad", `move the ${other(S.kbHand)} hand`], ["scroll", `${other(S.kbHand)} hand up / down`], [", / .", `turn the ${other(S.kbHand)} hand`],
      ["click · Shift+click", `${other(S.kbHand)} hand: grip / grip the duvet`],
      ["H", "swap: keyboard drives the other hand"], ["M", "one-hand mode"],
    ] : [
      ["1 · 2 · 3 · Tab", "select left · right · both"], ["trackpad · arrows", "move the selected hand(s)"], ["scroll · W / S", "up / down"],
      ["Q / E · Z / C", "turn · tilt the palm"], ["Space / click · Shift+", "grip · grip the duvet"], ["M", "two-hands mode"],
    ],
    gamepad: [["left / right stick", "left / right hand over the bed"], ["hold LB / RB", "that stick: up/down and turn"], ["LT / RT", "grip (hold X, the left face button: the duvet)"],
      ["top face button · Start · Back", "reset · save · discard"], ["right face button", "next view"], ["Switch Pro", "same positions: its B is the bottom button"]],
    webcam: [["move your hand", "left/right and forward/back over the bed (down = pull back)"], ["hold H", "up/down moves the hand's height instead"], ["E / Q", "both hands up / down"],
      ["pinch thumb + index", "grip"], ["make a fist", "lift the hand (clutch): re-centre, open to carry on"], ["swap · reach", "in the camera panel"]],
  };
  $("helpMode").textContent = { keyboard: S.kbMode === "two" ? "keyboard + trackpad, two hands" : "keyboard + trackpad, one hand", gamepad: "gamepad", webcam: "webcam" }[S.src];
  $("helpTable").innerHTML = [...by[S.src], ...common].map(([k, v]) => `<tr><td><kbd>${k}</kbd></td><td>${v}</td></tr>`).join("");
}
