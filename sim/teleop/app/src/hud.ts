// The HUD: top bar, hand cards, action points, session panel, score, toasts and the modals.
import { BED, HANDS, S, graspPoint, other, selected, store, type Frame, type Side } from "./state";
import { camQuality, pad } from "./inputs";
import { latencyMs, me } from "./net";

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
  if (!grip) return mode === "duvet" ? "Open · duvet grip armed" : mode === "top" ? "Open · top-layer grip" : "Open";
  if (!n) return "Closed on nothing";
  const pillowTask = S.task.startsWith("case");
  const names: Record<string, string> = pillowTask
    ? { hem: "Case opening", case: "Case", cover: "Case", pillow: "Pillow", stack: "Case + pillow together" }
    : { hem: "Cover opening", cover: "Cover", duvet: "Duvet", stack: "Cover + duvet together" };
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
const S_PILLOW = () => S.task.startsWith("case");
// the server's step ids -> wording and a hint (its labels are short; the hints say which keys, for the active input)
const SERVER_STEPS: Record<string, { text: string | (() => string); hint: () => string }> = {
  hold_duvet: { text: "Hold the duvet", hint: () => `One hand on a bare part of the duvet, or reach in through the opening: ${gripKeys(true)}.` },
  take_opening: { text: () => `Take the ${S_PILLOW() ? "case" : "cover"}'s opening`, hint: () => `${S_PILLOW() ? "One hand" : "Other hand"} to the ${S_PILLOW() ? "case" : "cover"}'s open edge: ${gripKeys(false)}.` },
  open_mouth: { text: "Open the mouth", hint: () => S_PILLOW() ? "Lift the opening hand so the case gapes at the pillow's end." : "Lift the opening hand so the cover gapes over the duvet." },
  pull_along: { text: "Pull the cover along", hint: () => "Draw the opening along the duvet; let go and re-grip closer in." },
  covered: { text: () => S_PILLOW() ? "Case ≥ 90 %, pillow on the bed" : "Cover ≥ 90 %, duvet on the bed", hint: () => "Keep the duvet on the mattress while you finish." },
  take_closed_end: { text: "Take the cover's closed end", hint: () => `Other hand on the far end of the cover: ${gripKeys(false)}.` },
  pull_off: { text: "Pull the cover off", hint: () => "Draw the cover away from the duvet; re-grip as you go." },
  uncovered: { text: () => S_PILLOW() ? "Case ≤ 10 %, pillow on the bed" : "Cover ≤ 10 %, duvet on the bed", hint: () => "Keep it on the mattress." },
  save: { text: "Save the episode", hint: () => "Press Enter to save it as a demonstration." },
  hold_case_end: { text: "Hold the case's closed end", hint: () => `One hand on the case's far end, beyond the pillow: ${gripKeys(false)}.` },
  reach_in: { text: "Reach in through the opening", hint: () => "Other hand to the opening, then in between the case's layers, over the pillow." },
  take_pillow: { text: "Take the pillow", hint: () => `Inside the case, grip the pillow: ${gripKeys(true)}.` },
  pull_out: { text: "Pull the pillow out", hint: () => "Draw the pillow out toward the opening while the other hand holds the case." },
  pull_over: { text: "Stuff the pillow in", hint: () => "Push the pillow into the mouth with the other hand; let go, take a new hold, push again." },
};
function renderSteps(fr: Frame) {
  if (Array.isArray(fr.steps)) {
    const list = fr.steps, cur = fr.step ?? list.findIndex((x) => !x.done);
    $("stepList").innerHTML = list.map((st, i) => {
      const w = SERVER_STEPS[st.id];
      const text = typeof w?.text === "function" ? w.text() : w?.text;
      return `<li class="${st.done ? "done" : i === cur ? "cur" : ""}"><b>${st.done ? "✓" : i + 1}</b><span>${text ?? st.label ?? st.id}</span></li>`;
    }).join("");
    const c = list[cur];
    $("hint").textContent = c ? (SERVER_STEPS[c.id]?.hint() ?? c.label ?? "") : "";
    return;
  }
  const steps = STEPS[S.task] ?? STEPS.cover_on;          // an older server: work the steps out here
  if (episode.start == null) episode.start = fr.score.inside;
  for (const st of steps) if (st.done(fr, episode)) episode.latched.add(st.id);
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
  const srv = S.status?.session;
  const row = (t: string, label: string) => {
    const n = srv ? srv.tasks?.[t]?.saved ?? 0 : session.saved[t] || 0, ok = srv ? srv.tasks?.[t]?.success ?? 0 : session.success[t] || 0;
    return `<div>${label} <span>${n}</span> saved · <span>${n ? Math.round((100 * ok) / n) : 0} %</span> success</div>`;
  };
  const names: Record<string, string> = { cover_on: "Cover on", cover_off: "Cover off", case_off: "Case off", case_on: "Case on",
    case_on_started: "Case on (started)", case_swap: "Case swap" };
  const shown = Object.keys(names).filter((t) => t.startsWith("cover") || (srv?.tasks?.[t]?.saved ?? 0) > 0 || t === S.task);
  $("sessionBody").innerHTML = shown.map((t) => row(t, names[t])).join("") + `<div>Recorded <span>${(srv ? Object.values(srv.tasks ?? {}).reduce((a, v) => a + (v.minutes || 0), 0) : session.seconds / 60).toFixed(1)}</span> min today</div>`;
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
  $("bedLabel").textContent = S.task.startsWith("case") ? "Pillow on bed" : "Duvet on bed";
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
  const el = $(s === "left" ? "handL" : "handR"), t = S.tgt[s], n = fr.held?.[s] || 0, sh = fr.hands?.[s];
  const h = sh ? sh.height : fr.wrists?.[s] ? heightOf(fr, s) : 0;
  const kind = sh ? sh.holding : fr.grip_kind?.[s];
  const cl = S.status?.claims?.[s], mine = !!cl && cl.client === me.client;
  const claimBtn = `<button class="claim ${mine ? "mine" : cl ? "taken" : ""}" data-side="${s}">${mine ? `you · release` : cl ? `${cl.name}` : "claim"}</button>`;
  const active = S.src === "keyboard" && (S.kbMode === "two" || selected().includes(s));
  el.classList.toggle("sel", active || (S.src === "webcam" && camQuality[s] > 0.5));
  el.classList.toggle("missed", !!t.grip && !n);
  // what the grip holds, worked out from the points it holds: the cover alone, or the cover with the duvet under it
  const cp = sh?.cover_points ?? 0, dp = sh?.duvet_points ?? 0, pt = S.task.startsWith("case");
  const outer = pt ? "case" : "cover", inner = pt ? "pillow" : "duvet", innerPts = pt ? "" : ` ${dp} pts`;
  const layers = !n ? "" : sh ? (cp && dp ? `<span class="tag both">${outer} + ${inner}</span> <span class="mono">${cp}${pt ? " pts" : ` + ${dp} pts`}</span>`
    : cp ? `<span class="tag cover">${kind === "hem" ? `${outer} opening only` : `${outer} only`}</span> <span class="mono">${cp} pts</span>`
    : dp ? `<span class="tag duvet">${inner} only</span> <span class="mono">${innerPts}</span>` : "") : `<span class="mono">${n} pts</span>`;
  // pressure: how hard the held cloth pulls (against where the grip slips) and how hard the hand presses down
  const gf = sh?.grip_force, gl = sh?.grip_limit || 40, pf = sh?.press_force;
  const gq = gf == null ? 0 : Math.min(1, gf / gl);
  const gCls = gq > 0.9 ? "bad" : gq > 0.7 ? "warn" : "";
  const meter = (label: string, v: number | undefined, frac: number, cls: string, unit = "N") =>
    `<div class="meter ${cls}"><span>${label}</span><div class="mbar"><i style="width:${100 * frac}%"></i></div><b class="mono">${v == null ? "–" : `${v.toFixed(0)} ${unit}`}</b></div>`;
  el.innerHTML = `<div class="head"><span class="name"><i></i>${s === "left" ? "Left" : "Right"}</span><span class="drv">${driver(s)}</span></div>
    <div class="hold ${n ? "on" : ""}">${holdLabel(kind, n, t.grip, t.mode)}</div>
    <div class="layers">${layers || "&nbsp;"}</div>
    ${meter("grip", gf, gq, gCls)}${meter("press", pf, pf == null ? 0 : Math.min(1, pf / 40), pf != null && pf > 30 ? "warn" : "")}
    ${meter("height", 100 * h, Math.max(0, Math.min(1, h / 0.6)), "", "cm")}
    ${sh?.reach ? meter("reach", 100 * sh.reach.out, Math.min(1, sh.reach.out), sh.reach.out > 0.99 ? "bad" : sh.reach.out > 0.9 ? "warn" : "", "%") : ""}
    ${sh?.reach && sh.reach.out > 0.99 ? `<div class="slip">at the robot's full reach (bent ${sh.reach.lean_deg.toFixed(0)}°)</div>` : ""}
    ${gCls === "bad" ? `<div class="slip">grip at its limit: it will slip</div>` : ""}
    ${t.grip && !n ? `<div class="miss">closed on nothing: let go (Space), move the dot onto the ${S.task.startsWith("case") ? "pillow or case" : "cover or duvet"} and grip again</div>` : ""}
    <div class="claimRow">${claimBtn}</div>`;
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
  $("scoreLabel").textContent = ({ cover_on: "Cover on duvet", cover_off: "Cover still on", case_on: "Case on pillow", case_on_started: "Case on pillow", case_off: "Case still on" } as Record<string, string>)[S.task] ?? "Score";
}

// ---------- help: the controls for the active input ----------
export function renderHelp() {
  const { mode, own, common } = helpRows();
  const row = ([k, v]: [string, string]) => `<tr><td><kbd>${k}</kbd></td><td>${v}</td></tr>`;
  $("helpMode").textContent = mode;
  $("helpTable").innerHTML = [...own, ...common].map(row).join("");
  $("legendMode").textContent = mode;
  $("legendTable").innerHTML = [...own, common[0]].map(row).join("");
}
const innerName = () => (S.task.startsWith("case") ? "pillow" : "duvet");
function helpRows() {
  const common: [string, string][] = [["R · ↵ · ⌫", "reset · save · discard"], ["T · V", "switch task · next camera view"], ["right-drag · pinch · + / −", "orbit · zoom"], ["I · ?", "next input source · this help"]];
  const by: Record<string, [string, string][]> = {
    keyboard: S.kbMode === "two" ? [
      [`W A S D`, `move the ${S.kbHand} hand over the bed`], ["E / Q", `${S.kbHand} hand up / down`], ["Z / C", `turn the ${S.kbHand} hand`],
      ["Space · Shift+Space", `${S.kbHand} hand: grip / grip the ${innerName()}`],
      ["Alt+Space · Alt+click", "grip the opening's top layer only (to open a mouth)"],
      ["trackpad", `move the ${other(S.kbHand)} hand`], ["scroll", `${other(S.kbHand)} hand up / down`], [", / .", `turn the ${other(S.kbHand)} hand`],
      ["click · Shift+click", `${other(S.kbHand)} hand: grip / grip the ${innerName()}`],
      ["H", "swap: keyboard drives the other hand"], ["M", "one-hand mode"],
    ] : [
      ["1 · 2 · 3 · Tab", "select left · right · both"], ["trackpad · arrows", "move the selected hand(s)"], ["scroll · W / S", "up / down"],
      ["Q / E · Z / C", "turn · tilt the palm"], ["Space / click · Shift+", `grip · grip the ${innerName()}`], ["M", "two-hands mode"],
    ],
    gamepad: (() => {
      const nin = /Pro Controller|057e/i.test(pad()?.id ?? "");      // a Switch Pro: same positions, Nintendo letters
      const L = nin ? { lb: "L", rb: "R", lt: "ZL", rt: "ZR", left: "Y", top: "X", right: "A", start: "+", back: "−" } : { lb: "LB", rb: "RB", lt: "LT", rt: "RT", left: "X", top: "Y", right: "B", start: "Start", back: "Back" };
      return [["left / right stick", "left / right hand over the bed"], [`hold ${L.lb} / ${L.rb}`, "that stick: up/down and turn"], [`${L.lt} / ${L.rt}`, `grip (hold ${L.left}: the duvet)`],
        [`${L.top} · ${L.start} · ${L.back}`, "reset · save · discard"], [L.right, "next view"]] as [string, string][];
    })(),
    webcam: [["move your hand", "left/right and forward/back over the bed (down = pull back)"], ["hold H", "up/down moves the hand's height instead"], ["E / Q", "both hands up / down"],
      ["pinch thumb + index", "grip"], ["make a fist", "lift the hand (clutch): re-centre, open to carry on"], ["swap · reach", "in the camera panel"]],
  };
  const mode = { keyboard: S.kbMode === "two" ? "keyboard + trackpad, two hands" : "keyboard + trackpad, one hand", gamepad: "gamepad", webcam: "webcam" }[S.src];
  return { mode, own: by[S.src], common };
}
