// The AI view (advice only), the AI pilot (moves the robot) and sequences: their bridge calls and polls,
// as in the earlier plain-HTML viewer. Nothing here starts on its own; each run starts from a button a person pressed.
import { errorStore, getJson, headers, post, q } from "./api";
import type { Json } from "./api";
import { bridgeStore, serverNow } from "./bridge";
import { stopAll } from "./drive";
import { createStore } from "./store";

// --- AI pilot
export const pilotStore = createStore({ st: null as Json, pill: "" as string, maxStep: null as number | null, starting: false });
const eng = (st: Json) => (st.engine === "jev" ? "fast" : st.engine === "gemini" ? "thinking" : "");
function pillText(st: Json) {
  if (!st || !st.running) return "";
  const ph = st.phase || "", e = eng(st);
  return `AI pilot · ${st.mode === "find" ? "find · " : ""}step ${st.step}` + (ph ? ` · ${ph}` : "") + (e ? ` · ${e}` : "");
}
export function showPilot(st: Json) { pilotStore.set({ st, pill: pillText(st) }); }

/** The live line: step, phase (looking with elapsed seconds, moving, waiting and why), engine; or the outcome. */
export function pilotLine(st: Json): { text: string; phase?: string; slow?: boolean; result?: string } {
  if (!st) return { text: "" };
  const label = st.mode === "find" ? "Find" : "Walk to", e = eng(st);
  if (st.running) {
    const ph = st.phase || "", t = st.phase_since ? Math.max(0, serverNow() - st.phase_since) : null;
    let what = "";
    if (ph === "looking") what = "looking…" + (t != null ? ` ${t.toFixed(1)} s` : "") + (t != null && t >= 10 ? " · slow response" : "");
    else if (ph === "moving") what = "moving";
    else if (ph === "waiting") { const last = (st.log || []).filter((x: Json) => x.decision).pop(); what = "waiting" + (last ? ` (${String(last.decision).replace(/_/g, " ")})` : ""); }
    else if (ph === "starting") what = "starting…";
    const until = st.stop_when ? ` · until "${st.stop_when.length > 32 ? st.stop_when.slice(0, 31) + "…" : st.stop_when}"` : "";
    return { text: `${label} "${st.goal}" · step ${st.step}` + (what ? ` · ${what}` : "") + until + (e ? ` · ${e}` : ""), phase: ph || undefined, slow: ph === "looking" && t != null && t >= 5 };
  }
  if (st.result) return { text: `${label} "${st.goal}" · ${st.result}`, result: resultKind(st.result) };
  return { text: "" };
}
/** how a finished run went: reached/found/condition met, gave up, stopped by hand, or failed */
export function resultKind(r: string) {
  if (/^(goal reached|found|stop condition met|too close to step further)/.test(r)) return "ok";
  if (/^stopped$/.test(r)) return "muted";
  if (/^(not found|step budget|forward budget)/.test(r)) return "warn";
  return "bad";
}
let pilotTimer = 0;
export async function pilotPoll() {
  clearTimeout(pilotTimer);
  try {
    const st = await (await fetch(q("/api/pilot"), { signal: AbortSignal.timeout(3000) })).json();
    showPilot(st);
    if (st.running) pilotTimer = window.setTimeout(pilotPoll, 700);
  } catch { pilotTimer = window.setTimeout(pilotPoll, 1500); }
}
// the bridge's state poll keeps the elapsed time and the status-bar chip current while a run is going
bridgeStore.subscribe(() => { const st = pilotStore.get().st; if (st && st.running) pilotStore.set({ pill: pillText(st) }); });

export async function startPilot(body: Json): Promise<string | null> {
  if (pilotStore.get().starting) return "The pilot is already starting.";
  pilotStore.set({ starting: true });
  try {
    const d = await post("/api/pilot", body, body.replace ? 8000 : 3000);  // replacing waits for the running run to stop
    if (d && d.running) { pilotPoll(); return null; }
    return d?.detail ? String(d.detail) : errorStore.get().text || "Could not start the pilot.";
  } finally { pilotStore.set({ starting: false }); }
}
export function stopPilot() { stopAll(); setTimeout(pilotPoll, 300); }
export function initPilot() {
  getJson("/api/pilot").then((st) => {
    if (!st) return;
    if (st.max_step_m) pilotStore.set({ maxStep: st.max_step_m });  // 1.5 m on the sim, 0.8 m on a real robot unless --pilot-max-step
    showPilot(st);
    if (st.running) pilotPoll();
  }).catch(() => {});
}

// --- sequences
export const seqStore = createStore({ st: null as Json, saved: {} as Record<string, Json>, note: "" as string, bad: false });
let seqTimer = 0;
export async function seqPoll() {
  clearTimeout(seqTimer);
  try {
    const st = await (await fetch(q("/api/sequence"), { signal: AbortSignal.timeout(2000) })).json();
    seqStore.set({ st, note: "", bad: !!(st.error && st.error !== "stopped") });
    if (st.running) seqTimer = window.setTimeout(seqPoll, 400);
  } catch { seqTimer = window.setTimeout(seqPoll, 1000); }
}
export function seqStatusText(st: Json) {
  if (!st) return "";
  if (st.running) return `step ${st.step}/${st.total}: ${JSON.stringify(st.current)}`;
  if (st.error) return st.error;
  if (st.done) return `done (${st.total} steps)`;
  return "";
}
export async function runSequence(text: string) {
  let steps;
  try { steps = JSON.parse(text); } catch (e) { seqStore.set({ st: null, note: "not valid JSON: " + (e as Error).message, bad: true }); return; }
  const d = await post("/api/sequence", { steps });
  if (d && d.running) seqPoll();
  else if (d && d.detail) seqStore.set({ st: null, note: String(d.detail), bad: true });
}
export function stopSequence() { stopAll(); setTimeout(seqPoll, 300); }
export function initSequences() {
  getJson("/api/sequences").then((d) => { if (d) seqStore.set({ saved: d }); }).catch(() => {});
}

// --- AI view: advice from a vision model about the current frame; it never moves the robot
export const aiStore = createStore({ available: false, data: null as Json, busy: false, t0: 0, status: "" as string, statusBad: false, auto: false });
export async function analyze(mode: "manual" | "auto") {
  if (aiStore.get().busy) return;
  aiStore.set({ busy: true, t0: performance.now(), status: "", statusBad: false });
  try {
    const r = await fetch(q("/api/analyze?mode=" + mode), { method: "POST", headers, signal: AbortSignal.timeout(30000) });
    const d = await r.json();
    if (!r.ok) { aiStore.set({ status: d.detail || r.statusText, statusBad: false }); return; }
    showAnalysis(d);
  } catch (e) { aiStore.set({ status: String(e), statusBad: false }); }
  finally { aiStore.set({ busy: false }); }
}
function showAnalysis(d: Json) {
  if (d.error) aiStore.set({ status: d.error, statusBad: true });
  else aiStore.set({ status: "", statusBad: false });
  if (d.result) aiStore.set({ data: d });
}
export function initAi() {
  // the chat shows once the bridge answers; retried, so a page opened while the bridge was down or restarting gets it too
  const check = () => {
    if (aiStore.get().available) return;
    getJson("/api/analysis").then((d) => { if (d) { aiStore.set({ available: true }); showAnalysis(d); } }).catch(() => {});
  };
  check();
  setInterval(check, 3000);
  setInterval(() => { if (aiStore.get().auto && !document.hidden) analyze("auto"); }, 5000);
}
