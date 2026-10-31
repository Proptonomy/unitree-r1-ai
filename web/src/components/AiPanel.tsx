// The AI chat, bottom left in the deck: one composer that sends a goal to the AI pilot (moves the robot: one look and
// a small step at a time) or asks the AI view what it sees (advice only, never moves the robot), and a short thread
// above it with the answers. Ids are a contract with vision-overlay.js and Maps.tsx, whose "Walk to" fills #pilotGoal
// and clicks #pilotGo, and with vision-overlay.js's Follow, which ends when #pilotGo or #pilotStop is clicked (it
// attaches to them once, so both stay mounted). The goal field is uncontrolled for that reason: Go reads what is in
// the field, however it got there.
import { ArrowUp, ChevronDown, Eye, Square } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { bridgeStore, serverNow } from "../lib/bridge";
import { errorStore, getJson, post } from "../lib/api";
import { aiStore, analyze, pilotLine, pilotStore, startPilot, stopPilot } from "../lib/pilot";
import { createStore, useStore } from "../lib/store";
import { uiStore } from "../lib/ui";
import type { Json } from "../lib/api";

/** The verdict of an analysis: someone within 1.5 m overrides a "go" suggestion. */
export function verdict(a: Json) {
  const act = a.suggested_action || "?";
  const close = a.nearest_person_m != null && a.nearest_person_m < 1.5;
  const hold = ["stop", "wait", "back_up"].includes(act) || close;
  const text = act.replace(/_/g, " ") + (close && !["stop", "wait", "back_up"].includes(act) ? " (person close!)" : "");
  return { hold, close, text };
}

// --- the thread: what was asked, and the answers. Lives for the page; Clear empties it.
type Msg =
  | { id: number; kind: "you"; text: string; tag?: string }
  | { id: number; kind: "pilot"; note?: { text: string; bad?: boolean }; final?: { st: Json } }
  | { id: number; kind: "look"; data: Json; auto?: boolean }
  | { id: number; kind: "answer"; text: string; meta?: string; pending?: boolean };
const chat = createStore({ msgs: [] as Msg[], lookPending: null as number | null });  // lookPending: the question waiting for its answer
let nextId = 1;
type DistOmit<T, K extends keyof T> = T extends unknown ? Omit<T, K> : never;
function push(m: DistOmit<Msg, "id">) {
  const msg = { ...m, id: nextId++ } as Msg;
  chat.set((c) => ({ msgs: [...c.msgs, msg].slice(-40) }));
  return msg.id;
}
/** a new run: the previous run's message keeps its last state instead of following the live one */
function freezePilot() {
  const st = pilotStore.get().st;
  chat.set((c) => ({ msgs: c.msgs.map((m) => (m.kind === "pilot" && !m.final ? { ...m, final: { st } } : m)) }));
}
// answers from the AI view: a look someone asked for gets its own message; auto looks update one message in place
let lastKey = "";
aiStore.subscribe(() => {
  const d = aiStore.get().data, r = d?.result;
  if (!r) return;
  const key = `${r.at}|${r.model}|${r.seconds}`;
  if (key === lastKey) return;
  const first = !lastKey;
  lastKey = key;
  const { lookPending, msgs } = chat.get();
  if (lookPending != null) {  // the answer goes right under its question, even if a pilot run started meanwhile
    const at = msgs.findIndex((m) => m.id === lookPending);
    const msg: Msg = { id: nextId++, kind: "look", data: d };
    chat.set({ lookPending: null, msgs: at < 0 ? [...msgs, msg] : [...msgs.slice(0, at + 1), msg, ...msgs.slice(at + 1)] });
    return;
  }
  if (first || !aiStore.get().auto) return;  // the last analysis from before this page loaded
  const last = msgs[msgs.length - 1];
  if (last?.kind === "look" && last.auto) chat.set({ msgs: [...msgs.slice(0, -1), { ...last, data: d }] });
  else push({ kind: "look", data: d, auto: true });
});

// What a command does is read from its words by the bridge (/api/chat): walk to, find (turn only), explore, a gesture
// or stop, with an optional "until <condition>". The placeholder cycles through examples so people see what works.
const ACTION_TAG: Record<string, string> = { walk: "Walk to", find: "Find", explore: "Explore", task: "Task" };
const SUGGESTIONS = [
  "Explore", "Walk to a human", "Find a door", "Wave", "Explore until you see a person", "How many people have you seen?",
  "Walk to the nearest chair", "High five", "Find the fridge", "Shake hands", "Walk to the window", "Find a person",
  "Where did you see the chair?", "Clap", "Look for a table", "Walk to the door until a person is in view", "What do you see?",
];
const gestureLabel = (n: string) => n.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
function useSuggestion(): string {
  const [i, setI] = useState(() => Math.floor(Math.random() * SUGGESTIONS.length));
  useEffect(() => {
    const t = setInterval(() => setI((j) => (j + 1 + Math.floor(Math.random() * (SUGGESTIONS.length - 1))) % SUGGESTIONS.length), 4000);
    return () => clearInterval(t);
  }, []);
  return SUGGESTIONS[i];
}
const pickSuggestions = (n: number) => [...SUGGESTIONS].sort(() => Math.random() - 0.5).slice(0, n);

/** A few tappable commands floating over the composer: a tap sends it straight to the AI, as if typed. A new
 *  handful after each send, and every 30 s. */
function Suggestions() {
  const [list, setList] = useState(() => pickSuggestions(4));
  const n = useStore(chat, (c) => c.msgs.length);
  useEffect(() => { setList(pickSuggestions(4)); }, [n]);
  useEffect(() => { const t = setInterval(() => setList(pickSuggestions(4)), 30000); return () => clearInterval(t); }, []);
  const send = (text: string) => {
    const field = document.getElementById("pilotGoal") as HTMLInputElement | null;
    if (!field) return;
    field.value = text;
    delete field.dataset.targetBox; delete field.dataset.mapTarget;
    document.getElementById("pilotGo")?.click();
  };
  return (
    <div className="suggest" role="group" aria-label="Suggestions">
      {list.map((t) => <button key={t} type="button" className="chip sug" onClick={() => send(t)}>{t}</button>)}
    </div>
  );
}
const ENGINES = [
  { value: "", label: "Auto", title: "The bridge picks: Fast when it has an OpenRouter key" },
  { value: "jev", label: "Fast", title: "Jev: about 0.5-1 s per look; can stop on a condition" },
  { value: "gemini", label: "Thinking", title: "Gemini: slower, richer reasoning" },
] as const;

function Prob({ label, v, tone }: { label: string; v: number; tone?: "bad" | "good" }) {
  const x = Math.max(0, Math.min(1, +v || 0));
  return <span title={`${label}: ${x.toFixed(2)}`} className={"prob" + (tone ? " " + tone : "")}>{label} {Math.round(x * 100)}%</span>;
}

function Steps({ st, live }: { st: Json; live: boolean }) {
  const [open, setOpen] = useState(false);
  const log = [...(st?.log || [])].reverse().slice(0, 12);
  if (!log.length) return live ? <ol id="pilotLog" hidden /> : null;
  return (
    <>
      <button type="button" className="disclose" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? "Hide steps" : `${st.log.length} step${st.log.length === 1 ? "" : "s"}`}<ChevronDown size={12} strokeWidth={2} aria-hidden />
      </button>
      {open ? (
        <ol id={live ? "pilotLog" : undefined} reversed className="steps">
          {log.map((e: Json, i: number) => {
            const p = e.probabilities;
            return (
              <li key={e.step + ":" + i} value={e.step}>
                {e.error ? <span className="bad">{e.error}</span> : (
                  <>
                    <b>{String(e.decision || "").replace(/_/g, " ")}</b>{e.summary ? ` · ${e.summary}` : ""}
                    {p && (
                      <span className="probs">
                        {p.person_close != null && <Prob label="person" v={p.person_close} tone={p.person_close >= 0.5 ? "bad" : undefined} />}
                        {/* Jev only: an animal within 1.5 m, or something low within 1 m ahead; the pilot waits at these */}
                        {p.animal_close != null && <Prob label="animal" v={p.animal_close} tone={p.animal_close >= 0.5 ? "bad" : undefined} />}
                        {p.low_close != null && <Prob label="low" v={p.low_close} tone={p.low_close >= 0.4 ? "bad" : undefined} />}
                        {p.path_clear != null && <Prob label="path" v={p.path_clear} tone={p.path_clear >= 0.5 ? "good" : undefined} />}
                        {p.stop_when != null && <Prob label="stop" v={p.stop_when} tone={p.stop_when >= 0.6 ? "good" : undefined} />}
                      </span>
                    )}
                  </>
                )}
              </li>
            );
          })}
        </ol>
      ) : null}
    </>
  );
}

/** One pilot run: live while it is the newest run, frozen at its last state once another starts. */
function PilotMsg({ m }: { m: Extract<Msg, { kind: "pilot" }> }) {
  const liveSt = useStore(pilotStore, (p) => p.st);
  useStore(bridgeStore, (b) => b.state);  // re-render with each state poll while running: elapsed seconds
  const live = !m.final, st = live ? liveSt : m.final!.st;
  const line = m.note && live ? null : pilotLine(st);
  const result = m.note ? (m.note.bad ? "bad" : "muted") : line?.result;
  const phase = line?.phase, slow = !!line?.slow;
  let text = m.note?.text || "";
  if (!m.note && st) {
    if (st.running) {
      const t = st.phase_since ? Math.max(0, serverNow() - st.phase_since) : null;
      const what = phase === "looking" ? `Looking…${t != null ? ` ${t.toFixed(1)} s` : ""}` : phase === "moving" ? "Moving"
        : phase === "waiting" ? "Waiting" + (() => { const d = (st.log || []).filter((x: Json) => x.decision).pop(); return d ? ` (${String(d.decision).replace(/_/g, " ")})` : ""; })()
        : "Starting…";
      text = `${what} · step ${st.step}` + (st.stop_when ? ` · until “${st.stop_when}”` : "");
    } else if (st.result) text = String(st.result).charAt(0).toUpperCase() + String(st.result).slice(1) + ` · ${st.step} step${st.step === 1 ? "" : "s"}`;
  }
  if (!text) text = "Starting…";
  return (
    <div className="msg ai">
      <div id={live ? "pilotStatus" : undefined} role={live ? "status" : undefined} data-result={result} data-phase={phase} className={"line" + (result ? " r-" + result : "")}>
        <span className={"dot" + (phase ? " p-" + phase : "") + (slow ? " slow" : "")} aria-hidden />
        <span>{text}</span>
      </div>
      {st && !m.note ? <Steps st={st} live={live} /> : live ? <ol id="pilotLog" hidden /> : null}
    </div>
  );
}

function LookMsg({ m, latest }: { m: Extract<Msg, { kind: "look" }>; latest: boolean }) {
  const r = m.data.result, a = r.analysis, v = verdict(a);
  const [open, setOpen] = useState(false);
  return (
    <div className="msg ai" id={latest ? "aiResult" : undefined}>
      {m.auto ? <div className="meta">Looking every 5 s</div> : null}
      <p className="summary">{a.summary}</p>
      <div className="facts">
        <span id={latest ? "aiBadge" : undefined} className={"verdict " + (v.hold ? "hold" : "go")}>{v.text}</span>
        <span className={v.close ? "bad" : ""}>{`${a.people_count} ${a.people_count === 1 ? "person" : "people"}` + (a.nearest_person_m != null ? `, nearest ~${a.nearest_person_m} m` : "")}</span>
        <span>{`clear ahead ~${a.path_ahead_clear_m} m`}</span>
      </div>
      {a.hazards?.length > 0 && <ul className="hazards">{a.hazards.map((h: string, i: number) => <li key={i}>{h}</li>)}</ul>}
      <button type="button" className="disclose" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? "Less" : "Why"}<ChevronDown size={12} strokeWidth={2} aria-hidden />
      </button>
      {open ? (
        <div className="details">
          <p>{a.reason}</p>
          {a.obstacles?.length > 0 && <ul>{a.obstacles.map((o: string, i: number) => <li key={i}>{o}</li>)}</ul>}
          <div className="meta">{`${r.model} · ${r.seconds} s · ${r.at} · advice only, nothing here moves the robot`}</div>
        </div>
      ) : null}
    </div>
  );
}

/** The answer to a question in the chat; a run that is going keeps going. */
function AnswerMsg({ m }: { m: Extract<Msg, { kind: "answer" }> }) {
  if (m.pending && !m.text) return <div className="msg ai"><div className="line thinking"><span className="dot p-looking" aria-hidden /><span>Thinking…</span></div></div>;
  return (  // a task shows its plan while it runs (pending), with the current step underneath
    <div className="msg ai answer">
      <p className="summary">{m.text}</p>
      {m.meta ? <div className={"meta" + (m.pending ? " line thinking" : "")}>{m.pending ? <span className="dot p-looking" aria-hidden /> : null}{m.meta}</div> : null}
    </div>
  );
}

/** "Looking…" while the AI view works on a frame, timed from the press (or from the server for someone else's). */
function Looking() {
  const busy = useStore(aiStore, (a) => a.busy), t0 = useStore(aiStore, (a) => a.t0);
  const server = useStore(bridgeStore, (b) => b.activity.find((x) => x.what === "AI view"));
  const [, tickle] = useState(0);
  useEffect(() => { if (!busy && !server) return; const t = setInterval(() => tickle((n) => n + 1), 100); return () => clearInterval(t); }, [busy, server]);
  const t = busy ? (performance.now() - t0) / 1000 : server ? Math.max(0, serverNow() - server.since) : null;
  if (t == null) return null;
  return <div className="msg ai"><div className={"line thinking" + (t >= 5 ? " slow" : "")}><span className="dot p-looking" aria-hidden /><span>{(t >= 10 ? "Slow response… " : "Looking… ") + t.toFixed(1) + " s"}</span></div></div>;
}

function Thread() {
  const msgs = useStore(chat, (c) => c.msgs);
  const status = useStore(aiStore, (a) => a.status), statusBad = useStore(aiStore, (a) => a.statusBad);
  const busy = useStore(aiStore, (a) => a.busy);
  const pilotSt = useStore(pilotStore, (p) => p.st);
  const box = useRef<HTMLDivElement>(null);
  // a run that started elsewhere (another tab, the MCP server) shows up as a message of its own
  const orphan = pilotSt?.running && !msgs.some((m) => m.kind === "pilot" && !m.final);
  useLayoutEffect(() => { const el = box.current; if (el) el.scrollTop = el.scrollHeight; });
  const lastLook = [...msgs].reverse().find((m) => m.kind === "look")?.id;
  const empty = !msgs.length && !orphan && !busy && !status;
  return (
    <div className="thread" ref={box} hidden={empty} aria-live="polite">
      {msgs.map((m) => m.kind === "you"
        ? <div key={m.id} className="msg you">{m.tag ? <span className="tag">{m.tag}</span> : null}{m.text}</div>
        : m.kind === "pilot" ? <PilotMsg key={m.id} m={m} />
        : m.kind === "answer" ? <AnswerMsg key={m.id} m={m} />
        : <LookMsg key={m.id} m={m} latest={m.id === lastLook} />)}
      {orphan ? <PilotMsg m={{ id: 0, kind: "pilot" }} /> : null}
      <Looking />
      <div id="aiStatus" role="status" hidden={!status || busy} className={"msg ai line" + (statusBad ? " r-bad" : " r-muted")}>{status}</div>
    </div>
  );
}

function Options() {
  const engine = useStore(uiStore, (u) => u.engine), auto = useStore(aiStore, (a) => a.auto);
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => { if (!root.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    addEventListener("pointerdown", away); addEventListener("keydown", esc);
    return () => { removeEventListener("pointerdown", away); removeEventListener("keydown", esc); };
  }, [open]);
  return (
    <div className="opts" ref={root}>
      <button type="button" className="chip" id="engineMenu" aria-expanded={open} aria-haspopup="menu" title="Pilot engine and automatic looks" onClick={() => setOpen(!open)}>
        {ENGINES.find((e) => e.value === engine)?.label || "Auto"}{auto ? " · auto look" : ""}<ChevronDown size={12} strokeWidth={2} aria-hidden />
      </button>
      {open ? (
        <div className="menu glass" role="menu">
          <div className="mh">Pilot engine</div>
          {ENGINES.map((e) => (
            <button key={e.value} type="button" role="menuitemradio" aria-checked={engine === e.value} data-engine={e.value} title={e.title}
              onClick={() => uiStore.set({ engine: e.value })}>
              <span className="ck" aria-hidden>{engine === e.value ? "✓" : ""}</span>{e.label}<span className="sub">{e.title.split(":")[1]?.trim() || e.title}</span>
            </button>
          ))}
          <div className="sep" />
          <label className="row"><input type="checkbox" id="autoAi" checked={auto} onChange={(e) => aiStore.set({ auto: e.target.checked })} />Look every 5 s<span className="sub">advice only</span></label>
        </div>
      ) : null}
    </div>
  );
}

function Composer() {
  const running = useStore(pilotStore, (p) => !!p.st?.running), starting = useStore(pilotStore, (p) => p.starting);
  const goalRef = useRef<HTMLInputElement>(null);
  const [hasText, setHasText] = useState(false);
  const hasMsgs = useStore(chat, (c) => c.msgs.length > 0);
  const suggestion = useSuggestion();
  const go = async () => {
    const eng = uiStore.get().engine;
    const field = goalRef.current!;
    const rawGoal = (field.value || "").trim();
    if (!rawGoal) { field.focus(); return; }
    const body: Json = { goal: rawGoal };  // walk is the default, so old bridges get the old request
    if (eng) body.engine = eng;  // empty: the bridge picks
    let skipped = "";
    const rawBox = field.dataset.targetBox;
    if (rawBox) {
      try {
        const tb = JSON.parse(rawBox);
        body.target_box = tb;
        if (typeof tb.bearing_deg === "number") body.scan = tb.bearing_deg >= 0 ? "left" : "right";
      } catch { /* ignore */ }
      delete field.dataset.targetBox;
    }
    let mapBad = false;
    const rawMap = field.dataset.mapTarget;
    if (rawMap) {
      try { body.map_target = JSON.parse(rawMap); body.mode = "walk"; body.max_forward_m = 25; body.max_steps = 60; } catch { mapBad = true; }
      delete field.dataset.mapTarget;
    }
    field.value = ""; setHasText(false);
    const you = push({ kind: "you", text: rawGoal, tag: rawBox || rawMap ? "Walk to" : undefined });
    // typed text (not a map pick or a clicked object) may be a question: answer it and let a run carry on.
    // A command takes over: it stops a run that is going and starts the new one, or does the gesture.
    if (!rawBox && !rawMap) {
      const wait = push({ kind: "answer", text: "", pending: true });
      const set = (fn: (x: Msg) => Msg | null) => chat.set((c) => ({ msgs: c.msgs.flatMap((x) => { const y = x.id === wait || x.id === you ? fn(x) : x; return y ? [y] : []; }) }));
      const r = await post("/api/chat", { text: rawGoal }, 20000);
      errorStore.set({ text: "" });  // an older bridge without the chat: a 404 here just means "treat it as a command"
      if (r?.kind === "question") {
        set((x) => (x.id === you ? x : { ...x, pending: false, text: String(r.answer || "No answer."), meta: r.model ? `${r.model} · ${r.seconds} s` : undefined } as Msg));
        return;
      }
      const action = String(r?.action || "walk"), until = String(r?.until || "");
      if (action === "stop") { set((x) => (x.id === you ? x : null)); stopPilot(); return; }
      if (action === "gesture" && r?.gesture) {
        const name = String(r.gesture), label = gestureLabel(name);
        set((x) => (x.id === you ? { ...x, tag: label } as Msg : x));
        if (pilotStore.get().st?.running) await post("/api/stop");
        const g = await post("/api/gesture", { name }, 12000);
        const failed = !g || g.code == null;
        set((x) => (x.id === you ? x : { ...x, pending: false, text: failed ? `${label}: ${errorStore.get().text || "no answer from the bridge"}` : g.confirmed ? `${label}: done.` : `${label}: sent.` } as Msg));
        return;
      }
      if (action === "task" && Array.isArray(r?.steps)) {
        // a chain of skills (find, walk, reach, press, check, ...): the bridge runs it; this message follows it
        const plan = String(r.summary || "");
        const show = (text: string, meta?: string, pending = true) =>
          set((x) => (x.id === you ? { ...x, tag: "Task" } as Msg : { ...x, pending, text, meta } as Msg));
        if (pilotStore.get().st?.running) await post("/api/stop");
        show(plan, "starting…");
        const t = await post("/api/task", { steps: r.steps, text: rawGoal }, 8000);
        if (!t) { show(`${plan}\n${errorStore.get().text || "the bridge didn't start the task"}`, undefined, false); return; }
        for (;;) {
          await new Promise((res) => setTimeout(res, 700));
          const st = await getJson("/api/task").catch(() => null);  // a slow bridge times out: keep polling
          if (!st) continue;
          const last = (st.log || []).slice(-1)[0];
          const line = last ? `${last.step}/${st.plan.length} ${last.what}: ${last.ok ? "ok" : "no"}${last.detail ? " · " + last.detail : ""}` : "working…";
          if (!st.running) { show(`${plan}\n${st.ok ? "Done ✓" : "Failed: " + st.result}`, line, false); return; }
          show(plan, `step ${st.step}/${st.plan.length} · ${line}`);
        }
      }
      set((x) => (x.id === you ? { ...x, tag: ACTION_TAG[action] || "Walk to", text: rawGoal } as Msg : null));
      if (action === "find") body.mode = "find";
      if (action === "explore") { body.mode = "roam"; body.max_forward_m = 30; body.max_steps = 80; }
      body.goal = String(r?.goal || "").trim() || (action === "explore" ? "walk around" : rawGoal);
      if (until && eng !== "gemini") body.stop_when = until;
      else if (until) skipped = `“until ${until}” needs the Fast engine, so this run doesn't stop on it.`;
    }
    if (pilotStore.get().st?.running) body.replace = true;
    freezePilot();
    const id = push({ kind: "pilot" });
    const note = (n: { text: string; bad?: boolean }) => chat.set((c) => ({ msgs: c.msgs.map((x) => (x.id === id ? { ...x, note: n } : x)) }));
    if (mapBad) { note({ text: "Select the map object again.", bad: true }); return; }
    let err = await startPilot(body);
    if (err && body.stop_when && /stop_when/.test(err)) {  // Auto picked the Thinking engine: run without the condition
      skipped = `“until ${body.stop_when}” needs the Fast engine, so this run doesn't stop on it.`;
      delete body.stop_when;
      err = await startPilot(body);
    }
    if (err) note({ text: err, bad: true });
    else if (skipped) note({ text: skipped });
  };
  const look = () => {
    if (aiStore.get().busy) return;
    chat.set({ lookPending: push({ kind: "you", text: "What do you see?" }) });
    analyze("manual");
  };
  return (
    <div className="composer">
      <input ref={goalRef} id="pilotGoal" type="text" maxLength={200} aria-label="Tell R1 what to do, or ask something" enterKeyHint="go" autoComplete="off"
        placeholder={running ? `A new command replaces this run, e.g. “${suggestion}”` : `e.g. “${suggestion}”`}
        onKeyDown={(e) => { if (e.key === "Enter") document.getElementById("pilotGo")?.click(); }}
        onInput={() => { const f = goalRef.current!; setHasText(!!f.value.trim()); delete f.dataset.targetBox; delete f.dataset.mapTarget; }} />
      <div className="bar">
        {hasMsgs ? <button type="button" className="chip ghost" id="chatClear" onClick={() => chat.set({ msgs: [] })} title="Clear the conversation">Clear</button> : null}
        <Options />
        <button type="button" id="analyze" className="round ghost" onClick={look} aria-label="What do you see?" title="What do you see? Advice only, nothing moves">
          <Eye size={17} strokeWidth={1.75} aria-hidden />
        </button>
        <button type="button" id="pilotGo" className="round send" hidden={running && !hasText} disabled={starting} data-ready={hasText || undefined}
          aria-label="Send" title="Send (Enter)" onClick={go}>
          <ArrowUp size={18} strokeWidth={2.25} aria-hidden />
        </button>
        <button type="button" id="pilotStop" className="round send" hidden={!running || hasText} aria-label="Stop the pilot" title="Stop the pilot"
          onClick={() => stopPilot()}>
          <Square size={13} strokeWidth={0} fill="currentColor" aria-hidden />
        </button>
      </div>
    </div>
  );
}

export function AiPanel() {
  const available = useStore(aiStore, (a) => a.available);
  const data = useStore(aiStore, (a) => a.data);
  const v = data?.result ? verdict(data.result.analysis) : null;
  return (
    <div id="chatDock">
      <section id="aiPanel" aria-label="AI pilot and view" hidden={!available} className={v?.close ? "danger" : ""}>
        <Thread />
        <Suggestions />
        <Composer />
      </section>
    </div>
  );
}
