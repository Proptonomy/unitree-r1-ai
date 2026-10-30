// The AI card: the AI view (advice only, never moves the robot) and, set apart below it, the AI pilot (moves the
// robot: one look and a small step at a time). Ids are a contract with vision-overlay.js, whose "Walk to" fills
// #pilotGoal and clicks #pilotGo, and whose Follow ends when #pilotGo or #pilotStop is clicked. The goal fields are
// uncontrolled for that reason: Go reads what is in the field, however it got there.
import { useEffect, useRef, useState } from "react";
import { bridgeStore, serverNow } from "../lib/bridge";
import { aiStore, analyze, pilotLine, pilotStore, startPilot, stopPilot } from "../lib/pilot";
import { useStore } from "../lib/store";
import { uiStore } from "../lib/ui";
import { Button, Card, SegmentedControl } from "../ui";
import type { Json } from "../lib/api";

function AnalyzeButton() {
  const busy = useStore(aiStore, (a) => a.busy);
  const t0 = useStore(aiStore, (a) => a.t0);
  const server = useStore(bridgeStore, (b) => b.activity.find((x) => x.what === "AI view"));
  const [, tickle] = useState(0);
  useEffect(() => { if (!busy) return; const t = setInterval(() => tickle((n) => n + 1), 100); return () => clearInterval(t); }, [busy]);
  const t = busy ? (performance.now() - t0) / 1000 : server ? Math.max(0, serverNow() - server.since) : null;
  if (t == null) return <Button id="analyze" onClick={() => analyze("manual")}>Analyze now</Button>;
  return (
    <Button id="analyze" className={"busy" + (t >= 5 ? " warn" : "")} aria-busy="true" onClick={() => analyze("manual")} style={{ minWidth: 136, position: "relative", overflow: "hidden" }}>
      {(t >= 10 ? "Slow response… " : "Analyzing… ") + t.toFixed(1) + " s"}<i className={"shim" + (t >= 5 ? " warn" : "")} />
    </Button>
  );
}

function Fact({ text, tone }: { text: string; tone?: "go" | "hold" | "bad" }) {
  const cls = tone === "go" ? "bg-success text-success-foreground" : tone === "hold" ? "bg-danger text-danger-foreground" : tone === "bad" ? "bg-danger-50 text-danger-700 ring-1 ring-danger-300" : "bg-white/6 text-foreground ring-1 ring-white/10";
  return <span className={"inline-flex h-6 items-center rounded-lg px-2 text-xs font-semibold " + cls}>{text}</span>;
}

/** The verdict of an analysis: someone within 1.5 m overrides a "go" suggestion. */
export function verdict(a: Json) {
  const act = a.suggested_action || "?";
  const close = a.nearest_person_m != null && a.nearest_person_m < 1.5;
  const hold = ["stop", "wait", "back_up"].includes(act) || close;
  const text = act.replace(/_/g, " ") + (close && !["stop", "wait", "back_up"].includes(act) ? " (person close!)" : "");
  return { hold, close, text };
}

function Analysis() {
  const d = useStore(aiStore, (a) => a.data);
  const r = d?.result;
  if (!r) return <p className="m-0 text-xs text-default-500">No analysis yet.</p>;
  const a = r.analysis, v = verdict(a);
  return (
    <div className="grid gap-3">
      <div className="text-[15px] leading-snug font-medium text-pretty">{a.summary}</div>
      <div className="flex flex-wrap gap-2">
        <Fact text={`${a.people_count} people` + (a.nearest_person_m != null ? `, nearest ~${a.nearest_person_m} m` : "")} tone={v.close ? "bad" : undefined} />
        <Fact text={`clear ahead ~${a.path_ahead_clear_m} m`} />
      </div>
      <div className="text-default-500">{a.reason}</div>
      {a.hazards?.length > 0 && <ul className="m-0 grid gap-0.5 pl-4">{a.hazards.map((h: string, i: number) => <li key={i} className="font-semibold text-danger">{h}</li>)}</ul>}
      {a.obstacles?.length > 0 && <ul className="m-0 grid gap-0.5 pl-4 text-default-500">{a.obstacles.map((o: string, i: number) => <li key={i}>{o}</li>)}</ul>}
      <div className="text-xs text-default-400">{`${r.model} · ${r.seconds} s · ${r.at}`}</div>
    </div>
  );
}

function Prob({ label, v, tone }: { label: string; v: number; tone?: "bad" | "good" }) {
  const x = Math.max(0, Math.min(1, +v || 0));
  return (
    <span title={`${label}: ${x.toFixed(2)}`} className={"inline-flex h-5 items-center gap-1 rounded-sm px-1.5 text-[11px] font-semibold " + (tone === "bad" ? "bg-danger-50 text-danger-700" : "bg-white/6 text-default-500")}>
      {label}
      <i className="block h-[3px] w-[18px] overflow-hidden rounded-sm bg-white/15"><b className={"block h-full " + (tone === "bad" ? "bg-danger" : tone === "good" ? "bg-success-700" : "bg-default-500")} style={{ width: Math.round(x * 100) + "%" }} /></i>
      {Math.round(x * 100) + "%"}
    </span>
  );
}

function PilotLog() {
  const st = useStore(pilotStore, (p) => p.st);
  const log = [...(st?.log || [])].reverse().slice(0, 12);
  if (!log.length) return <ol id="pilotLog" hidden />;
  return (
    <ol id="pilotLog" reversed className="mt-2 mb-0 grid max-h-[10em] gap-1 overflow-auto pl-6 text-xs text-default-500">
      {log.map((e: Json, i: number) => {
        const p = e.probabilities;
        return (
          <li key={e.step + ":" + i} value={e.step}>
            {e.error ? <span className="font-semibold text-danger">{e.error}</span> : (
              <>
                <span className="font-semibold text-foreground">{String(e.decision || "").replace(/_/g, " ")}</span>
                {` · ${e.summary || ""}` + (e.goal ? ` (goal: ${e.goal})` : "")}
                {p && (
                  <span className="ml-1.5 inline-flex flex-wrap gap-1 align-[1px]">
                    {p.person_close != null && <Prob label="person" v={p.person_close} tone={p.person_close >= 0.5 ? "bad" : undefined} />}
                    {/* Jev only: an animal within 1.5 m, or something low within 1 m ahead; the pilot waits at these */}
                    {p.animal_close != null && <Prob label="animal ≤1.5 m" v={p.animal_close} tone={p.animal_close >= 0.5 ? "bad" : undefined} />}
                    {p.low_close != null && <Prob label="low/dog ≤1 m" v={p.low_close} tone={p.low_close >= 0.4 ? "bad" : undefined} />}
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
  );
}

const RESULT_CLS: Record<string, string> = {
  ok: "bg-success-50 text-success-700 ring-1 ring-success", warn: "bg-warning-50 text-warning-700 ring-1 ring-warning",
  bad: "bg-danger-50 text-danger-700 ring-1 ring-danger-300", muted: "bg-white/6 text-default-500",
};
const PHASE_DOT: Record<string, string> = { looking: "bg-[var(--accent)] phase-looking", moving: "bg-success-700", waiting: "bg-warning", starting: "bg-default-400" };

function PilotStatus({ note }: { note: { text: string; bad?: boolean } | null }) {
  const st = useStore(pilotStore, (p) => p.st);
  useStore(bridgeStore, (b) => b.state);  // re-render with each state poll while running: elapsed seconds
  const line = note || pilotLine(st);
  if (!line.text) return <div id="pilotStatus" role="status" hidden />;
  const result = "result" in line ? line.result : note?.bad ? "bad" : undefined;
  const phase = "phase" in line ? line.phase : undefined, slow = "slow" in line && line.slow;
  return (
    <div id="pilotStatus" role="status" data-result={result} data-phase={phase}
      className={"mt-2 text-xs [overflow-wrap:anywhere] " + (result ? "rounded-xl px-3 py-2 font-semibold " + RESULT_CLS[result] : slow ? "text-warning" : "text-default-500")}>
      {phase && <span className={"mr-2 inline-block size-[7px] rounded-full align-[1px] " + (slow ? "bg-warning" : PHASE_DOT[phase] || "bg-default-400")} />}
      {line.text}
    </div>
  );
}

const WALK_HINT = "This one moves the robot: one look and a small step at a time, never closer than 1.5 m to people. STOP ends it.";
const FIND_HINT = "This one turns the robot on the spot until the target is straight ahead, and gives up after one full turn. It never steps forward. STOP ends it.";
const ROAM_HINT = "Plans 5-10 seconds ahead on the incoming depth map and walks around rooms and corridors without crashing into objects. STOP ends it.";

function Pilot() {
  const engine = useStore(uiStore, (u) => u.engine);
  const mode = useStore(uiStore, (u) => u.pilotMode);
  const maxStep = useStore(pilotStore, (p) => p.maxStep);
  const goalRef = useRef<HTMLInputElement>(null), whenRef = useRef<HTMLInputElement>(null);
  const [note, setNote] = useState<{ text: string; bad?: boolean } | null>(null);
  const gem = engine === "gemini";
  useEffect(() => pilotStore.subscribe(() => setNote(null)), []);  // a new state of the pilot replaces a note
  const go = async () => {
    const rawGoal = (goalRef.current?.value || "").trim();
    const goal = rawGoal || (mode === "roam" ? "walk around" : "");
    if (!goal) { setNote({ text: "type a goal first" }); return; }
    setNote(null);
    const body: Json = { goal };
    if (engine) body.engine = engine;  // empty: the bridge picks
    if (mode === "find") body.mode = "find";  // walk is the default, so old bridges get the old request
    if (mode === "roam") { body.mode = "roam"; body.max_forward_m = 30; body.max_steps = 80; }
    const until = (whenRef.current?.value || "").trim();
    if (until && !gem) body.stop_when = until;
    const rawBox = goalRef.current?.dataset.targetBox;
    if (rawBox) {
      try {
        const tb = JSON.parse(rawBox);
        body.target_box = tb;
        if (typeof tb.bearing_deg === "number") body.scan = tb.bearing_deg >= 0 ? "left" : "right";
      } catch { /* ignore */ }
      delete goalRef.current!.dataset.targetBox;
    }
    const rawMap = goalRef.current?.dataset.mapTarget;
    if (rawMap) {
      try { body.map_target = JSON.parse(rawMap); body.mode = "walk"; body.max_forward_m = 25; body.max_steps = 60; }
      catch { setNote({ text: "Select the map object again.", bad: true }); return; }
      delete goalRef.current!.dataset.mapTarget;
    }
    const err = await startPilot(body);
    if (err) setNote({ text: err, bad: true });
  };
  const onEnter = (e: React.KeyboardEvent) => {
    if (e.key === "Enter") document.getElementById("pilotGo")?.click();
  };
  const hint = mode === "find" ? FIND_HINT : mode === "roam" ? ROAM_HINT : maxStep ? WALK_HINT.replace("a small step", "a step of at most " + maxStep + " m") : WALK_HINT;
  return (
    <div className="mt-4 border-t border-white/10 pt-3">
      <div className="cardhead">
        <h3 className="eyebrow m-0 !text-warning">AI pilot</h3>
        <span className="grow" />
        <SegmentedControl label="Pilot engine" value={engine} onChange={(v) => uiStore.set({ engine: v })} options={[
          { value: "", label: "Auto", title: "The bridge picks: Fast when it has an OpenRouter key", attrs: { "data-engine": "" } },
          { value: "jev", label: "Fast", title: "Jev: about 0.5-1 s per look", attrs: { "data-engine": "jev" } },
          { value: "gemini", label: "Thinking", title: "Gemini: slower, richer reasoning", attrs: { "data-engine": "gemini" } },
        ]} />
      </div>
      <div className="mt-2">
        <SegmentedControl label="Pilot mode" value={mode} onChange={(v) => uiStore.set({ pilotMode: v })} options={[
          { value: "walk", label: "Walk to", title: "Walk toward the target, a small step at a time", attrs: { "data-pmode": "walk" } },
          { value: "find", label: "Find", title: "Only turn on the spot until the target is straight ahead", attrs: { "data-pmode": "find" } },
          { value: "roam", label: "Walk around", title: "Plan 5-10s ahead from the depth map and walk around without hitting objects", attrs: { "data-pmode": "roam" } },
        ]} />
      </div>
      <div className="mt-2 flex gap-2">
        <input ref={goalRef} id="pilotGoal" className="field flex-1" type="text" maxLength={200} aria-label="Pilot goal" enterKeyHint="go"
          placeholder={mode === "find" ? "Find… e.g. a person" : mode === "roam" ? "Walk around (or type a goal)…" : "Walk to… e.g. obstacle 121 or glass door"} onKeyDown={onEnter}
          onInput={() => { if (goalRef.current) { delete goalRef.current.dataset.targetBox; delete goalRef.current.dataset.mapTarget; } }} />
        <Button id="pilotGo" variant="primary" onClick={go}>Go</Button>
        <Button id="pilotStop" onClick={() => { setNote(null); stopPilot(); }}>Stop</Button>
      </div>
      <div className="mt-2 flex">
        <input ref={whenRef} id="pilotStopWhen" className="field flex-1" type="text" maxLength={200} enterKeyHint="go" disabled={gem}
          aria-label="Stop when (optional yes/no condition)" onKeyDown={onEnter}
          placeholder={gem ? "Stop when… needs Fast or Auto (Jev)" : "Stop when… (optional) e.g. the person waves"}
          title={gem ? "Only the Fast engine (Jev) answers stop conditions" : "A yes/no condition Jev checks on every look; the run ends when it is true"} />
      </div>
      <PilotStatus note={note} />
      <PilotLog />
      <p className="hint" id="pilotHint">{hint}</p>
    </div>
  );
}

export function AiPanel() {
  const available = useStore(aiStore, (a) => a.available);
  const data = useStore(aiStore, (a) => a.data);
  const status = useStore(aiStore, (a) => a.status);
  const statusBad = useStore(aiStore, (a) => a.statusBad);
  const auto = useStore(aiStore, (a) => a.auto);
  const v = data?.result ? verdict(data.result.analysis) : null;
  return (
    <Card id="aiPanel" fold="ai" title="AI view" hidden={!available} className={v?.close ? "danger" : ""}
      head={v && <span id="aiBadge" className={"inline-flex h-5 items-center rounded-lg px-2 text-[11px] font-bold uppercase tracking-[0.06em] " + (v.hold ? "bg-danger text-danger-foreground" : "bg-success text-success-foreground")}>{v.text}</span>}>
      <div className="flex flex-wrap items-center gap-3">
        <AnalyzeButton />
        <label className="check"><input type="checkbox" id="autoAi" checked={auto} onChange={(e) => aiStore.set({ auto: e.target.checked })} /> Auto every 5 s</label>
      </div>
      <div id="aiStatus" role="status" hidden={!status} className={"mt-2 max-h-[6.5em] overflow-auto text-xs [overflow-wrap:anywhere] " + (statusBad ? "text-danger" : "text-default-500")}>{status}</div>
      <div id="aiResult" className="mt-3"><Analysis /></div>
      <p className="hint">Advice only. Nothing here moves the robot.</p>
      <Pilot />
    </Card>
  );
}
