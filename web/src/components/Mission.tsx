// Action points, top right: what the AI pilot or a sequence is working through, as a checklist that ticks itself
// from the bridge's own status (GET /api/pilot, GET /api/sequence; lib/pilot.ts polls both). The pilot's decisions
// are the done steps, its current phase the open one, its "until" condition the hint; a sequence shows step N of M
// with a progress bar. Shown while a run goes and for a little while after it ends; display only (STOP ends a run).
import { useEffect, useRef, useState } from "react";
import type { Json } from "../lib/api";
import { serverNow, bridgeStore } from "../lib/bridge";
import { pilotStore, resultKind, seqStore } from "../lib/pilot";
import { useStore } from "../lib/store";

const LINGER_MS = 20000;  // a finished run stays this long, so its outcome can be read

/** true while `running`, and for LINGER_MS after it turns false (not for a run that ended before the page loaded) */
function useLinger(running: boolean): boolean {
  const [until, setUntil] = useState(0);
  const was = useRef(running);
  useEffect(() => {
    if (was.current && !running) setUntil(Date.now() + LINGER_MS);
    was.current = running;
  }, [running]);
  useEffect(() => {
    if (!until) return;
    const t = setTimeout(() => setUntil(0), Math.max(0, until - Date.now()));
    return () => clearTimeout(t);
  }, [until]);
  return running || until > Date.now();
}

const words = (v: unknown) => String(v ?? "").replace(/_/g, " ");
const cap = (t: string) => t.charAt(0).toUpperCase() + t.slice(1);

function PilotPoints({ st }: { st: Json }) {
  useStore(bridgeStore, (b) => b.state);  // re-render with each state poll: the phase's elapsed time
  const log: Json[] = Array.isArray(st.log) ? st.log : [];
  const done = log.slice(st.running || st.result ? -3 : -4);
  const label = st.mode === "find" ? "Find" : st.mode === "roam" ? "Explore" : "Walk to";
  const t = st.running && st.phase_since ? Math.max(0, serverNow() - st.phase_since) : null;
  const phase = st.phase === "looking" ? `Looking${t != null ? ` · ${t.toFixed(1)} s` : ""}` : st.phase === "moving" ? "Moving"
    : st.phase === "waiting" ? "Waiting" : "Starting";
  const kind = st.result ? resultKind(String(st.result)) : "";
  return (
    <>
      <div className="mtitle" title={String(st.goal || "")}><span className="mtag">{label}</span>{String(st.goal || "")}</div>
      <ol className="points">
        {log.length > done.length ? <li className="more">{log.length - done.length} earlier step{log.length - done.length === 1 ? "" : "s"}</li> : null}
        {done.map((e, i) => (
          <li key={e.step + ":" + i} className={e.error ? "fail" : "done"}>
            <b>{e.error ? "✕" : "✓"}</b>
            <span>{e.error ? String(e.error) : cap(words(e.decision)) + (e.summary ? ` · ${e.summary}` : "")}</span>
          </li>
        ))}
        {st.running ? <li className={"cur" + (t != null && t >= 5 && st.phase === "looking" ? " slow" : "")}><b>{st.step}</b><span>{phase}</span></li>
          : st.result ? <li className={"end r-" + kind}><b>{kind === "ok" ? "✓" : kind === "muted" ? "■" : "!"}</b><span>{cap(String(st.result))}</span></li> : null}
      </ol>
      <div className="mhint">
        {st.stop_when ? `Stops when “${st.stop_when}”` : st.running ? "One look, then a short step. STOP or Space ends the run." : `${st.step} step${st.step === 1 ? "" : "s"}`}
      </div>
    </>
  );
}

function SeqPoints({ st }: { st: Json }) {
  const total = Math.max(0, +st.total || 0), step = Math.max(0, +st.step || 0);
  const at = st.done ? total : st.running ? step - 1 : Math.max(0, step - 1);  // steps finished
  const failed = !st.running && !st.done && st.error;
  const shown = Array.from({ length: Math.min(total, 4) }, (_, i) => i + Math.max(0, Math.min(at - 1, total - 4)));
  return (
    <>
      <div className="mtitle"><span className="mtag">Sequence</span>{total} step{total === 1 ? "" : "s"}</div>
      <ol className="points">
        {shown.map((i) => (
          <li key={i} className={i < at ? "done" : i === at && st.running ? "cur" : i === at && failed ? "fail" : ""}>
            <b>{i < at ? "✓" : i === at && failed ? "✕" : i + 1}</b>
            <span>{i === at && st.running && st.current ? <code>{JSON.stringify(st.current)}</code> : `Step ${i + 1}`}</span>
          </li>
        ))}
      </ol>
      <div className="mbig">
        <div className="bar" role="progressbar" aria-label="Sequence progress" aria-valuemin={0} aria-valuemax={total} aria-valuenow={at}>
          <i className={st.done ? "ok" : ""} style={{ width: (total ? (100 * at) / total : 0) + "%" }} />
        </div>
        <b className="mono">{at}/{total}</b>
      </div>
      <div className="mhint">{st.running ? "STOP or Space ends the sequence." : st.done ? "Done." : failed ? cap(String(st.error)) : ""}</div>
    </>
  );
}

export function Mission() {
  const pilot = useStore(pilotStore, (p) => p.st), seq = useStore(seqStore, (s) => s.st);
  const showPilot = useLinger(!!pilot?.running), showSeq = useLinger(!!seq?.running);
  const which = pilot?.running ? "pilot" : seq?.running ? "seq" : showPilot && pilot ? "pilot" : showSeq && seq ? "seq" : "";
  return (
    <section id="mission" className="glass" aria-label="Action points" hidden={!which}>
      <div className="thead">
        <span className="eyebrow">Action points</span>
        {which === "pilot" && pilot?.engine ? <span className="tsub">{pilot.engine === "jev" ? "fast" : pilot.engine === "gemini" ? "thinking" : String(pilot.engine)}</span> : null}
      </div>
      {which === "pilot" ? <PilotPoints st={pilot} /> : which === "seq" ? <SeqPoints st={seq} /> : null}
    </section>
  );
}
