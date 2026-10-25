// The drawer: run a sequence (JSON steps, checked by the bridge before the first one runs), and the raw state.
// #seqRun and #seqStop are a contract with vision-overlay.js: clicking either ends a Follow. Always mounted.
import { X } from "lucide-react";
import { useEffect, useRef } from "react";
import { q } from "../lib/api";
import { bridgeStore } from "../lib/bridge";
import { runSequence, seqStatusText, seqStore, stopSequence } from "../lib/pilot";
import { useStore } from "../lib/store";
import { setDrawer, uiStore } from "../lib/ui";
import { Button, IconButton } from "../ui";

const DEFAULT = `[
  {"gesture": "wave"},
  {"wait": 2},
  {"move": {"turn_deg": 30}},
  {"move": {"turn_deg": -30}}
]`;

function StateDump() {
  const s = useStore(bridgeStore, (b) => b.state);
  const open = useStore(uiStore, (u) => u.drawer && !u.clean);
  let text = "";
  if (s && open) {
    const { keypoints: _, ...rest } = s;
    const robot = rest.robot.joints ? { ...rest.robot, joints: Object.fromEntries(Object.entries(rest.robot.joints).map(([k, v]) => [k, +(v as number).toFixed(3)])) } : rest.robot;
    text = JSON.stringify({ ...rest, robot }, null, 1);
  }
  return <pre id="state" className="m-0 min-h-[100px] flex-1 overflow-auto rounded-xl bg-black/35 px-3 py-2 font-mono text-[11px] leading-normal break-words whitespace-pre-wrap text-default-500 ring-1 ring-white/10">{text}</pre>;
}

export function Drawer() {
  const open = useStore(uiStore, (u) => u.drawer);
  const saved = useStore(seqStore, (s) => s.saved);
  const st = useStore(seqStore, (s) => s.st), note = useStore(seqStore, (s) => s.note), bad = useStore(seqStore, (s) => s.bad);
  const text = useRef<HTMLTextAreaElement>(null);
  const status = note || seqStatusText(st);
  const first = useRef(true);  // a drawer restored on load does not take the focus; one opened by hand does
  useEffect(() => { if (open && !first.current) document.getElementById("drawerClose")?.focus({ preventScroll: true }); first.current = false; }, [open]);
  return (
    <aside id="drawer" className="glass" aria-label="Sequence and state" hidden={!open}>
      <div className="cardhead">
        <h2 className="eyebrow grow">Sequence &amp; state</h2>
        <IconButton id="drawerClose" icon={X} label="Close sequence and state panel" onClick={() => { setDrawer(false); document.getElementById("drawerToggle")?.focus(); }} />
      </div>
      <section className="flex flex-none flex-col">
        <h3 className="eyebrow mb-2">Sequence (JSON)</h3>
        <div className="flex items-center gap-2">
          <select id="seqPick" className="field min-w-0 flex-1 !text-xs" aria-label="Saved sequences" defaultValue=""
            onChange={(e) => { const v = e.target.value; if (v && text.current) text.current.value = JSON.stringify(saved[v], null, 2); }}>
            <option value="">Load a saved sequence…</option>
            {Object.keys(saved).map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
          <Button id="seqStop" onClick={stopSequence}>Stop</Button>
          <Button id="seqRun" variant="primary" onClick={() => runSequence(text.current?.value || "")}>Run</Button>
        </div>
        <div id="seqStatus" role="status" hidden={!status} className={"mt-2 text-xs [overflow-wrap:anywhere] " + (bad ? "text-danger" : "text-default-500")}>{status}</div>
        <textarea id="seqText" ref={text} spellCheck={false} rows={7} aria-label="Sequence JSON" defaultValue={DEFAULT}
          className="mt-2 w-full resize-y rounded-lg border border-divider bg-black/35 px-3 py-2 font-mono text-[13px] leading-normal" />
        <p className="hint">Steps: <code className="font-mono text-[11px]">{'{"move": {"forward_m", "left_m", "turn_deg"}}'}</code>, <code className="font-mono text-[11px]">{'{"gesture": "wave"}'}</code>, <code className="font-mono text-[11px]">{'{"wait": 2}'}</code>, <code className="font-mono text-[11px]">{'{"stop": true}'}</code>. STOP anywhere ends the sequence.</p>
      </section>
      <section className="flex min-h-[140px] flex-[1_0_auto] flex-col">
        <h3 className="eyebrow mb-2">State</h3>
        <StateDump />
      </section>
      <p className="hint m-0">The classic viewer (same features) is at <a className="text-foreground underline" href={q("/classic")}>/classic</a> for a while.</p>
    </aside>
  );
}
