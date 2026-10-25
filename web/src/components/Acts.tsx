// Gestures (the robot's own list, from /api/state) and, only when the bridge allows them, the robot's built-in
// routines (/api/performances "allowed") and the two mode buttons (/api/state "allow_modes"). A routine starts
// only after an on-page confirmation, never a browser dialog, and only while the robot stands still.
import { useEffect, useRef, useState } from "react";
import { getJson, post } from "../lib/api";
import type { Json } from "../lib/api";
import { bridgeStore } from "../lib/bridge";
import { useStore } from "../lib/store";
import { Button } from "../ui";

const chip = "btn";
const label = (n: string) => n.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

function Routines() {
  const [routines, setRoutines] = useState<Json>(null);
  const [pick, setPick] = useState<Json>(null);
  const noRef = useRef<HTMLButtonElement>(null);
  useEffect(() => { getJson("/api/performances").then((d) => { if (d && d.allowed && d.routines.length) setRoutines(d); }).catch(() => {}); }, []);
  const s = useStore(bridgeStore, (b) => b.state);
  const playing = s?.robot?.performing;
  const still = !!s && s.robot.mode === "stance" && !playing && !s.fallen && s.robot.connected;
  useEffect(() => { if (!still) setPick(null); }, [still]);
  useEffect(() => { if (pick) noRef.current?.focus({ preventScroll: true }); }, [pick]);
  if (!routines) return <div id="routines" hidden />;
  const playingLabel = playing && (routines.routines.find((r: Json) => r.name === playing) || {}).label;
  const note = playing ? `· playing ${playingLabel || playing}: STOP ends it` : still ? "· ready" : "· stand still first (Stand still, or L2 + UP on the remote)";
  return (
    <div id="routines" className="mt-2 border-t border-white/10 pt-2">
      <div className="mb-2 text-xs"><b>Routines</b> <span id="routineNote" className="text-default-500">{note}</span></div>
      <div className="flex flex-wrap gap-2" id="routineBtns">
        {routines.routines.map((r: Json) => (
          <button key={r.name} type="button" className={chip} data-routine={r.name} disabled={!still} onClick={() => setPick(r)}>{r.label}</button>
        ))}
      </div>
      {s?.allow_modes && (
        <div className="mt-2 flex flex-wrap gap-2" id="routineModes">
          <button type="button" className={chip} data-mode="stance" title="Stand still (Lock): routines start from here" onClick={() => post("/api/mode", { name: "stance" })}>Stand still</button>
          <button type="button" className={chip} data-mode="locomotion" title="Back to walking" onClick={() => post("/api/mode", { name: "locomotion" })}>Walk mode</button>
        </div>
      )}
      <div className="confirm" id="routineConfirm" role="group" aria-label="Confirm routine" hidden={!pick}>
        <span id="routineAsk">{pick ? `Start ${pick.label}? Needs ${routines.needs}. STOP asks it to stand still; the remote's L2 + B is the emergency stop.` : ""}</span>
        <Button id="routineNo" ref={noRef} onClick={() => setPick(null)}>Cancel</Button>
        <Button id="routineYes" variant="danger" onClick={async () => { const r = pick; setPick(null); if (r) await post("/api/perform", { name: r.name }); }}>Start</Button>
      </div>
    </div>
  );
}

export function Acts() {
  const [names, setNames] = useState<string[] | null>(null);
  useEffect(() => bridgeStore.subscribe(() => { const g = bridgeStore.get().state?.gestures; if (g) setNames((n) => n || g); }), []);
  return (
    <section className="card glass" id="actsPanel" aria-label="Gestures">
      <div id="gestures" className="flex flex-wrap gap-2">
        {(names || []).map((n) => <button key={n} type="button" className={chip} onClick={() => post("/api/gesture", { name: n })}>{label(n)}</button>)}
        <button id="release" type="button" className={chip + " !text-default-500"} onClick={() => post("/api/arms/release")}>Release arms</button>
      </div>
      <Routines />
    </section>
  );
}
