// The right column (body figure, map card) and the large map (M). Drawing lives in lib/maps.ts.
import { Expand, Maximize, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { errorStore, post, q } from "../lib/api";
import { attachBodyOrbit, attachMapPicking, attachPanZoom, mapStore, redrawBody, redrawMaps, registerCanvas, selectMapObject, setMapMode, setMapView, setMem, wheelZoom, zoomMap } from "../lib/maps";
import { objectKey, targetRef } from "../lib/map-targets";
import { bridgeStore } from "../lib/bridge";
import { pilotStore, seqStore } from "../lib/pilot";
import { useStore } from "../lib/store";
import { setBodyMode, uiStore } from "../lib/ui";
import { Button, Card, IconButton, SegmentedControl } from "../ui";

function useCanvas(name: Parameters<typeof registerCanvas>[0], wheel = true) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!;
    registerCanvas(name, c);
    const ro = new ResizeObserver(() => redrawMaps());
    ro.observe(c);
    if (wheel) c.addEventListener("wheel", wheelZoom, { passive: false });
    const detachPick = name !== "body" ? attachMapPicking(c) : () => {};
    return () => { detachPick(); registerCanvas(name, null); ro.disconnect(); c.removeEventListener("wheel", wheelZoom); };
  }, [name, wheel]);
  return ref;
}

export function setBigMap(open: boolean, focus = false) {
  const m = mapStore.get();
  if (open && !m.memOk && !m.hasWorld) return;  // nothing to show
  uiStore.set(open ? { bigMap: true, clean: false } : { bigMap: false });
  if (open) setMapView(m.view);
  if (focus) requestAnimationFrame(() => document.getElementById(open ? "mapBigClose" : "mapEnlarge")?.focus());
}

function ViewSwitch({ id }: { id: string }) {
  const memOk = useStore(mapStore, (m) => m.memOk), hasWorld = useStore(mapStore, (m) => m.hasWorld), view = useStore(mapStore, (m) => m.view);
  if (!(memOk && hasWorld)) return null;
  return <SegmentedControl id={id} label="Map view" value={view} onChange={(v) => setMapView(v, true)}
    options={[{ value: "memory", label: "Memory" }, { value: "sim", label: "Sim" }]} />;
}

function MapActions({ big = false }: { big?: boolean }) {
  const objects = useStore(mapStore, (s) => s.objects), selected = useStore(mapStore, (s) => s.selected);
  const memory = useStore(mapStore, (s) => s.mem), simPose = useStore(mapStore, (s) => s.simPose);
  const state = useStore(bridgeStore, (s) => s.state), lost = useStore(bridgeStore, (s) => s.lost);
  const pilot = useStore(pilotStore, (s) => s.st), starting = useStore(pilotStore, (s) => s.starting);
  const sequence = useStore(seqStore, (s) => s.st), error = useStore(errorStore, (s) => s.text);
  const [pending, setPending] = useState(false);
  const pose = selected?.source === "sim" ? simPose : memory?.pose;
  const distance = selected && pose ? Math.hypot(selected.x - pose.x, selected.y - pose.y) : null;
  const ready = !!state?.robot?.connected && !lost && state.robot.mode === "locomotion" && !state.robot.performing
    && !state.robot.taught_playing && !state.arms?.active && !pilot?.running && !sequence?.running
    && (selected?.source !== "sim" || state.robot.backend === "sim");
  const walk = () => {
    if (!selected || !ready || starting || pending) return;
    setPending(true);
    errorStore.set({ text: "" });
    uiStore.set((s) => ({ bigMap: false, clean: false, pilotMode: "walk", folded: { ...s.folded, ai: false } }));
    // Use the same Go button as camera Walk to: Follow's takeover listener,
    // engine selection, optional stop condition, status, and STOP stay shared.
    requestAnimationFrame(() => {
      const input = document.getElementById("pilotGoal") as HTMLInputElement | null;
      const go = document.getElementById("pilotGo") as HTMLButtonElement | null;
      if (input && go) {
        input.value = selected.label.slice(0, 200);
        delete input.dataset.targetBox;
        input.dataset.mapTarget = JSON.stringify(targetRef(selected));
        go.click();
      } else errorStore.set({ text: "Pilot controls are unavailable." });
      setPending(false);
    });
  };
  const walkButton = <Button variant="primary" onClick={walk} disabled={!ready || starting || pending}
    title="Start the AI pilot toward this object; up to 5 m per run">{starting || pending ? "Starting…" : "Walk to"}</Button>;
  return (
    <div className={"map-actions" + (big ? "" : " compact")} data-map-actions={big ? "big" : "card"}>
      <label className="sr-only" htmlFor={big ? "mapBigObject" : "mapObject"}>Map object</label>
      <div className="flex gap-2"><select id={big ? "mapBigObject" : "mapObject"} className="field map-object-select" aria-label="Map object"
        value={selected ? objectKey(selected) : ""} onChange={(e) => selectMapObject(objects.find((o) => objectKey(o) === e.target.value) || null)}>
        <option value="">Select an object…</option>
        {objects.map((o) => <option key={objectKey(o)} value={objectKey(o)}>{o.label}</option>)}
      </select>{!big && selected && <>{walkButton}<IconButton icon={X} label="Clear selection" onClick={() => selectMapObject(null)} /></>}</div>
      {selected ? <>
        {big && <div className="map-target-summary" role="status"><b>{selected.label}</b>{distance != null && <span> · ~{distance.toFixed(1)} m away</span>}</div>}
        {big && <div className="flex gap-2">
          {walkButton}
          <Button onClick={() => selectMapObject(null)}>Clear</Button>
        </div>}
        {(big || !ready) && <p className="hint m-0">{pilot?.running ? "Pilot is running. Use Stop to end it." : !ready ? "Robot must be connected and ready to walk." : "Checks the camera before each short step. Up to 5 m per run."}</p>}
        {error && <p role="alert" className="text-xs text-danger m-0">{error}</p>}
      </> : big && <p className="hint m-0">Tap an object on the map, then choose Walk to.</p>}
    </div>
  );
}

function MemTools() {
  const mem = useStore(mapStore, (m) => m.mem);
  const [confirm, setConfirm] = useState(false);
  const noRef = useRef<HTMLButtonElement>(null), resetRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!confirm) return;
    noRef.current?.focus({ preventScroll: true });
    document.getElementById("resetConfirm")?.scrollIntoView({ block: "nearest" });
    const t = setTimeout(() => setConfirm(false), 8000);
    return () => clearTimeout(t);
  }, [confirm]);
  const rec = !!mem?.recording, n = (mem?.landmarks || []).length, p = mem?.pose || {};
  return (
    <>
      <div id="memMeta" className="mt-2 text-xs text-default-400">
        {`x ${(+p.x || 0).toFixed(1)} m · y ${(+p.y || 0).toFixed(1)} m · ${Math.round(+p.yaw_deg || 0)}° · ${n} landmark${n === 1 ? "" : "s"}` + (mem?.moving ? " · moving" : "")}
      </div>
      <div className="mt-2 flex items-center gap-2" id="memTools">
        <Button id="memRec" aria-pressed={rec} title={rec ? "Stop recording keyframes" : "Record camera keyframes with poses (for the 3D view)"}
          className={rec ? "!border-transparent !bg-[var(--stop)] !text-white" : ""}
          onClick={async () => { const d = await post("/api/memory/record", { on: !rec }); if (d && typeof d.recording === "boolean") setMem({ ...(mem || {}), ...d }); }}>
          <span className={"inline-block size-[7px] rounded-full " + (rec ? "bg-white" : "bg-[var(--stop)]")} /> {rec ? `REC · ${mem.frames || 0}` : "Record"}
        </Button>
        <span className="flex-1" />
        <a id="map3d" className="btn" href={q("/map3d")} target="_blank" rel="noopener" title="Open the 3D view in a new tab">3D</a>
        <Button id="memReset" ref={resetRef} onClick={() => setConfirm(true)}>Reset</Button>
      </div>
      <div className="confirm" id="resetConfirm" role="group" aria-label="Confirm map reset" hidden={!confirm}>
        <span>Clear the path and landmarks? Recorded frames on disk stay.</span>
        <Button id="resetNo" ref={noRef} onClick={() => { setConfirm(false); resetRef.current?.focus(); }}>Cancel</Button>
        <Button id="resetYes" variant="danger" onClick={async () => { setConfirm(false); const d = await post("/api/memory/reset"); if (d && d.pose) setMem(d); }}>Reset map</Button>
      </div>
    </>
  );
}

export function RightColumn() {
  const memOk = useStore(mapStore, (m) => m.memOk), hasWorld = useStore(mapStore, (m) => m.hasWorld);
  const view = useStore(mapStore, (m) => m.view), mode = useStore(mapStore, (m) => m.mode);
  const bigMap = useStore(uiStore, (u) => u.bigMap && !u.clean);
  const bodyMode = useStore(uiStore, (u) => u.bodyMode);
  const body = useCanvas("body", false), memMap = useCanvas("memMap"), map = useCanvas("map");
  useEffect(() => attachBodyOrbit(body.current!), [body]);
  useEffect(() => { requestAnimationFrame(redrawBody); }, [bodyMode]);
  const bodyHead = (
    <SegmentedControl
      id="bodyViews"
      label="Body view"
      value={bodyMode}
      onChange={(v) => setBodyMode(v)}
      options={[
        { value: "3d", label: "3D", title: "3D Unitree R1 model (drag to orbit, double-click to reset)" },
        { value: "stick", label: "Stickman", title: "Full-body stickman with legs and arms" },
      ]}
    />
  );
  return (
    <div className="col" id="colR">
      <Card id="figPanel" fold="fig" title="Body" titleTip="Drag to rotate in 3D, or switch to full-body stickman" className="tile" head={bodyHead} label="Body">
        <canvas id="body" ref={body} width={400} height={320} aria-label="3D model or full-body stick figure of the robot" />
      </Card>
      <Card id="mapPanel" fold="map" title="Map" className="tile" hidden={!(memOk || hasWorld)} head={<ViewSwitch id="mapViews" />} label="Map">
        {!bigMap && <MapActions />}
        <div className="relative">
          <canvas id="memMap" ref={memMap} hidden={view !== "memory"} aria-label="Map of where the robot has walked and what it noticed" />
          <canvas id="map" ref={map} hidden={view !== "sim"} aria-label="Top-down map of the simulator room" />
          <div className="absolute top-1.5 right-1.5 flex gap-1">
            <IconButton id="mapModeBtn" icon={Maximize} aria-pressed={mode === "whole"} className="!bg-black/60 !text-foreground aria-pressed:!bg-foreground aria-pressed:!text-background"
              label={mode === "whole" ? "Follow the robot" : "Show the whole map"} title="Whole map, or follow the robot"
              onClick={() => setMapMode(mode === "whole" ? "follow" : "whole")} />
            <IconButton id="mapEnlarge" icon={Expand} aria-expanded={bigMap} aria-controls="mapBig" className="!bg-black/60 !text-foreground"
              label="Enlarge map (M)" onClick={() => setBigMap(!bigMap, true)} />
          </div>
        </div>
        {view === "memory" && memOk && <MemTools />}
      </Card>
    </div>
  );
}

export function BigMap() {
  const open = useStore(uiStore, (u) => u.bigMap);
  const view = useStore(mapStore, (m) => m.view), mode = useStore(mapStore, (m) => m.mode);
  const ref = useCanvas("big");
  useEffect(() => attachPanZoom(ref.current!), [ref]);
  useEffect(() => { if (open) requestAnimationFrame(redrawMaps); }, [open, view]);
  return (
    <section id="mapBig" className="glass" aria-label="Large map" hidden={!open}>
      <div className="cardhead flex-wrap gap-2">
        <h2 id="mapBigTitle" className="eyebrow">{view === "sim" ? "Map · Sim" : "Map · Memory"}</h2>
        <ViewSwitch id="mapBigViews" />
        <span className="grow" />
        <SegmentedControl label="Map framing" value={mode === "free" ? ("" as "follow") : mode} onChange={(v) => setMapMode(v)}
          options={[{ value: "follow", label: "Follow", title: "Keep the robot in the middle" }, { value: "whole", label: "Whole", title: "Fit everything" }]} />
        <button type="button" className="icon" id="mapZoomOut" aria-label="Zoom out" title="Zoom out" onClick={() => zoomMap(1.4)}>−</button>
        <button type="button" className="icon" id="mapZoomIn" aria-label="Zoom in" title="Zoom in" onClick={() => zoomMap(1 / 1.4)}>+</button>
        <IconButton id="mapBigClose" icon={X} label="Close map (Escape)" title="Close (Escape)" onClick={() => setBigMap(false, true)} />
      </div>
      <canvas id="mapBigCanvas" ref={ref} aria-label="Large map" />
      <MapActions big />
      <p className="hint m-0">Scroll or pinch to zoom, drag to pan. M or Escape closes.</p>
    </section>
  );
}
