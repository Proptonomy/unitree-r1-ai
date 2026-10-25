// The right column (body figure, map card) and the large map (M). Drawing lives in lib/maps.ts.
import { Expand, Maximize, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { post, q } from "../lib/api";
import { attachBodyOrbit, attachPanZoom, mapStore, redrawBody, redrawMaps, registerCanvas, setMapMode, setMapView, setMem, wheelZoom, zoomMap } from "../lib/maps";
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
    return () => { registerCanvas(name, null); ro.disconnect(); c.removeEventListener("wheel", wheelZoom); };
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
      <p className="hint m-0">Scroll or pinch to zoom, drag to pan. M or Escape closes.</p>
    </section>
  );
}
