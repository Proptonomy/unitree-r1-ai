// The live head camera, filling the window. #videoOverlay is kept exactly over the visible picture (object-fit:
// contain leaves a letterbox), so the detection overlay maps source pixels with scale = width / data-w; it fires
// "r1:videorect" when that rectangle changes. Contract with vision-overlay.js.
import { useEffect, useRef, useState } from "react";
import { errorStore, getJson, post, q } from "../lib/api";
import { bridgeStore } from "../lib/bridge";
import { mapStore } from "../lib/maps";
import { useStore } from "../lib/store";
import { Box, Crosshair, Map as MapIcon, Palette, Play, Square, Video } from "lucide-react";
import { setView, setW3d, uiStore } from "../lib/ui";
import type { WorldStats } from "../lib/world3d";
import { Battery } from "./TopBar";

export function placeVideoOverlay() {
  const img = document.getElementById("cam") as HTMLImageElement | null, box = document.getElementById("camPanel"), o = document.getElementById("videoOverlay");
  if (!img || !box || !o) return;
  const w = img.naturalWidth, h = img.naturalHeight, bw = box.clientWidth, bh = box.clientHeight;
  if (!w || !h || !bw || !bh) return;
  const s = Math.min(bw / w, bh / h), vw = Math.round(w * s), vh = Math.round(h * s);
  const rect = { left: Math.round((bw - vw) / 2), top: Math.round((bh - vh) / 2), width: vw, height: vh, w, h };
  const key = JSON.stringify(rect);
  if (o.dataset.rect === key) return;
  o.dataset.rect = key; o.dataset.w = String(w); o.dataset.h = String(h);
  box.style.setProperty("--vr-top", rect.top + "px"); box.style.setProperty("--vr-right", bw - rect.left - vw + "px");
  Object.assign(o.style, { left: rect.left + "px", top: rect.top + "px", width: vw + "px", height: vh + "px" });
  dispatchEvent(new CustomEvent("r1:videorect", { detail: rect }));
}

type Ring = { radius_m: number; runs: number[][][] };
// floor distance rings every half metre to 3 m (the bridge allows at most 6 radii); 1 m is the warning colour,
// whole metres white, half metres fainter
const RING_RADII = "0.5,1,1.5,2,2.5,3";
const ringClass = (r: number) => (r === 1 ? "r1" : Number.isInteger(r) ? "whole" : "half");

// Floor distance rings: where the floor is 1 m and 2 m from the robot, projected through the head camera's lens by the
// bridge (/api/camera/floor_rings). Own layer over the visible picture (#videoOverlay belongs to vision-overlay.js).
// Assumes the robot stands on a flat floor; on the stand or tilted the rings are only a guide.
function FloorRings() {
  const on = useStore(uiStore, (u) => u.rings);
  const noCamera = useStore(bridgeStore, (b) => b.noCamera);
  const [rings, setRings] = useState<Ring[]>([]);
  const [rect, setRect] = useState<{ left: number; top: number; width: number; height: number } | null>(null);
  useEffect(() => {
    if (!on || noCamera) return;
    let alive = true;
    const load = () => getJson("/api/camera/floor_rings?radii=" + RING_RADII).then((r) => { if (alive && r?.rings) setRings(r.rings); });
    const onRect = (e: Event) => { setRect((e as CustomEvent).detail); load(); };
    const o = document.getElementById("videoOverlay");
    if (o?.dataset.rect) setRect(JSON.parse(o.dataset.rect));
    load();
    const t = setInterval(() => { if (!document.hidden) load(); }, 1000);  // the rings follow the body's lean (IMU pitch)
    addEventListener("r1:videorect", onRect);
    return () => { alive = false; clearInterval(t); removeEventListener("r1:videorect", onRect); };
  }, [on, noCamera]);
  if (!on || !rect || !rings.length) return null;
  const label = (r: Ring) => {  // at the ring's point nearest the picture's centre column, the "straight ahead" spot
    let best: number[] | null = null;
    for (const run of r.runs) for (const p of run) if (!best || Math.abs(p[0] - 0.5) < Math.abs(best[0] - 0.5)) best = p;
    return best;
  };
  return (
    <div id="floorRings" aria-hidden style={{ left: rect.left, top: rect.top, width: rect.width, height: rect.height }}>
      <svg viewBox="0 0 1 1" preserveAspectRatio="none">
        {rings.map((r) => r.runs.map((run, i) => (
          <polyline key={r.radius_m + "-" + i} className={"ring " + ringClass(r.radius_m)} points={run.map((p) => p.join(",")).join(" ")} />
        )))}
      </svg>
      {rings.map((r) => {
        const p = label(r);
        return p && p[1] < 0.97 && Number.isInteger(r.radius_m) ? <span key={r.radius_m} className={"ringLbl " + ringClass(r.radius_m)} style={{ left: p[0] * 100 + "%", top: p[1] * 100 + "%" }}>{r.radius_m} m</span> : null;
      })}
    </div>
  );
}

// POV: the newest keyframe's depth map next to STOP, as the 3rd-person dock shows it (the live worker builds the map in
// either view). The session comes from the memory poll (mapStore), its newest depth keyframe from /api/recon/session.
function DepthTile() {
  const view = useStore(uiStore, (u) => u.view);
  const noCamera = useStore(bridgeStore, (b) => b.noCamera);
  const session = useStore(mapStore, (m) => (m.mem?.session ? String(m.mem.session).split("/").pop() || null : null));
  const [last, setLast] = useState<number | null>(null);
  const on = view === "pov" && !noCamera && !!session;
  useEffect(() => {
    if (!on) { setLast(null); return; }
    let alive = true;
    const tick = async () => {
      if (document.hidden) return;
      const r = await getJson("/api/recon/session?name=" + encodeURIComponent(session!)).catch(() => null);
      if (!alive || !r) return;
      const withDepth = (r.keyframes || []).filter((k: { depth?: boolean }) => k.depth);
      setLast(withDepth.length ? withDepth[withDepth.length - 1].i : null);
    };
    tick();
    const t = setInterval(tick, 2000);
    return () => { alive = false; clearInterval(t); };
  }, [on, session]);
  if (!on || last == null) return null;
  return (
    <figure className="w3dDock">
      <img id="povDepth" alt={`Depth map of keyframe ${last}`} src={q(`/api/recon/live/depth?name=${encodeURIComponent(session!)}&i=${last}`)} />
      <figcaption title="Depth, 0.4 m red to 8 m blue">Depth #{last}</figcaption>
    </figure>
  );
}

// 3rd person: the 3D world the robot has built, a chase camera behind it, and the live feed on the camera frustum
// (lib/world3d.ts, loaded on demand). Covers #cam without unmounting it: the feed keeps streaming and is the source
// of the PiP and of the picture on the camera frustum.
function World3D() {
  const view = useStore(uiStore, (u) => u.view);
  const noCamera = useStore(bridgeStore, (b) => b.noCamera);
  const host = useRef<HTMLDivElement>(null), pip = useRef<HTMLCanvasElement>(null);
  const world = useRef<{ dispose: () => void; resetView: () => void; setColor: (m: "distance" | "height" | "photo") => void; setCam: (m: "chase" | "top") => void; setSize: (cm: number) => void; setRings: (r: Ring[]) => void } | null>(null);
  const ringsOn = useStore(uiStore, (u) => u.rings);
  const ringData = useRef<Ring[]>([]);
  const color = useStore(uiStore, (u) => u.w3dColor), cam = useStore(uiStore, (u) => u.w3dCam), size = useStore(uiStore, (u) => u.w3dSize);
  const [stats, setStats] = useState<WorldStats | null>(null);
  const [live, setLive] = useState<{ active: boolean; text: string; last: number | null }>({ active: false, text: "", last: null });
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const on = view === "third" && !noCamera;
  useEffect(() => {
    if (!on) return;
    let alive = true;
    import("../lib/world3d").then((m) => {
      if (!alive || !host.current || !pip.current) return;
      world.current = m.createWorld(host.current, pip.current, setStats);
      const u = uiStore.get(); world.current.setColor(u.w3dColor); world.current.setCam(u.w3dCam); world.current.setSize(u.w3dSize);
      world.current.setRings(u.rings ? ringData.current : []);
    }).catch((e) => setLoadErr(String(e)));
    return () => { alive = false; world.current?.dispose(); world.current = null; };
  }, [on]);
  useEffect(() => { world.current?.setColor(color); }, [color]);
  useEffect(() => { world.current?.setCam(cam); }, [cam]);
  useEffect(() => { world.current?.setSize(size); }, [size]);
  // the same 1 m / 2 m floor rings as the POV view, painted onto the feed (frustum and the dock's camera tile)
  useEffect(() => {
    if (!on || !ringsOn) { ringData.current = []; world.current?.setRings([]); return; }
    let alive = true;
    const load = () => getJson("/api/camera/floor_rings?radii=" + RING_RADII).then((r) => {
      if (alive && r?.rings) { ringData.current = r.rings; world.current?.setRings(r.rings); }
    }).catch(() => {});
    load();
    const t = setInterval(() => { if (!document.hidden) load(); }, 1000);  // follows the body's lean (IMU pitch)
    return () => { alive = false; clearInterval(t); };
  }, [on, ringsOn]);
  // the live depth worker's state, for the status line
  useEffect(() => {
    if (!on || !stats?.session) { setLive({ active: false, text: "", last: null }); return; }
    let alive = true;
    const tick = async () => {
      const r = await getJson("/api/recon/session?name=" + encodeURIComponent(stats.session!)).catch(() => null);
      if (!alive || !r) return;
      const L = r.live;
      const withDepth = (r.keyframes || []).filter((k: { depth?: boolean }) => k.depth);
      setLive({ active: !!r.live_active, last: withDepth.length ? withDepth[withDepth.length - 1].i : null,
        text: L ? [L.state === "waiting for keyframes" ? "idle until it moves" : L.state,
          L.fused_frames ? `${L.fused_frames} views` : "",
          L.skipped_still ? `${L.skipped_still} still skipped` : "",
          L.ms_per_frame ? `${Math.round(L.ms_per_frame.total_ms)} ms/view` : ""].filter(Boolean).join(" · ") : "" });
    };
    tick();
    const t = setInterval(tick, 2000);
    return () => { alive = false; clearInterval(t); };
  }, [on, stats?.session]);
  if (!on) return null;
  const build = async () => {
    let name = stats?.session || null;
    if (!stats?.recording || !name) {
      const r = await post("/api/memory/record", { on: true });
      name = r?.session ? String(r.session).split("/").pop() || null : null;
      if (!name) return;
    }
    // auto = MoGe-2 when installed, else Depth Anything V2. An older bridge rejects "auto" (400) or lacks MoGe-2 (501):
    // fall back step by step rather than leave the user with an error.
    for (const model of ["auto", "moge", "metric"]) {
      const r = await post("/api/recon/live", { on: true, name, model });
      const why = String(r?.detail || "");
      if (!why.startsWith("model must be") && !why.includes("MoGe")) break;
      errorStore.set({ text: "" });
    }
  };
  const stop = async () => {
    if (stats?.session) await post("/api/recon/live", { on: false, name: stats.session });
    await post("/api/memory/record", { on: false });
  };
  const building = !!stats?.recording && live.active;
  return (
    <div id="world3d" ref={host}>
      <div className="w3dBar">
          <Box size={14} strokeWidth={1.75} aria-hidden className="w3dIcon" />
          <span className="w3dStat" title={live.text || undefined}>
            {loadErr ? "Could not load the 3D view: " + loadErr
              : building ? `${stats!.points.toLocaleString()} pts${live.text ? " · " + live.text : ""}`
              : stats?.points ? `${stats.points.toLocaleString()} points in the map`
              : "No 3D yet: Build 3D, then drive"}
          </span>
          {building
            ? <button type="button" className="tool w3dBtn" id="w3dStop" onClick={stop} title="Stop recording and building the 3D map">
                <Square size={13} strokeWidth={2} aria-hidden /><span>Stop</span></button>
            : <button type="button" className="tool w3dBtn" id="w3dBuild" onClick={build} title="Record keyframes and build the 3D map as the robot walks">
                <Play size={13} strokeWidth={2} aria-hidden /><span>Build 3D</span></button>}
          <button type="button" className="tool w3dBtn" id="w3dColor" title="Colour the map by distance from the robot, by height, or as the camera saw it"
            onClick={() => setW3d({ w3dColor: color === "distance" ? "height" : color === "height" ? "photo" : "distance" })}>
            <Palette size={13} strokeWidth={1.75} aria-hidden /><span>{color === "distance" ? "Distance" : color === "height" ? "Height" : "Photo"}</span></button>
          <button type="button" className="tool w3dBtn" id="w3dCam" aria-pressed={cam === "top"} title="Chase camera behind the robot, or straight down like a floor plan"
            onClick={() => setW3d({ w3dCam: cam === "top" ? "chase" : "top" })}>
            <MapIcon size={13} strokeWidth={1.75} aria-hidden /><span>{cam === "top" ? "Top" : "Chase"}</span></button>
          <button type="button" className="tool w3dBtn" id="w3dReset" onClick={() => world.current?.resetView()} title="Camera back behind the robot" aria-label="Behind robot">
            <Crosshair size={14} strokeWidth={1.75} aria-hidden /></button>
          <button type="button" className="tool w3dBtn" id="w3dPov" onClick={() => setView("pov")} title="Back to the camera (V)" aria-label="POV">
            <Video size={14} strokeWidth={1.75} aria-hidden /></button>
      </div>
      {/* the live feed's copy (with the floor rings): the picture on the camera frustum, and a camera tile in the dock */}
      <figure className="w3dDock w3dCamTile">
        <canvas id="w3dPip" ref={pip} width={480} height={270} />
        <figcaption>Camera</figcaption>
      </figure>
      {live.last != null && stats?.session ? (
        <figure className="w3dDock">
          <img id="w3dDepth" alt={`Depth map of keyframe ${live.last}`}
            src={q(`/api/recon/live/depth?name=${encodeURIComponent(stats.session)}&i=${live.last}`)} />
          <figcaption title="Depth, 0.4 m red to 8 m blue">Depth #{live.last}</figcaption>
        </figure>
      ) : null}
    </div>
  );
}

export function Camera() {
  const noCamera = useStore(bridgeStore, (b) => b.noCamera);
  const img = useRef<HTMLImageElement>(null), panel = useRef<HTMLDivElement>(null);
  const [msg, setMsg] = useState<string | null>("Waiting for the head camera…");
  useEffect(() => {
    const el = img.current!;
    el.src = q("/api/stream.mjpg?fps=12");
    const ro = new ResizeObserver(placeVideoOverlay);
    ro.observe(panel.current!);
    addEventListener("resize", placeVideoOverlay);
    return () => { ro.disconnect(); removeEventListener("resize", placeVideoOverlay); };
  }, []);
  useEffect(() => { if (noCamera && img.current) img.current.removeAttribute("src"); }, [noCamera]);
  const onError = () => {
    if (bridgeStore.get().noCamera) return;
    setMsg("No video from the head camera. Retrying…");
    setTimeout(() => { if (!bridgeStore.get().noCamera && img.current) img.current.src = q("/api/stream.mjpg?fps=12&t=" + Date.now()); }, 3000);
  };
  return (
    <>
      <div id="camPanel" ref={panel} hidden={noCamera}>
        <div className="camMsg" id="camMsg" hidden={msg == null}>{msg}</div>
        <img id="cam" ref={img} alt="Live head camera" onLoad={() => { setMsg(null); placeVideoOverlay(); }} onError={onError} />
        <div id="videoOverlay" />
        <FloorRings />
        <DepthTile />
        <World3D />
        <Battery id="vBattery" onVideo />
      </div>
      <div id="noCam"><div className="camMsg">This bridge was started without a camera.</div></div>
    </>
  );
}
