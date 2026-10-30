// The live head camera, filling the window. #videoOverlay is kept exactly over the visible picture (object-fit:
// contain leaves a letterbox), so the detection overlay maps source pixels with scale = width / data-w; it fires
// "r1:videorect" when that rectangle changes. Contract with vision-overlay.js.
import { useEffect, useRef, useState } from "react";
import { errorStore, getJson, post, q } from "../lib/api";
import { bridgeStore } from "../lib/bridge";
import { useStore } from "../lib/store";
import { setView, uiStore } from "../lib/ui";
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
    const load = () => getJson("/api/camera/floor_rings?radii=1,2").then((r) => { if (alive && r?.rings) setRings(r.rings); });
    const onRect = (e: Event) => { setRect((e as CustomEvent).detail); load(); };
    const o = document.getElementById("videoOverlay");
    if (o?.dataset.rect) setRect(JSON.parse(o.dataset.rect));
    load();
    addEventListener("r1:videorect", onRect);
    return () => { alive = false; removeEventListener("r1:videorect", onRect); };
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
          <polyline key={r.radius_m + "-" + i} className={"ring r" + Math.round(r.radius_m)} points={run.map((p) => p.join(",")).join(" ")} />
        )))}
      </svg>
      {rings.map((r) => {
        const p = label(r);
        return p && p[1] < 0.97 ? <span key={r.radius_m} className="ringLbl" style={{ left: p[0] * 100 + "%", top: p[1] * 100 + "%" }}>{r.radius_m} m</span> : null;
      })}
    </div>
  );
}

// 3rd person: the 3D world the robot has built, a chase camera behind it, and the live feed as a picture-in-picture
// (lib/world3d.ts, loaded on demand). Covers #cam without unmounting it: the feed keeps streaming and is the source
// of the PiP and of the picture on the camera frustum.
function World3D() {
  const view = useStore(uiStore, (u) => u.view);
  const noCamera = useStore(bridgeStore, (b) => b.noCamera);
  const host = useRef<HTMLDivElement>(null), pip = useRef<HTMLCanvasElement>(null);
  const world = useRef<{ dispose: () => void; resetView: () => void } | null>(null);
  const [stats, setStats] = useState<WorldStats | null>(null);
  const [live, setLive] = useState<{ active: boolean; text: string; last: number | null }>({ active: false, text: "", last: null });
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const on = view === "third" && !noCamera;
  useEffect(() => {
    if (!on) return;
    let alive = true;
    import("../lib/world3d").then((m) => {
      if (alive && host.current && pip.current) world.current = m.createWorld(host.current, pip.current, setStats);
    }).catch((e) => setLoadErr(String(e)));
    return () => { alive = false; world.current?.dispose(); world.current = null; };
  }, [on]);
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
        text: L ? [L.state === "waiting for keyframes" ? "waiting for the robot to move" : L.state,
          L.fused_frames ? `${L.fused_frames} views fused` : "",
          L.skipped_still ? `${L.skipped_still} still frames skipped` : "",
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
    const r = await post("/api/recon/live", { on: true, name, model: "moge" });
    if (r && String(r.detail || "").includes("MoGe")) {  // MoGe-2 isn't installed here: Depth Anything V2 instead
      errorStore.set({ text: "" });
      await post("/api/recon/live", { on: true, name, model: "metric" });
    }
  };
  const stop = async () => {
    if (stats?.session) await post("/api/recon/live", { on: false, name: stats.session });
    await post("/api/memory/record", { on: false });
  };
  const building = !!stats?.recording && live.active;
  return (
    <div id="world3d" ref={host}>
      <div className="w3dDock">
        <div className="w3dBar">
          <span className="w3dStat">
            {loadErr ? "Could not load the 3D view: " + loadErr
              : building ? `Building 3D · ${stats!.points.toLocaleString()} points${live.text ? " · " + live.text : ""}`
              : stats?.points ? `${stats.points.toLocaleString()} points in the map`
              : "No 3D yet. Build 3D live records keyframes (about one a second while walking) and turns each into points."}
          </span>
          {building
            ? <button type="button" className="tool" id="w3dStop" onClick={stop}>Stop building</button>
            : <button type="button" className="tool" id="w3dBuild" onClick={build}>Build 3D live</button>}
          <button type="button" className="tool" id="w3dReset" onClick={() => world.current?.resetView()} title="Back behind the robot">Behind robot</button>
          <button type="button" className="tool" id="w3dPov" onClick={() => setView("pov")} title="Back to the camera (V)">POV</button>
        </div>
        <div className="w3dViews">
          <figure className="w3dView">
            <canvas id="w3dPip" ref={pip} width={480} height={270} aria-label="Live head camera" />
            <figcaption>Camera, live</figcaption>
          </figure>
          {live.last != null && stats?.session ? (
            <figure className="w3dView">
              <img id="w3dDepth" alt={`Depth map of keyframe ${live.last}`}
                src={q(`/api/recon/live/depth?name=${encodeURIComponent(stats.session)}&i=${live.last}`)} />
              <figcaption>Depth, keyframe {live.last} <i className="w3dRamp" aria-hidden /> 0.4 → 8 m</figcaption>
            </figure>
          ) : null}
        </div>
      </div>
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
        <World3D />
        <Battery id="vBattery" onVideo />
      </div>
      <div id="noCam"><div className="camMsg">This bridge was started without a camera.</div></div>
    </>
  );
}
