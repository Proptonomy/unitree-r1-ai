// The live head camera, filling the window. #videoOverlay is kept exactly over the visible picture (object-fit:
// contain leaves a letterbox), so the detection overlay maps source pixels with scale = width / data-w; it fires
// "r1:videorect" when that rectangle changes. Contract with vision-overlay.js.
import { useEffect, useRef, useState } from "react";
import { getJson, q } from "../lib/api";
import { bridgeStore } from "../lib/bridge";
import { useStore } from "../lib/store";
import { uiStore } from "../lib/ui";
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
        <Battery id="vBattery" onVideo />
      </div>
      <div id="noCam"><div className="camMsg">This bridge was started without a camera.</div></div>
    </>
  );
}
