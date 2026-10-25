// The live head camera, filling the window. #videoOverlay is kept exactly over the visible picture (object-fit:
// contain leaves a letterbox), so the detection overlay maps source pixels with scale = width / data-w; it fires
// "r1:videorect" when that rectangle changes. Contract with vision-overlay.js (shared with the classic viewer).
import { useEffect, useRef, useState } from "react";
import { q } from "../lib/api";
import { bridgeStore } from "../lib/bridge";
import { useStore } from "../lib/store";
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
        <Battery id="vBattery" onVideo />
      </div>
      <div id="noCam"><div className="camMsg">This bridge was started without a camera.</div></div>
    </>
  );
}
