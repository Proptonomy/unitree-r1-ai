// The status bar: telemetry chips on the left (link, battery, mode, tilt, what is driving the robot right now),
// tools on the right. vision-overlay.js adds its own tools (Objects, Skeletons, Wave back, Me) into #overlayTools.
import { Code2, Eye, EyeOff } from "lucide-react";
import { memo, useEffect, useState } from "react";
import { post } from "../lib/api";
import { bridgeStore, serverNow } from "../lib/bridge";
import { mapStore, refreshWorld } from "../lib/maps";
import { pilotStore, seqStore } from "../lib/pilot";
import { useStore } from "../lib/store";
import { setClean, setDrawer, uiStore } from "../lib/ui";

function Chip({ id, text, cls, title, hidden }: { id: string; text: string; cls?: string; title?: string; hidden?: boolean }) {
  return <span id={id} className={"pill" + (cls ? " " + cls : "")} title={title} hidden={hidden}>{text}</span>;
}

export function Battery({ id, onVideo }: { id: string; onVideo?: boolean }) {
  const b = useStore(bridgeStore, (s) => s.battery);
  const lost = useStore(bridgeStore, (s) => s.lost);
  const pct = b && typeof b.percent === "number" ? Math.round(b.percent) : null;
  if (pct == null) return <span id={id} hidden />;
  const level = pct < 15 ? "bad" : pct <= 30 ? "warn" : "ok";
  const stale = lost || (b.age_s != null && b.age_s > 15);
  const label = `Battery ${pct}%` + (b.voltage_v != null ? `, ${b.voltage_v} V` : "")
    + (stale ? `, last update ${lost ? "before the link dropped" : b.age_s + " s ago"}` : "")
    + (pct < 10 ? ". The AI pilot won't walk below 10%" : "");
  return (
    <span id={id} role="img" aria-label={label} title={label}
      className={(onVideo ? "batt vbatt pill " : "pill batt ") + level + (stale ? " stale" : "")}>
      <span className="cell"><span className="fill" style={{ width: Math.max(6, Math.min(100, pct)) + "%" }} /></span>
      <span className="pct">{pct + "%" + (pct < 15 ? " · charge soon" : "")}</span>
    </span>
  );
}

function modelName(m?: string) {
  if (!m) return "";
  if (m === "jev") return "Jev";
  if (m === "gemini") return "Gemini";
  return m.split("-").map((p) => p.charAt(0).toUpperCase() + p.slice(1)).join(" ").replace("Flash Lite", "Flash-Lite");
}
export { modelName };

/** Waiting on an external AI call (state.activity), timed with the server's clock. */
function AiBusy() {
  const activity = useStore(bridgeStore, (s) => s.activity);
  const [, tickle] = useState(0);
  useEffect(() => { if (!activity.length) return; const t = setInterval(() => tickle((n) => n + 1), 100); return () => clearInterval(t); }, [activity.length]);
  if (!activity.length) return <span id="aiBusy" className="pill busy" hidden />;
  const a = activity[0], t = Math.max(0, serverNow() - a.since);
  const what = a.what === "AI pilot look" ? "Pilot looking" : "Analyzing";
  const text = [what, modelName(a.model), t.toFixed(1) + " s"].filter(Boolean).join(" · ") + (t >= 10 ? " · slow response" : "") + (activity.length > 1 ? ` · +${activity.length - 1}` : "");
  const title = activity.map((x) => `${x.what}: ${modelName(x.model) || "model"}, ${Math.max(0, serverNow() - x.since).toFixed(1)} s`).join("\n");
  return <span id="aiBusy" className={"pill busy" + (t >= 5 ? " warn" : "")} title={title}><span className="txt">{text}</span><i className="shim" /></span>;
}

const Chips = memo(function Chips() {
  const s = useStore(bridgeStore, (b) => b.state);
  const ms = useStore(bridgeStore, (b) => b.ms);
  const lost = useStore(bridgeStore, (b) => b.lost);
  const seq = useStore(seqStore, (x) => x.st);
  const pilot = useStore(pilotStore, (x) => x.pill);
  const mem = useStore(mapStore, (m) => m.mem);
  const [switching, setSwitching] = useState(false);
  if (!s && !lost) return <span className="pill">connecting…</span>;
  const r = s?.robot || {};
  const rpy = r.rpy || [0, 0, 0], tilt = Math.max(Math.abs(rpy[0]), Math.abs(rpy[1])), maxTilt = (s?.limits && s.limits.max_tilt) || 0.6;
  const arms = s?.arms || {};
  const isSim = r.backend === "sim";
  const toggleBackend = async () => {
    if (switching) return;
    setSwitching(true);
    try {
      const target = isSim ? "webrtc" : "sim";
      const res = await post("/api/backend", { backend: target });
      if (res && res.backend) refreshWorld();
    } finally {
      setSwitching(false);
    }
  };
  return (
    <>
      <Chip id="backend" text={r.backend || "…"} />
      <button
        id="backendSwitch"
        type="button"
        className="pill cursor-pointer border border-white/15 hover:bg-white/15"
        disabled={switching}
        title={isSim ? "Switch from simulator to real R1 robot over Wi-Fi" : "Switch from real robot to simulator"}
        onClick={toggleBackend}
      >
        {switching ? "switching…" : isSim ? "⇄ Switch to Robot" : "⇄ Switch to Sim"}
      </button>
      <Chip id="conn" text={lost ? "bridge not responding" : s.fallen ? "TIPPED" : r.connected ? "connected" : "no state"}
        cls={lost || s.fallen || !r.connected ? "bad" : "ok"} />
      <Battery id="battery" />
      <Chip id="mode" text={"mode " + (r.mode ?? r.fsm_id ?? "?")} cls={r.mode === "locomotion" ? "ok" : ""} />
      <Chip id="armsPill" text={lost ? "arms: unknown" : arms.blocked_by ? `arms stopped: ${arms.blocked_by} too close` : arms.active ? `arms: bridge ${(arms.weight * 100) | 0}%` : "arms: robot"}
        cls={lost || arms.blocked_by ? "bad" : arms.active ? "ok" : ""} />
      <Chip id="att" title="Body roll and pitch" text={`roll ${(rpy[0] * 57.3).toFixed(0)}° pitch ${(rpy[1] * 57.3).toFixed(0)}°`}
        cls={tilt > maxTilt ? "bad" : tilt > maxTilt * 0.6 ? "warn" : ""} />
      <Chip id="lat" title="Round trip to the bridge" text={ms == null ? "link lost" : `link ${ms} ms`} cls={ms == null || ms > 800 ? "bad" : ms > 250 ? "warn" : "ok"} />
      <Chip id="seqPill" hidden={!seq?.running} text={seq?.running ? `sequence step ${seq.step}/${seq.total}` : ""} cls="ok" />
      <Chip id="pilotPill" hidden={!pilot} text={pilot || ""} />
      <Chip id="recPill" hidden={!mem?.recording} text={`REC · ${mem?.frames || 0} frames`} />
      <AiBusy />
    </>
  );
});

export function TopBar() {
  const clean = useStore(uiStore, (u) => u.clean);
  const drawer = useStore(uiStore, (u) => u.drawer);
  return (
    <header id="topbar">
      <div className="chips">
        <span className="brand">
          {/* the Proptonomy mark (brand-proptonomy, "Icon Inverted"): pillar, roof and the spark */}
          <svg width="16" height="16" viewBox="0 0 62 62" aria-hidden>
            <rect width="19.2" height="61.5" rx="1.5" fill="currentColor" />
            <path d="M61.5 26.9C61.5 46 46 61.5 26.9 61.5V34.6C26.9 15.5 42.4 0 61.5 0Z" fill="currentColor" />
            <circle cx="43.8" cy="16.9" r="6.15" fill="var(--color-background)" />
          </svg>
          R1
        </span>
        <Chips />
      </div>
      <div className="tools">
        <span id="overlayTools" />
        <button id="drawerToggle" type="button" className="tool" aria-expanded={drawer && !clean} aria-controls="drawer" aria-label="Sequence and state"
          onClick={() => setDrawer(!drawer || clean)}>
          <Code2 size={16} strokeWidth={1.75} aria-hidden /><span className="lbl">Sequence</span>
        </button>
        <button id="hideToggle" type="button" className="tool" aria-pressed={clean} aria-label="Hide or show the HUD (H)" title="Hide or show the HUD (H)"
          onClick={() => setClean(!clean)}>
          {clean ? <EyeOff size={16} strokeWidth={1.75} aria-hidden /> : <Eye size={16} strokeWidth={1.75} aria-hidden />}
          <span className="lbl" id="hideLabel">{clean ? "Show HUD" : "Hide HUD"}</span><kbd>H</kbd>
        </button>
      </div>
    </header>
  );
}
