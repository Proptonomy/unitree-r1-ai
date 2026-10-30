// The status bar: telemetry chips on the left (link, battery, mode, tilt, what is driving the robot right now),
// tools on the right. vision-overlay.js adds its own tools (Objects, Skeletons, Wave back, Me) into #overlayTools.
import { Box, CircleDashed, Code2, Eye, EyeOff, Video, Wifi } from "lucide-react";
import { memo, useEffect, useState } from "react";
import { getJson, post } from "../lib/api";
import type { Json } from "../lib/api";
import { bridgeStore, serverNow } from "../lib/bridge";
import { mapStore, refreshWorld } from "../lib/maps";
import { pilotStore, seqStore } from "../lib/pilot";
import { useStore } from "../lib/store";
import { setClean, setDrawer, setRings, setView, uiStore } from "../lib/ui";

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

function WifiManager({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [data, setData] = useState<Json>(null);
  const [loading, setLoading] = useState(false);
  const [ssid, setSsid] = useState("");
  const [password, setPassword] = useState("");
  const [msg, setMsg] = useState("");

  const refresh = async () => {
    setLoading(true);
    try {
      const d = await getJson("/api/wifi");
      if (d) {
        setData(d);
        if (!ssid && d.ssid) setSsid(d.ssid);
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open) {
      setMsg("");
      refresh();
    }
  }, [open]);

  if (!open) return null;

  const connect = async (targetSsid: string, pass: string) => {
    setMsg(`Connecting robot to "${targetSsid}"…`);
    const r = await post("/api/wifi/connect", { ssid: targetSsid, password: pass });
    if (r && r.ok) {
      setMsg(r.note || "Triggered Wi-Fi switch on robot.");
      setTimeout(refresh, 6000);
    } else if (r && r.detail) {
      setMsg("Error: " + r.detail);
    }
  };

  const saved: string[] = data?.saved_networks || [];
  const nearby: { ssid: string; rssi: number }[] = data?.nearby_networks || [];

  return (
    <div id="wifiModal" className="glass fixed top-12 left-4 z-50 w-[340px] max-w-[calc(100vw-32px)] p-3 text-xs pointer-events-auto">
      <div className="mb-2 flex items-center justify-between">
        <b className="text-[13px]">Robot Wi-Fi Manager</b>
        <div className="flex gap-1">
          <button type="button" className="btn !h-6 !px-2 !text-[11px]" onClick={refresh} disabled={loading}>
            {loading ? "Scanning…" : "Refresh"}
          </button>
          <button type="button" className="icon !h-6 !w-6" onClick={onClose} aria-label="Close Wi-Fi manager">✕</button>
        </div>
      </div>

      <div className="rounded-lg bg-black/35 p-2 ring-1 ring-white/10">
        {data?.robot_reachable ? (
          <>
            <div className="flex items-center justify-between">
              <span className="font-semibold text-emerald-300">● Connected: {data.ssid || "wlan0"}</span>
              <span className="font-mono text-[11px] text-default-400">{data.robot_ip}</span>
            </div>
            <div className="mt-1 flex items-center justify-between text-[11px] text-default-400">
              <span>{data.signal_dbm != null ? `Signal: ${data.signal_dbm} dBm` : "STA mode"}</span>
              <span className={data.autoconnect_service ? "text-emerald-400" : "text-amber-400"}>
                {data.autoconnect_service ? "✓ Auto-connect on boot: ON" : "Auto-connect: OFF"}
              </span>
            </div>
          </>
        ) : (
          <div className="text-default-400">
            Robot SSH not reachable on hotspot yet. When powered on, its boot service automatically joins your saved hotspot within ~15s.
          </div>
        )}
      </div>

      {saved.length > 0 && (
        <div className="mt-2.5">
          <div className="mb-1 text-[11px] font-semibold text-default-400">Saved on Robot (/unitree/etc/wifi/wpa/)</div>
          <div className="flex flex-wrap gap-1.5">
            {saved.map((s) => (
              <button
                key={s}
                type="button"
                className={"btn !h-7 !px-2.5 !text-[11px] " + (data?.ssid === s ? "primary" : "")}
                onClick={() => connect(s, "")}
                title="Switch robot to this saved network without re-entering password"
              >
                {data?.ssid === s ? "✓ " : ""}{s}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="mt-2.5 border-t border-white/10 pt-2">
        <div className="mb-1 text-[11px] font-semibold text-default-400">Add or Switch Wi-Fi Network</div>
        {nearby.length > 0 && (
          <select
            className="field mb-1.5 !h-7 w-full !text-xs"
            value=""
            onChange={(e) => { if (e.target.value) setSsid(e.target.value); }}
          >
            <option value="">Pick a nearby network…</option>
            {nearby.map((n) => (
              <option key={n.ssid} value={n.ssid}>{n.ssid} ({n.rssi} dBm)</option>
            ))}
          </select>
        )}
        <div className="flex flex-col gap-1.5">
          <input
            type="text"
            className="field !h-7 !text-xs"
            placeholder="Wi-Fi SSID (e.g. iPhone or office Wi-Fi)"
            value={ssid}
            onChange={(e) => setSsid(e.target.value)}
          />
          <div className="flex gap-1.5">
            <input
              type="password"
              className="field !h-7 flex-1 !text-xs"
              placeholder="Password (leave blank if saved)"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
            <button
              type="button"
              className="btn primary !h-7 !px-3 !text-xs"
              disabled={!ssid.trim()}
              onClick={() => connect(ssid.trim(), password)}
            >
              Connect
            </button>
          </div>
        </div>
      </div>

      {msg && <div className="mt-2 rounded bg-white/10 px-2 py-1 text-[11px] text-default-300">{msg}</div>}
    </div>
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

// The simulator's map: pick another scene file (simworld/scenes). Switching loads a fresh sim there (battery full,
// robot at the scene's start) and clears the robot's memory, since a map of the old scene means nothing in the new one.
function SceneSelect() {
  const [scenes, setScenes] = useState<{ name: string; title: string }[]>([]);
  const [current, setCurrent] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    getJson("/api/sim/scenes").then((r) => { if (r) { setScenes(r.scenes || []); setCurrent(r.current); } }).catch(() => {});
  }, []);
  if (!scenes.length) return null;
  const change = async (name: string) => {
    setBusy(true);
    try {
      const r = await post("/api/sim/scene", { name });
      if (r?.switched) { setCurrent(name); refreshWorld(); }
    } finally { setBusy(false); }
  };
  return (
    <select id="simScene" className="pill" value={current ?? ""} disabled={busy} title="Simulator map: switching resets the robot's memory"
      aria-label="Simulator map" onChange={(e) => change(e.target.value)}>
      {current == null ? <option value="">map…</option> : null}
      {scenes.map((x) => <option key={x.name} value={x.name}>{x.title}</option>)}
    </select>
  );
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
      {isSim ? <SceneSelect /> : null}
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
  const rings = useStore(uiStore, (u) => u.rings);
  const view = useStore(uiStore, (u) => u.view);
  const [wifiOpen, setWifiOpen] = useState(false);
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
        <button id="viewToggle" type="button" className="tool" aria-pressed={view === "third"}
          title="Switch between the camera (POV) and a 3rd-person 3D view of what the robot has built (V)"
          onClick={() => setView(view === "third" ? "pov" : "third")}>
          {view === "third" ? <Box size={16} strokeWidth={1.75} aria-hidden /> : <Video size={16} strokeWidth={1.75} aria-hidden />}
          <span className="lbl">{view === "third" ? "3rd person" : "POV"}</span><kbd>V</kbd>
        </button>
        <button id="ringsToggle" type="button" className="tool" aria-pressed={rings} title="Show where the floor is 1 m and 2 m from the robot"
          onClick={() => setRings(!rings)}>
          <CircleDashed size={16} strokeWidth={1.75} aria-hidden /><span className="lbl">1 m / 2 m</span>
        </button>
        <button id="wifiToggle" type="button" className="tool" aria-expanded={wifiOpen} title="Robot Wi-Fi Manager (switch networks, auto-connect on boot)"
          onClick={() => setWifiOpen((v) => !v)}>
          <Wifi size={16} strokeWidth={1.75} aria-hidden /><span className="lbl">Wi-Fi</span>
        </button>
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
      <WifiManager open={wifiOpen} onClose={() => setWifiOpen(false)} />
    </header>
  );
}
