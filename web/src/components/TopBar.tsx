// The top bar: one glass strip, as in the teleop game. The brand chip and what the robot is doing right now on the
// left, status pills (backend, link, battery, mode, what is driving the robot) in the middle, tools on the right.
// The robot's own telemetry (tilt, motion, CPU/RAM, arms) is on the Telemetry card (Telemetry.tsx).
// vision-overlay.js adds its own tools (Objects, Skeletons, Wave back, Me) into #overlayTools.
// Settings that are set once (floor rings, hide HUD, Wi-Fi) live behind the gear, not on the bar.
import { ArrowLeftRight, Atom, Box, Code2, Settings, Video } from "lucide-react";
import { memo, useEffect, useRef, useState } from "react";
import { getJson, post } from "../lib/api";
import type { Json } from "../lib/api";
import { bridgeStore, serverNow } from "../lib/bridge";
import { driveStore } from "../lib/drive";
import { mapStore, refreshWorld } from "../lib/maps";
import { pilotStore, seqStore } from "../lib/pilot";
import { useStore } from "../lib/store";
import { setClean, setDrawer, setRings, setView, setW3d, uiStore } from "../lib/ui";

function Chip({ id, text, cls, title, hidden }: { id: string; text: string; cls?: string; title?: string; hidden?: boolean }) {
  return <span id={id} className={"pill" + (cls ? " " + cls : "")} title={title} hidden={hidden}>{text}</span>;
}

// In the simulator the battery is a button: a click charges it to 100 % (POST /api/sim/charge). On the robot it is
// only an indicator.
export function Battery({ id, onVideo }: { id: string; onVideo?: boolean }) {
  const b = useStore(bridgeStore, (s) => s.battery);
  const lost = useStore(bridgeStore, (s) => s.lost);
  const isSim = useStore(bridgeStore, (s) => s.state?.robot?.backend === "sim");
  const [charging, setCharging] = useState(false);
  const pct = b && typeof b.percent === "number" ? Math.round(b.percent) : null;
  if (pct == null) return <span id={id} hidden />;
  const level = pct < 15 ? "bad" : pct <= 30 ? "warn" : "ok";
  const stale = lost || (b.age_s != null && b.age_s > 15);
  const label = `Battery ${pct}%` + (b.voltage_v != null ? `, ${b.voltage_v} V` : "")
    + (stale ? `, last update ${lost ? "before the link dropped" : b.age_s + " s ago"}` : "")
    + (pct < 10 ? ". The AI pilot won't walk below 10%" : "");
  const cls = (onVideo ? "batt vbatt pill " : "pill batt ") + level + (stale ? " stale" : "");
  const body = <>
    <span className="cell"><span className="fill" style={{ width: Math.max(6, Math.min(100, pct)) + "%" }} /></span>
    <span className="pct">{charging ? "charging…" : pct + "%" + (pct < 15 ? " · charge soon" : "")}</span>
  </>;
  if (!isSim) return <span id={id} role="img" aria-label={label} title={label} className={cls}>{body}</span>;
  const charge = async () => {
    setCharging(true);
    try { await post("/api/sim/charge"); } finally { setCharging(false); }  // the new level arrives with the next state
  };
  const simLabel = label + ". Simulator: click to charge to 100%";
  return <button type="button" id={id} aria-label={simLabel} title={simLabel} className={cls + " charge"} disabled={charging}
    onClick={charge}>{body}</button>;
}

// CPU and RAM of the robot (the bridge reads /proc over one ssh session every 2 s), or of this machine in the simulator,
// labelled "host" there. The robot's CPU already runs at a load of about 8 on 8 cores (docs/robot.md), so the meters
// colour by measured use: amber from 75 % CPU or 80 % RAM, red from 90 %. Detail (cores, load, processes) in the tooltip.
// Drawn on the Telemetry card: a bar per core, then a CPU and a RAM meter.
const fin = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const cpuLevel = (v: number | null) => (v == null ? "" : v >= 90 ? "bad" : v >= 75 ? "warn" : "ok");
const memLevel = (v: number | null) => (v == null ? "" : v >= 90 ? "bad" : v >= 80 ? "warn" : "ok");
export function SysLoad() {
  const l = useStore(bridgeStore, (s) => s.state?.sysload);
  const lost = useStore(bridgeStore, (s) => s.lost);
  if (!l) return <div id="sysload" hidden />;
  const host = l.source !== "robot";
  const cpu = fin(l.cpu_pct), mem = fin(l.mem_pct);
  const cores: (number | null)[] = Array.isArray(l.per_core) ? l.per_core.map(fin) : [];
  const levels = [cpuLevel(cpu), memLevel(mem)];
  const level = levels.includes("bad") ? "bad" : levels.includes("warn") ? "warn" : levels.includes("ok") ? "ok" : "";
  const stale = lost || !l.ok;
  const pct = (v: number | null) => (v == null ? "n/a" : Math.round(v) + "%");
  const gb = (mb: unknown) => (fin(mb) == null ? "?" : ((mb as number) / 1024).toFixed(1));
  const load: number[] = Array.isArray(l.load) ? l.load.map(fin).filter((v: number | null) => v != null) : [];
  const top: { name: string; pct: number }[] = Array.isArray(l.top) ? l.top.filter((p: Json) => fin(p?.pct) != null) : [];
  const title = [
    host ? `This machine's CPU ${pct(cpu)}, not the robot's: the simulator runs here` : `Robot CPU ${pct(cpu)}, read over one ssh session every 2 s`,
    load.length === 3 ? `Load average ${load.map((v) => v.toFixed(1)).join(" · ")} on ${l.ncpu ?? "?"} cores` + (host ? "" : " (about 8 is the robot's normal)") : "",
    cores.length ? "Per core: " + cores.map((v) => (v == null ? "?" : Math.round(v))).join(" ") + " %" : "",
    mem != null ? `RAM ${gb(l.mem_used_mb)} of ${gb(l.mem_total_mb)} GB used (${pct(mem)})` : "",
    top.length ? `Busiest processes over ${fin(l.top_window_s) ?? 10} s (% of one core):\n` + top.map((p) => `  ${p.name} ${Math.round(p.pct)}%`).join("\n") : "",
    lost ? "Last numbers before the link to the bridge dropped"
      : !l.ok ? (l.error ? `No data: ${l.error}. Retrying` : "Waiting for the first reading")
      : fin(l.age_s) != null ? `Updated ${l.age_s} s ago` : "",
  ].filter(Boolean).join("\n");
  const frac = (v: number | null) => Math.max(0, Math.min(100, v ?? 0)) + "%";
  return (
    <div id="sysload" role="img" aria-label={title} title={title} className={"tsec " + level + (stale ? " stale" : "")}>
      <div className="tsech"><span className="eyebrow">{host ? "Host load" : "Load"}</span>
        {cores.length ? (
          <span className="cores" aria-hidden>
            {cores.map((v, i) => <i key={i} className={cpuLevel(v)} style={{ height: Math.max(1, Math.round(((v ?? 0) / 100) * 12)) + "px" }} />)}
          </span>
        ) : null}
      </div>
      <div className={"meter " + cpuLevel(cpu)}><span>CPU</span><div className="mbar"><i style={{ width: frac(cpu) }} /></div><b>{pct(cpu)}</b></div>
      <div className={"meter " + memLevel(mem)}><span>RAM</span><div className="mbar"><i style={{ width: frac(mem) }} /></div><b>{pct(mem)}</b></div>
    </div>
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
  // the link's round trip rides on the connection chip; numbers keep a fixed width so the chips don't jump
  const connBad = lost || s.fallen || !r.connected || ms == null || ms > 800;
  return (
    <>
      <button id="backendSwitch" type="button" className="pill" disabled={switching} onClick={toggleBackend}
        title={isSim ? "Running the simulator. Click to switch to the real R1 robot over Wi-Fi" : "Running the real robot. Click to switch to the simulator"}>
        {switching ? "switching…" : r.backend || "…"}<ArrowLeftRight size={12} strokeWidth={2} aria-hidden />
      </button>
      {isSim ? <SceneSelect /> : null}
      <span id="conn" className={"pill " + (connBad ? "bad" : (ms ?? 0) > 250 ? "warn" : "ok")} title={ms == null ? "No round trip to the bridge" : `Round trip to the bridge: ${ms} ms`}>
        {lost ? "bridge not responding" : s.fallen ? "TIPPED" : !r.connected ? "no state" : ms == null ? "link lost"
          : <>connected · <span className="num" style={{ minWidth: "3ch" }}>{ms}</span> ms</>}
      </span>
      <Battery id="battery" />
      <Chip id="mode" text={"mode " + (r.mode ?? r.fsm_id ?? "?")} cls={r.mode === "locomotion" ? "ok" : ""} />
      <Chip id="seqPill" hidden={!seq?.running} text={seq?.running ? `sequence step ${seq.step}/${seq.total}` : ""} cls="ok" />
      <Chip id="pilotPill" hidden={!pilot} text={pilot || ""} />
      <span id="recPill" className="pill" hidden={!mem?.recording}>REC · <span className="num" style={{ minWidth: "4ch" }}>{mem?.frames || 0}</span> frames</span>
      <AiBusy />
    </>
  );
});

/** The gear: floor rings, hide HUD (also H), the 3D view's point size and the robot's Wi-Fi. Closes on a click outside or Escape. */
function SettingsMenu({ onWifi }: { onWifi: () => void }) {
  const clean = useStore(uiStore, (u) => u.clean);
  const rings = useStore(uiStore, (u) => u.rings);
  const size = useStore(uiStore, (u) => u.w3dSize);
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => { if (!root.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    addEventListener("pointerdown", away);
    addEventListener("keydown", esc);
    return () => { removeEventListener("pointerdown", away); removeEventListener("keydown", esc); };
  }, [open]);
  return (
    <span id="settingsWrap" ref={root}>
      <button id="settingsToggle" type="button" className="tool" aria-expanded={open} aria-haspopup="menu" aria-label="Settings" title="Settings"
        onClick={() => setOpen(!open)}>
        <Settings size={16} strokeWidth={1.75} aria-hidden />
      </button>
      {open ? (
        <div id="settingsMenu" className="glass" role="menu">
          <button type="button" role="menuitemcheckbox" aria-checked={rings} id="ringsToggle" onClick={() => setRings(!rings)}>
            <span className="check" aria-hidden>{rings ? "✓" : ""}</span>Floor rings at 1 m and 2 m
          </button>
          <button type="button" role="menuitemcheckbox" aria-checked={clean} id="hideToggle" onClick={() => setClean(!clean)}>
            <span className="check" aria-hidden>{clean ? "✓" : ""}</span>Hide HUD<kbd>H</kbd>
          </button>
          <label className="row" id="w3dSizeRow">
            <span className="check" aria-hidden />3D point size
            <input type="range" id="w3dSize" min={1} max={8} step={0.5} value={size} aria-label="3D view point size"
              onChange={(e) => setW3d({ w3dSize: Number(e.target.value) })} />
          </label>
          <button type="button" role="menuitem" id="wifiToggle" onClick={() => { setOpen(false); onWifi(); }}>
            <span className="check" aria-hidden />Robot Wi-Fi…
          </button>
        </div>
      ) : null}
    </span>
  );
}

/** What is moving the robot right now, in words: the alarm, the pilot's goal, a sequence, the keys held, or nothing. */
function Task() {
  const s = useStore(bridgeStore, (b) => b.state), lost = useStore(bridgeStore, (b) => b.lost);
  const pilot = useStore(pilotStore, (p) => p.st), seq = useStore(seqStore, (x) => x.st);
  const drive = useStore(driveStore, (d) => d.text), pad = useStore(driveStore, (d) => d.gamepad);
  const r = s?.robot || {};
  const [text, cls] = lost ? ["Bridge not responding", "bad"] : !s ? ["Connecting…", ""] : s.fallen ? ["Tipped over", "bad"]
    : !r.connected ? ["No robot state", "bad"]
    : pilot?.running ? [`${pilot.mode === "find" ? "Find" : pilot.mode === "roam" ? "Explore" : "Walk to"} “${pilot.goal || ""}”`, "live"]
    : seq?.running ? [`Sequence · step ${seq.step} of ${seq.total}`, "live"]
    : r.performing ? [`Routine · ${String(r.performing).replace(/_/g, " ")}`, "live"]
    : drive !== "idle" ? [`Manual · ${drive}`, "live"]
    : [pad ? "Manual · gamepad ready" : "Manual · standing by", ""];
  return <span id="task" className={cls} title={text}>{text}</span>;
}

export function TopBar() {
  const clean = useStore(uiStore, (u) => u.clean);
  const drawer = useStore(uiStore, (u) => u.drawer);
  const view = useStore(uiStore, (u) => u.view);
  const [wifiOpen, setWifiOpen] = useState(false);
  return (
    <header id="topbar" className="glass">
      <span className="brand">
        <span className="logo">
          {/* the Proptonomy mark (brand-proptonomy, "Icon Inverted"): pillar, roof and the spark */}
          <svg width="12" height="12" viewBox="0 0 62 62" aria-hidden>
            <rect width="19.2" height="61.5" rx="1.5" fill="currentColor" />
            <path d="M61.5 26.9C61.5 46 46 61.5 26.9 61.5V34.6C26.9 15.5 42.4 0 61.5 0Z" fill="currentColor" />
            <circle cx="43.8" cy="16.9" r="6.15" fill="var(--color-primary)" />
          </svg>
          R1
        </span>
        <span className="sep" aria-hidden />
        <Task />
      </span>
      <div className="chips">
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
        {/* a new tab, not an iframe: the sim needs cross-origin isolation (COOP/COEP), which embedding would break */}
        <a id="physicsLink" className="tool" href={`${location.protocol}//${location.hostname}:5196/`} target="_blank" rel="noopener"
          title="Physics sim: MuJoCo running Unitree's own policies, following the bridge (scripts/robot.sh physics)">
          <Atom size={16} strokeWidth={1.75} aria-hidden /><span className="lbl">Physics</span>
        </a>
        <button id="drawerToggle" type="button" className="tool" aria-expanded={drawer && !clean} aria-controls="drawer" aria-label="Sequence and state"
          onClick={() => setDrawer(!drawer || clean)}>
          <Code2 size={16} strokeWidth={1.75} aria-hidden /><span className="lbl">Sequence</span>
        </button>
        <SettingsMenu onWifi={() => setWifiOpen(true)} />
      </div>
      <WifiManager open={wifiOpen} onClose={() => setWifiOpen(false)} />
    </header>
  );
}
