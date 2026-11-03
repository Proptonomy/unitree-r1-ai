// The Telemetry card, top right over the map: the robot's own state as slim meters, after the teleop game's hand
// cards. Everything here is read from /api/state: the body's tilt (#att) against the bridge's max_tilt with a small
// attitude ball, its measured speed and turn rate (robot.odom, when the bridge has odometry) against the walk limits, CPU/RAM
// (#sysload), who holds the arms (#armsPill), and the odometry pose. Display only; it stays when H hides the HUD.
import { bridgeStore } from "../lib/bridge";
import { useStore } from "../lib/store";
import { SysLoad } from "./TopBar";

const fin = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const DEG = 57.2958;

/** label, bar, value. Signed meters grow from the centre (left of it for negative values). */
function Meter({ label, value, frac, cls = "", signed, title }: { label: string; value: string; frac: number; cls?: string; signed?: boolean; title?: string }) {
  const f = Math.max(-1, Math.min(1, fin(frac) ? frac : 0));
  const style = signed ? { left: (f < 0 ? 50 + f * 50 : 50) + "%", width: Math.abs(f) * 50 + "%" } : { width: Math.abs(f) * 100 + "%" };
  return (
    <div className={"meter " + cls} title={title}>
      <span>{label}</span>
      <div className={"mbar" + (signed ? " signed" : "")}><i style={style} /></div>
      <b>{value}</b>
    </div>
  );
}

/** A small attitude indicator: the horizon tilts with roll and rises or falls with pitch. */
function Horizon({ roll, pitch, cls }: { roll: number; pitch: number; cls: string }) {
  const y = Math.max(-14, Math.min(14, pitch * DEG * 0.6));  // ~0.6 px per degree, clamped inside the ball
  return (
    <svg className={"horizon " + cls} width="44" height="44" viewBox="-22 -22 44 44" aria-hidden>
      <defs><clipPath id="hzClip"><circle r="20" /></clipPath></defs>
      <g clipPath="url(#hzClip)">
        <g transform={`rotate(${(-roll * DEG).toFixed(1)}) translate(0 ${y.toFixed(1)})`}>
          <rect x="-40" y="-40" width="80" height="40" className="sky" />
          <rect x="-40" y="0" width="80" height="40" className="ground" />
          <line x1="-40" x2="40" y1="0" y2="0" className="line" />
        </g>
      </g>
      <circle r="20.5" className="rim" />
      <path d="M-11 0h7l2 3 2-3h7" className="mark" />
    </svg>
  );
}

export function Telemetry() {
  const s = useStore(bridgeStore, (b) => b.state), lost = useStore(bridgeStore, (b) => b.lost);
  if (!s && !lost) return <aside id="telemetry" className="glass" aria-label="Robot telemetry"><div className="tsech"><span className="eyebrow">Telemetry</span></div><p className="hint m-0">Connecting…</p></aside>;
  const r = s?.robot || {}, lim = s?.limits || {};
  const rpy: number[] = Array.isArray(r.rpy) ? r.rpy : [0, 0, 0];
  const maxTilt = fin(lim.max_tilt) ? lim.max_tilt : 0.6;
  const tilt = Math.max(Math.abs(rpy[0] || 0), Math.abs(rpy[1] || 0));
  const tiltCls = tilt > maxTilt ? "bad" : tilt > maxTilt * 0.6 ? "warn" : "";
  const lvl = (v: number) => (Math.abs(v) > maxTilt ? "bad" : Math.abs(v) > maxTilt * 0.6 ? "warn" : "");
  const deg = (v: number) => `${(v * DEG).toFixed(0)}°`;
  const arms = s?.arms || {};
  const armsText = lost ? "arms: unknown" : arms.blocked_by ? `arms stopped: ${arms.blocked_by} too close` : arms.active ? `arms: bridge ${(arms.weight * 100) | 0}%` : "arms: robot";
  const armsCls = lost || arms.blocked_by ? "bad" : arms.active ? "ok" : "";
  const o = r.odom && fin(r.odom.vx) ? r.odom : null;
  const speed = o ? Math.hypot(o.vx, fin(o.vy) ? o.vy : 0) : 0;
  const name = r.backend === "sim" ? "Simulated R1" : r.profile === "r1air" ? "R1 AIR" : "R1";
  const status = lost ? "bad" : !r.connected || s?.fallen ? "bad" : r.moving ? "live" : "ok";
  return (
    <aside id="telemetry" className={"glass" + (lost ? " stale" : "")} aria-label="Robot telemetry">
      <div className="thead">
        <span className="tname"><i className={"led " + status} aria-hidden />{name}</span>
        <span className="tsub mono" title="The robot's FSM id">{r.fsm_id != null ? `fsm ${r.fsm_id}` : ""}</span>
      </div>
      <div id="att" role="img" aria-label={`Body roll ${deg(rpy[0] || 0)}, pitch ${deg(rpy[1] || 0)}; the bridge refuses to walk past ${deg(maxTilt)}`}
        title={`Body roll and pitch. The bridge refuses to walk past ${deg(maxTilt)}`} className={"tsec att " + tiltCls}>
        <Horizon roll={rpy[0] || 0} pitch={rpy[1] || 0} cls={tiltCls} />
        <div className="attm">
          <Meter label="roll" value={deg(rpy[0] || 0)} frac={(rpy[0] || 0) / maxTilt} cls={lvl(rpy[0] || 0)} signed />
          <Meter label="pitch" value={deg(rpy[1] || 0)} frac={(rpy[1] || 0) / maxTilt} cls={lvl(rpy[1] || 0)} signed />
        </div>
      </div>
      {o ? (
        <div className="tsec" id="motion" title={`Measured velocity (${o.source || "odometry"}) against the bridge's walk limits`}>
          <div className="tsech"><span className="eyebrow">Motion</span>
            <span className="tsub mono">{fin(o.x) && fin(o.y) ? `${o.x.toFixed(1)}, ${o.y.toFixed(1)} m` : ""}{fin(o.yaw) ? ` · ${Math.round(o.yaw * DEG)}°` : ""}</span>
          </div>
          {/* odometry velocity is in the odometry frame, not the body's: speed, not forward/sideways */}
          <Meter label="speed" value={`${speed.toFixed(2)} m/s`} frac={fin(lim.max_vx) && lim.max_vx > 0 ? speed / lim.max_vx : 0} />
          <Meter label="turn" value={`${Math.round((fin(o.wz) ? o.wz : 0) * DEG)} °/s`} frac={fin(o.wz) && fin(lim.max_wz) && lim.max_wz > 0 ? o.wz / lim.max_wz : 0} signed />
        </div>
      ) : null}
      <SysLoad />
      <div id="armsPill" className={"trow " + armsCls} title="Who holds the arms: the robot's own controller, or the bridge's arm stream">
        <i className="led" aria-hidden />{armsText}
      </div>
    </aside>
  );
}
