// Gestures (the robot's own list, from /api/state), taught motions (/api/taught), built-in routines
// (/api/performances "allowed"), mode buttons (/api/state "allow_modes"), and — behind the Rooted toggle —
// the unlocked R1 AIR capabilities: 22 firmware arm actions, custom 17-DOF YAML motion synthesis (Ro-Ro rowing,
// boxing combo, Viking cheer), and direct 100 Hz arm pose control (/api/arms).
import { useEffect, useRef, useState } from "react";
import { getJson, post } from "../lib/api";
import type { Json } from "../lib/api";
import { bridgeStore } from "../lib/bridge";
import { useStore } from "../lib/store";
import { setRootedUi, uiStore } from "../lib/ui";
import { Button, CardResizeHandles, useCardSizeStyle } from "../ui";

const chip = "btn";
const label = (n: string) => n.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

const ARM_POSE_PRESETS: { name: string; label: string; targets: Record<string, number> }[] = [
  {
    name: "row_reach",
    label: "Row reach",
    targets: {
      left_shoulder_pitch: -0.95, left_shoulder_roll: 0.2, left_shoulder_yaw: -0.15, left_elbow: 0.35,
      right_shoulder_pitch: -0.95, right_shoulder_roll: -0.2, right_shoulder_yaw: 0.15, right_elbow: 0.35,
    },
  },
  {
    name: "row_pull",
    label: "Row pull",
    targets: {
      left_shoulder_pitch: 0.35, left_shoulder_roll: 0.42, left_shoulder_yaw: -0.05, left_elbow: 1.45,
      right_shoulder_pitch: 0.35, right_shoulder_roll: -0.42, right_shoulder_yaw: 0.05, right_elbow: 1.45,
    },
  },
  {
    name: "boxing_guard",
    label: "Boxing guard",
    targets: {
      left_shoulder_pitch: -0.75, left_shoulder_roll: 0.25, left_shoulder_yaw: -0.35, left_elbow: -0.25,
      right_shoulder_pitch: -0.65, right_shoulder_roll: -0.25, right_shoulder_yaw: 0.35, right_elbow: -0.35,
    },
  },
  {
    name: "t_pose",
    label: "T-pose",
    targets: {
      left_shoulder_pitch: 0.0, left_shoulder_roll: 1.45, left_shoulder_yaw: 0.0, left_elbow: 1.5,
      right_shoulder_pitch: 0.0, right_shoulder_roll: -1.45, right_shoulder_yaw: 0.0, right_elbow: 1.5,
    },
  },
  {
    name: "victory",
    label: "Victory V",
    targets: {
      left_shoulder_pitch: -2.3, left_shoulder_roll: 0.45, left_shoulder_yaw: 0.0, left_elbow: 1.1,
      right_shoulder_pitch: -2.3, right_shoulder_roll: -0.45, right_shoulder_yaw: 0.0, right_elbow: 1.1,
    },
  },
  {
    name: "wheel_windup",
    label: "Wheel wind-up",
    targets: {
      left_shoulder_pitch: 0.2, left_shoulder_roll: 0.35, left_shoulder_yaw: 0.0, left_elbow: 1.1,
      right_shoulder_pitch: -1.7, right_shoulder_roll: -0.08, right_shoulder_yaw: 0.1, right_elbow: 0.65,
    },
  },
  {
    name: "wheel_pull",
    label: "Wheel pull-down",
    targets: {
      left_shoulder_pitch: 0.2, left_shoulder_roll: 0.35, left_shoulder_yaw: 0.0, left_elbow: 1.1,
      right_shoulder_pitch: 0.45, right_shoulder_roll: -0.45, right_shoulder_yaw: 0.15, right_elbow: 1.4,
    },
  },
  {
    name: "neutral",
    label: "Neutral",
    targets: {
      left_shoulder_pitch: 0.0, left_shoulder_roll: 0.15, left_shoulder_yaw: 0.0, left_elbow: 1.2,
      right_shoulder_pitch: 0.0, right_shoulder_roll: -0.15, right_shoulder_yaw: 0.0, right_elbow: 1.2,
    },
  },
];

function TaughtMotions({ refreshKey }: { refreshKey: number }) {
  const [list, setList] = useState<{ name: string; time?: number }[]>([]);
  const taughtPlaying = useStore(bridgeStore, (b) => b.state?.robot?.taught_playing);
  useEffect(() => {
    getJson("/api/taught").then((d) => {
      if (!d || !d.supported) return;
      if (Array.isArray(d.custom) && d.custom.length) {
        setList(d.custom);
      } else if (Array.isArray(d.names)) {
        setList(d.names.map((n: string) => ({ name: n })));
      }
    }).catch(() => {});
  }, [refreshKey]);
  if (!list.length) return null;
  return (
    <div id="taughtMotions" className="mt-2 border-t border-white/10 pt-2">
      <div className="mb-1.5 flex items-center justify-between text-xs">
        <span>
          <b>Recorded / Taught motions</b>{" "}
          <span className="text-default-500">
            {taughtPlaying
              ? `· ▶ playing ${taughtPlaying.name} (${taughtPlaying.elapsed_s}s / ${taughtPlaying.duration_s}s)`
              : "· click to play on 3D model (STOP ends)"}
          </span>
        </span>
      </div>
      <div className="flex flex-wrap gap-1.5" id="taughtBtns">
        {list.map((m) => {
          const active = taughtPlaying && taughtPlaying.name === m.name;
          return (
            <button
              key={m.name}
              type="button"
              className={chip + (active ? " primary" : "")}
              data-taught={m.name}
              title={m.time ? `Play ${m.name} (${m.time} s)` : `Play ${m.name}`}
              onClick={() => post("/api/taught/play", { name: m.name })}
            >
              {active ? "▶ " : ""}{m.name}{m.time ? ` · ${m.time}s` : ""}
            </button>
          );
        })}
      </div>
    </div>
  );
}

function Routines() {
  const [routines, setRoutines] = useState<Json>(null);
  const [pick, setPick] = useState<Json>(null);
  const noRef = useRef<HTMLButtonElement>(null);
  useEffect(() => { getJson("/api/performances").then((d) => { if (d && d.allowed && d.routines.length) setRoutines(d); }).catch(() => {}); }, []);
  const s = useStore(bridgeStore, (b) => b.state);
  const playing = s?.robot?.performing;
  const still = !!s && s.robot.mode === "stance" && !playing && !s.fallen && s.robot.connected;
  useEffect(() => { if (!still) setPick(null); }, [still]);
  useEffect(() => { if (pick) noRef.current?.focus({ preventScroll: true }); }, [pick]);
  if (!routines) return <div id="routines" hidden />;
  const playingLabel = playing && (routines.routines.find((r: Json) => r.name === playing) || {}).label;
  const note = playing ? `· playing ${playingLabel || playing}: STOP ends it` : still ? "· ready" : "· stand still first (Stand still, or L2 + UP on the remote)";
  return (
    <div id="routines" className="mt-2 border-t border-white/10 pt-2">
      <div className="mb-2 text-xs"><b>Routines</b> <span id="routineNote" className="text-default-500">{note}</span></div>
      <div className="flex flex-wrap gap-2" id="routineBtns">
        {routines.routines.map((r: Json) => (
          <button key={r.name} type="button" className={chip} data-routine={r.name} disabled={!still} onClick={() => setPick(r)}>{r.label}</button>
        ))}
      </div>
      {s?.allow_modes && (
        <div className="mt-2 flex flex-wrap gap-2" id="routineModes">
          <button type="button" className={chip} data-mode="stance" title="Stand still (Lock): routines start from here" onClick={() => post("/api/mode", { name: "stance" })}>Stand still</button>
          <button type="button" className={chip} data-mode="locomotion" title="Back to walking" onClick={() => post("/api/mode", { name: "locomotion" })}>Walk mode</button>
        </div>
      )}
      <div className="confirm" id="routineConfirm" role="group" aria-label="Confirm routine" hidden={!pick}>
        <span id="routineAsk">{pick ? `Start ${pick.label}? Needs ${routines.needs}. STOP asks it to stand still; the remote's L2 + B is the emergency stop.` : ""}</span>
        <Button id="routineNo" ref={noRef} onClick={() => setPick(null)}>Cancel</Button>
        <Button id="routineYes" variant="danger" onClick={async () => { const r = pick; setPick(null); if (r) await post("/api/perform", { name: r.name }); }}>Start</Button>
      </div>
    </div>
  );
}

function RootedCapabilities({ onCreated }: { onCreated: () => void }) {
  const [info, setInfo] = useState<Json>(null);
  const [showAllActions, setShowAllActions] = useState(false);
  const [lPitch, setLPitch] = useState(0.0);
  const [rPitch, setRPitch] = useState(0.0);
  const [elbow, setElbow] = useState(1.2);

  useEffect(() => {
    getJson("/api/rooted").then((d) => { if (d) setInfo(d); }).catch(() => {});
  }, []);

  const presets: { name: string; label: string; duration: number }[] = info?.yaml_presets || [
    { name: "ro_ro", label: "Ro, ro (Arm Rowing)", duration: 9.2 },
    { name: "boxing_combo", label: "Boxing Combo", duration: 3.8 },
    { name: "viking_cheer", label: "Viking Row & Cheer", duration: 6.2 },
  ];
  const unitreeActions: { name: string; id: number }[] = info?.unitree_actions || [];

  const sendSymmetricPose = (lp: number, rp: number, el: number) => {
    post("/api/arms", {
      targets: {
        left_shoulder_pitch: lp,
        left_shoulder_roll: 0.22,
        left_elbow: el,
        right_shoulder_pitch: rp,
        right_shoulder_roll: -0.22,
        right_elbow: el,
      },
      hold_s: 3.0,
    });
  };

  return (
    <div id="rootedPanel" className="mt-2 border-t border-white/10 pt-2">
      <div className="mb-1.5 text-xs">
        <b>Custom YAML motions</b> <span className="text-default-500">· 17-DOF keyframes (/unitree/etc/r1_arm_example/)</span>
      </div>
      <div className="flex flex-wrap gap-1.5" id="yamlPresetBtns">
        {presets.map((p) => (
          <button
            key={p.name}
            type="button"
            className={chip}
            data-yaml-preset={p.name}
            title={`Synthesize ${p.name}.yaml (${p.duration} s) and play`}
            onClick={async () => {
              const res = await post("/api/taught/create", { name: p.name });
              if (res) {
                onCreated();
                await post("/api/taught/play", { name: p.name });
              }
            }}
          >
            ⚡ {p.label} ({p.duration}s)
          </button>
        ))}
      </div>

      <div className="mt-2 border-t border-white/10 pt-2">
        <div className="mb-1.5 flex items-center justify-between text-xs">
          <span><b>100 Hz Arm SDK</b> <span className="text-default-500">· rt/arm_sdk direct poses (UDP 8891)</span></span>
          <button
            type="button"
            className="text-[11px] font-semibold text-amber-300 underline"
            onClick={() => post("/api/arms/release")}
          >
            Release arms now
          </button>
        </div>
        <div className="flex flex-wrap gap-1.5" id="armPresetBtns">
          {ARM_POSE_PRESETS.map((p) => (
            <button
              key={p.name}
              type="button"
              className={chip}
              data-arm-preset={p.name}
              onClick={() => post("/api/arms", { targets: p.targets, hold_s: 3.0 })}
            >
              {p.label}
            </button>
          ))}
        </div>
        <div className="mt-2 grid grid-cols-3 gap-2 text-[11px] text-default-400">
          <label className="flex flex-col gap-0.5">
            <span>L pitch ({lPitch.toFixed(1)})</span>
            <input
              type="range" min="-2.2" max="1.0" step="0.1" value={lPitch}
              onChange={(e) => { const v = +e.target.value; setLPitch(v); sendSymmetricPose(v, rPitch, elbow); }}
            />
          </label>
          <label className="flex flex-col gap-0.5">
            <span>R pitch ({rPitch.toFixed(1)})</span>
            <input
              type="range" min="-2.2" max="1.0" step="0.1" value={rPitch}
              onChange={(e) => { const v = +e.target.value; setRPitch(v); sendSymmetricPose(lPitch, v, elbow); }}
            />
          </label>
          <label className="flex flex-col gap-0.5">
            <span>Elbows ({elbow.toFixed(1)})</span>
            <input
              type="range" min="-0.4" max="1.6" step="0.1" value={elbow}
              onChange={(e) => { const v = +e.target.value; setElbow(v); sendSymmetricPose(lPitch, rPitch, v); }}
            />
          </label>
        </div>
      </div>

      {unitreeActions.length > 0 && (
        <div className="mt-2 border-t border-white/10 pt-2">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span><b>22 Firmware Arm Actions</b> <span className="text-default-500">· actions_list.yaml</span></span>
            <button type="button" className="text-[11px] underline text-default-400" onClick={() => setShowAllActions((v) => !v)}>
              {showAllActions ? "Hide" : `Show all (${unitreeActions.length})`}
            </button>
          </div>
          {showAllActions && (
            <div className="flex max-h-[120px] flex-wrap gap-1.5 overflow-y-auto" id="unitreeActionBtns">
              {unitreeActions.map((a) => (
                <button
                  key={a.name}
                  type="button"
                  className={chip}
                  data-unitree-action={a.name}
                  onClick={() => post("/api/arm-action", { name: a.name })}
                >
                  {label(a.name)}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function Acts() {
  const [names, setNames] = useState<string[] | null>(null);
  const [taughtRev, setTaughtRev] = useState(0);
  const rooted = useStore(uiStore, (u) => u.rooted);
  const sshReady = useStore(bridgeStore, (b) => !!b.state?.robot?.ssh_ready);

  useEffect(() => {
    // Sync UI rooted preference to backend on mount
    if (uiStore.get().rooted) {
      post("/api/rooted", { rooted: true }).catch(() => {});
    }
    return bridgeStore.subscribe(() => {
      const st = bridgeStore.get().state;
      if (st?.gestures) setNames((n) => n || st.gestures);
      // Auto-enable Rooted in UI when the backend detects root SSH on the connected robot
      if (st?.robot?.ssh_ready && st?.rooted && !uiStore.get().rooted) {
        setRootedUi(true);
      }
    });
  }, []);

  const toggleRooted = async () => {
    const next = !rooted;
    setRootedUi(next);
    await post("/api/rooted", { rooted: next });
  };

  const sizeStyle = useCardSizeStyle("actsPanel");

  return (
    <section style={sizeStyle} className={"card glass" + (sizeStyle?.height ? " resized-h" : "")} id="actsPanel" aria-label="Gestures">
      <CardResizeHandles id="actsPanel" />
      <div className="mb-2 flex items-center justify-between text-xs">
        <b>Gestures &amp; Actions</b>
        <button
          id="rootedToggle"
          type="button"
          aria-pressed={rooted}
          title="Unlock Rooted R1 capabilities (100 Hz Arm SDK, custom YAML motion synthesis, all 22 firmware arm actions)"
          onClick={toggleRooted}
          className={
            "rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition " +
            (rooted
              ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-300"
              : "border-white/15 bg-white/5 text-default-400 hover:bg-white/10")
          }
        >
          {rooted ? (sshReady ? "🔓 Rooted: ON (SSH)" : "🔓 Rooted: ON") : "🔒 Rooted: OFF"}
        </button>
      </div>
      <div id="gestures" className="flex flex-wrap gap-2">
        {(names || []).map((n) => <button key={n} type="button" className={chip} onClick={() => post("/api/gesture", { name: n })}>{label(n)}</button>)}
        <button id="release" type="button" className={chip + " !text-default-500"} onClick={() => post("/api/arms/release")}>Release arms</button>
      </div>
      <TaughtMotions refreshKey={taughtRev} />
      {rooted && <RootedCapabilities onCreated={() => setTaughtRev((r) => r + 1)} />}
      <Routines />
    </section>
  );
}
