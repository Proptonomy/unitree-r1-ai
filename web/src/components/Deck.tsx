// The deck: the AI chat bottom left and STOP at the bottom centre, plus the Robot card top left: the body figure, and
// under it the drive pad (folded until opened) with the live command readout on its header. On a phone the pad goes
// back to the left thumb beside STOP. STOP is never hidden: not by H, not by a drawer, not on a phone. Space is STOP
// everywhere except while typing (lib/drive.ts).
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, ChevronDown, RotateCcw, RotateCw, type LucideIcon } from "lucide-react";
import { useEffect } from "react";
import { errorStore } from "../lib/api";
import { driveStore, press, releaseKey, stopAll } from "../lib/drive";
import { attachBodyOrbit, redrawBody } from "../lib/maps";
import { useStore } from "../lib/store";
import { setBodyMode, setFolded, uiStore } from "../lib/ui";
import { Card, SegmentedControl } from "../ui";
import { AiPanel } from "./AiPanel";
import { useCanvas } from "./Maps";

const KEYS: [string, LucideIcon, string][] = [
  ["q", RotateCcw, "Turn left"], ["w", ArrowUp, "Forward"], ["e", RotateCw, "Turn right"],
  ["a", ArrowLeft, "Step left"], ["s", ArrowDown, "Back"], ["d", ArrowRight, "Step right"],
];

function Pad() {
  const keys = useStore(driveStore, (d) => d.keys);
  return (
    <div className="controls" id="pad" onContextMenu={(e) => e.preventDefault() /* a long press on a phone must not open a menu */}>
      {KEYS.map(([k, I, what]) => (
        <button key={k} type="button" className={"key" + (keys.includes(k) ? " on" : "")} data-k={k} title={`${what} (${k.toUpperCase()})`} aria-label={`${what} (${k.toUpperCase()})`}
          onPointerDown={() => press(k)} onPointerUp={() => releaseKey(k)} onPointerLeave={() => releaseKey(k)} onPointerCancel={() => releaseKey(k)}>
          <I strokeWidth={2} aria-hidden /><b>{k.toUpperCase()}</b>
        </button>
      ))}
    </div>
  );
}

function Cmd() {
  const text = useStore(driveStore, (d) => d.text), live = useStore(driveStore, (d) => d.keys.length > 0);
  const pad = useStore(driveStore, (d) => d.gamepad);
  return (
    <span id="cmd" className={live ? "live" : ""} aria-live="off"
      title={pad ? `Gamepad: ${pad}. Left stick walks and steps sideways, right stick turns, B / circle is STOP` : undefined}>
      <span className="dot" /><span id="cmdText">{pad && text === "idle" ? "gamepad ready" : text}</span>
    </span>
  );
}

/** Top left: the body figure, and the drive pad under it (folded until opened; the readout shows either way). */
function RobotCard() {
  const bodyMode = useStore(uiStore, (u) => u.bodyMode);
  const driveOpen = useStore(uiStore, (u) => u.folded.drive === false);
  const body = useCanvas("body", false);
  useEffect(() => attachBodyOrbit(body.current!), [body]);
  useEffect(() => { requestAnimationFrame(redrawBody); }, [bodyMode]);
  const head = (
    <SegmentedControl id="bodyViews" label="Body view" value={bodyMode} onChange={(v) => setBodyMode(v)} options={[
      { value: "3d", label: "3D", title: "3D Unitree R1 model (drag to orbit, double-click to reset)" },
      { value: "stick", label: "Stickman", title: "Full-body stickman with legs and arms" },
    ]} />
  );
  return (
    <Card id="drivePanel" fold="fig" title="Robot" titleTip="Drag the figure to rotate it in 3D, or switch to the full-body stickman" className="tile" head={head} label="Robot">
      <canvas id="body" ref={body} width={400} height={320} aria-label="3D model or full-body stick figure of the robot" />
      <div className="driveSec">
        <button type="button" id="driveFold" aria-expanded={driveOpen} aria-controls="driveBody" title={driveOpen ? "Hide the drive pad" : "Show the drive pad (Q W E / A S D drive either way)"}
          onClick={() => setFolded("drive", driveOpen)}>
          <span className="eyebrow">Drive</span><Cmd /><ChevronDown size={14} strokeWidth={1.75} aria-hidden className="chev" />
        </button>
        <div id="driveBody" hidden={!driveOpen}>
          <Pad />
          <div className="keyhint"><span>Hold to move</span><span><kbd>SPACE</kbd> stop</span></div>
        </div>
      </div>
    </Card>
  );
}

function Err() {
  const text = useStore(errorStore, (e) => e.text);
  return <div id="err" role="status">{text}</div>;
}

export function Deck() {
  return (
    <div id="deck">
      <div id="driveDock"><RobotCard /></div>
      <AiPanel />
      <div id="stopWrap">
        <Err />
        <button type="button" className="stop" id="stop" aria-label="Stop (space)" onClick={() => stopAll()}>STOP<kbd>SPACE</kbd></button>
      </div>
    </div>
  );
}
