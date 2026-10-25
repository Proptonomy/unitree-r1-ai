// The deck: the drive pad (left thumb), the live command readout, and STOP (right thumb). STOP is never hidden:
// not by H, not by a drawer, not on a phone. Space is STOP everywhere except while typing (lib/drive.ts).
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, RotateCcw, RotateCw, type LucideIcon } from "lucide-react";
import { errorStore } from "../lib/api";
import { driveStore, press, releaseKey, stopAll } from "../lib/drive";
import { useStore } from "../lib/store";
import { Card } from "../ui";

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
  return <div id="cmd" className={"glass" + (live ? " live" : "")} aria-live="off"><span className="dot" /><span id="cmdText">{text}</span></div>;
}

function Err() {
  const text = useStore(errorStore, (e) => e.text);
  return <div id="err" role="status">{text}</div>;
}

export function Deck() {
  return (
    <div id="deck">
      <Card id="drivePanel" fold="drive" title="Drive" label="Drive pad">
        <Pad />
        <div className="keyhint"><span>Hold to move</span><span><kbd>SPACE</kbd> stop</span></div>
      </Card>
      <Cmd />
      <div id="stopWrap">
        <Err />
        <button type="button" className="stop" id="stop" aria-label="Stop (space)" onClick={() => stopAll()}>STOP<kbd>SPACE</kbd></button>
      </div>
    </div>
  );
}
