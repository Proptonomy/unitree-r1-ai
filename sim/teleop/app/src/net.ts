// The game's one WebSocket to sim/teleop/server.py (through Vite's proxy in dev). Message shapes: server.py's docstring.
import { HANDS, S, palmDown, type Frame, type Status } from "./state";

type Handlers = { scene: (m: any) => void; frame: (m: Frame) => void; status: (m: Status) => void; closed: () => void };
let ws: WebSocket | null = null;
let seq = 0;
const sent = new Map<number, number>();
const lat: number[] = [];
let lastSend = 0;
let stopped = false;

export function connect(h: Handlers) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "scene") h.scene(m);
    else if (m.type === "frame") {
      if (m.ack && sent.has(m.ack)) { lat.push(performance.now() - sent.get(m.ack)!); if (lat.length > 60) lat.shift(); }
      h.frame(m);
    } else if (m.type === "status") h.status(m);
  };
  ws.onclose = () => { h.closed(); if (!stopped) setTimeout(() => connect(h), 1500); };
}
// a hot update replaces this module: close the old socket so one page never holds two (duplicate actions)
import.meta.hot?.dispose(() => { stopped = true; ws?.close(); });

export function send(obj: object) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }

export function sendAction(now: number) {
  const hands: Record<string, object> = {};
  for (const s of HANDS) { const t = S.tgt[s]; hands[s] = { pos: t.pos, quat: palmDown(s, t.yaw, t.roll), grip: t.grip, mode: t.mode }; }
  seq++; sent.set(seq, now); if (sent.size > 400) sent.delete(sent.keys().next().value!);
  send({ type: "action", seq, src: S.src, hands, ...(S.inputExtra ? { input: S.inputExtra } : {}) });
  lastSend = now; S.dirty = false;
}
export const sinceSend = (now: number) => now - lastSend;
export const latencyMs = () => (lat.length ? [...lat].sort((a, b) => a - b)[lat.length >> 1] : null);

export function cmd(type: "reset" | "save" | "discard", extra: object = {}) { send({ type, task: S.task, ...extra }); }
