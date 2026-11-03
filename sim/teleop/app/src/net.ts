// The game's one WebSocket to sim/teleop/server.py (through Vite's proxy in dev). Message shapes: server.py's docstring.
import { HANDS, S, palmDown, type Frame, type Status } from "./state";

type Handlers = { scene: (m: any) => void; frame: (m: Frame) => void; status: (m: Status) => void; closed: () => void; welcome?: (m: any) => void };
export const me = { client: "" as string, name: "" as string };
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
    if (m.type === "welcome") {
      me.client = m.client;
      let name = ""; try { name = localStorage.getItem("teleop.name") || ""; } catch { /* private mode */ }
      me.name = name || m.name; if (name) send({ type: "hello", name });
      h.welcome?.(m);
    } else if (m.type === "scene") h.scene(m);
    else if (m.type === "frame") {
      const ack = (m.acks && me.client) ? m.acks[me.client] : m.ack;      // this page's own last applied action
      if (ack && sent.has(ack)) { lat.push(performance.now() - sent.get(ack)!); if (lat.length > 60) lat.shift(); sent.delete(ack); }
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
  // with claims: only this page's own hands (an unclaimed hand takes anyone's actions, so sending a hand this page
  // isn't driving would fight the player who is); without claims: both, as a single player
  const mine = HANDS.filter((s) => S.status?.claims?.[s]?.client === me.client && me.client);
  for (const s of mine.length ? mine : HANDS) { const t = S.tgt[s]; hands[s] = { pos: t.pos, quat: palmDown(s, t.yaw, t.roll), grip: t.grip, mode: t.mode }; }
  seq++; sent.set(seq, now); if (sent.size > 400) sent.delete(sent.keys().next().value!);
  send({ type: "action", seq, src: S.src, hands, ...(S.inputExtra ? { input: S.inputExtra } : {}) });
  lastSend = now; S.dirty = false;
}
export const sinceSend = (now: number) => now - lastSend;
export const latencyMs = () => (lat.length ? [...lat].sort((a, b) => a - b)[lat.length >> 1] : null);

export function claim(hands: string[]) { send({ type: "claim", hands }); }
export function hello(name: string) { me.name = name; try { localStorage.setItem("teleop.name", name); } catch { /* */ } send({ type: "hello", name }); }

export function cmd(type: "reset" | "save" | "discard", extra: object = {}) { send({ type, task: S.task, ...extra }); }
