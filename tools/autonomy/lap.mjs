// A lap around something, in one go: a curve round its corners, walked by flow.mjs, so people, touch, late pictures and glass stop me as always.
//   box: { near, far, right, left } metres from my middle at pose p: ahead to its near and far side, left to its right and left side (right/left may be negative)
//   room: how far my middle stays from each side { near, right, far, left }; way round: 'left' = the box stays on my left
const RAD = Math.PI / 180, STEP = 0.05;
export function ring(p, box, room = {}, { bend = 0.6, start = null, extra = 0.3 } = {}) {
  const o = { near: 0.6, right: 0.45, far: 0.6, left: 0.6, ...room }, x0 = box.near - o.near, x1 = box.far + o.far, y0 = box.right - o.right, y1 = box.left + o.left, r = Math.min(bend, (x1 - x0) / 2, (y1 - y0) / 2), pts = [];
  // counter-clockwise seen from above: ahead along the right side, left along the far side, back along the left side, and home along the near side
  const line = (a, b) => { const d = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(1, Math.round(d / STEP)); for (let i = 0; i < n; i++) pts.push([a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n]); };
  const arc = (cx, cy, from) => { const n = Math.max(2, Math.round(r * Math.PI / 2 / STEP)); for (let i = 0; i < n; i++) { const h = (from + 90 * i / n) * RAD; pts.push([cx + r * Math.cos(h), cy + r * Math.sin(h)]); } };
  line([x0 + r, y0], [x1 - r, y0]); arc(x1 - r, y0 + r, -90); line([x1, y0 + r], [x1, y1 - r]); arc(x1 - r, y1 - r, 0); line([x1 - r, y1], [x0 + r, y1]); arc(x0 + r, y1 - r, 90); line([x0, y1 - r], [x0, y0 + r]); arc(x0 + r, y0 + r, 180);
  const c = Math.cos(p.a * RAD), s = Math.sin(p.a * RAD), all = pts.map(([a, l]) => ({ x: p.x + a * c - l * s, y: p.y + a * s + l * c })), me = start || p; let k = 0; all.forEach((q, i) => { if (Math.hypot(q.x - me.x, q.y - me.y) < Math.hypot(all[k].x - me.x, all[k].y - me.y)) k = i; });
  const once = [...all.slice(k), ...all.slice(0, k)]; return new Lap([...once, ...once.slice(0, Math.round(extra / STEP))]);
}
// what flow.mjs asks of a way it knows: where I am on it, and the point `look` metres further on. It only goes forward along the way, so start and end may be the same place
export class Lap {
  constructor(way, look = 0.65) { this.way = way; this.look = look; this.i = 0; this.doors = []; this.length = way.length; }
  route() { return this; } fix(p) { return { x: p.x, y: p.y }; } back(q) { return [q.x, q.y]; } add() {} name() {} door() { return null; }
  follow(q) { let b = this.i, d = Infinity; for (let i = this.i; i < Math.min(this.way.length, this.i + 16); i++) { const e = Math.hypot(this.way[i].x - q.x, this.way[i].y - q.y); if (e < d) { d = e; b = i; } } this.i = b; const n = this.way.length - 1; return { at: this.way[Math.min(n, b + Math.round(this.look / STEP))], left: (n - b) * STEP, off: d }; }
}
// a worktop sticks out over its cupboard and my floor eyes don't see it: draw its edge into every look, so the way round is planned with my arms in mind
export function overhang(f, then, p, box) {
  if (f.why) return f; const c = Math.cos(p.a * RAD), s = Math.sin(p.a * RAD), C = Math.cos(then.a * RAD), S = Math.sin(then.a * RAD), more = [], put = (a, l) => { const x = p.x + a * c - l * s - then.x, y = p.y + a * s + l * c - then.y, u = x * C + y * S, v = -x * S + y * C; if (Math.hypot(u, v) < 2.5) more.push([Math.round(u / 0.05), Math.round(v / 0.05)]); };
  for (let a = box.near; a <= box.far; a += STEP) { put(a, box.right); put(a, box.left); } for (let l = box.right; l <= box.left; l += STEP) { put(box.near, l); put(box.far, l); } return { ...f, things: [...(f.things || []), ...more] };
}
// Glass I have measured. My quick mind also names glass it sees far away (31.12.2026: a garden door 3 m off, behind the island). Only when Pål has allowed it for this walk: an answer
// is excused when a pane I measured lies in that direction and every pane there is further than `far` from me. Glass I have not measured counts as always, and so does no answer.
export function measured(g, p, panes, far = 1.5) {
  if (!g.ok || !g.where.length) return g; const side = (d) => (Math.abs(d) <= 20 ? ['ahead'] : []).concat(d > 5 ? ['left'] : [], d < -5 ? ['right'] : []);
  const at = panes.map(([x, y]) => ({ m: Math.hypot(x - p.x, y - p.y), in: side((((Math.atan2(y - p.y, x - p.x) / RAD - p.a) + 540) % 360 + 360) % 360 - 180) }));
  return { ...g, where: g.where.filter((w) => { const there = at.filter((q) => q.in.includes(w)); return !there.length || there.some((q) => q.m <= far); }) };
}
// how near the way comes to a pane at its nearest, in metres
export const nearest = (way, panes) => Math.min(Infinity, ...way.flatMap((q) => panes.map(([x, y]) => Math.hypot(x - q.x, y - q.y))));
export const place = (p, [a, l]) => { const c = Math.cos(p.a * RAD), s = Math.sin(p.a * RAD); return [p.x + a * c - l * s, p.y + a * s + l * c]; };
