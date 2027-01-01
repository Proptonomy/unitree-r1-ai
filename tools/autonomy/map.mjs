// The floor I have seen, as a map: where my middle can stand (free), where something stops me (blocked), and the rest (unknown). Positions in metres and degrees since the map began, felt through my legs.
const CELL = 0.05, RAD = Math.PI / 180, OFF = 2000, key = (i, j) => (i + OFF) * 4096 + j + OFF, cell = (v) => Math.round(v / CELL);
export const GLASS = 0.2, DOOR = 0.05; // so much further away I stay from a window, and from a door with a pane in it or a glass cabinet
export const BODY = 0.24, EASY = 0.45; // half my width with a little to spare; the room at my side I like to have
export const wrap = (a) => ((a + 180) % 360 + 360) % 360 - 180;
export class FloorMap {
  constructor() { this.x = 0; this.y = 0; this.a = 0; this.c = new Map(); this.panes = new Set(); this.doors = new Set(); }
  place(p) { this.x = p.x; this.y = p.y; this.a = p.a; return this; }
  turned(d) { this.a = wrap(this.a + d); }
  walked(m, drift = 0) { const h = (this.a + drift / 2) * RAD; for (let r = 0; r <= m; r += CELL / 2) { const k = key(cell(this.x + r * Math.cos(h)), cell(this.y + r * Math.sin(h))); this.c.set(k, -3); } // where I walked there is floor
    this.x += m * Math.cos(h); this.y += m * Math.sin(h); this.a = wrap(this.a + drift); }
  get(i, j) { return this.c.get(key(i, j)) || 0; } // above 0: something stands there; below 0: bare floor; 0: never seen
  // one look from above: f.things (5 cm squares) and f.bare (10 cm squares), [ahead, left] from where I stand
  look(f) {
    const c = Math.cos(this.a * RAD), s = Math.sin(this.a * RAD), votes = new Map(), at = (a, l) => key(cell(this.x + a * c - l * s), cell(this.y + a * s + l * c));
    for (const [a, l] of f.bare || []) for (const p of [-0.036, 0, 0.036]) for (const q of [-0.036, 0, 0.036]) votes.set(at(a * 0.1 + p, l * 0.1 + q), -1);
    for (const [a, l] of f.things || []) votes.set(at(a * 0.05, l * 0.05), 2);
    for (const [a, l] of f.panes || []) this.panes.add(at(a * 0.05, l * 0.05)); // things my mind calls glass
    for (const [a, l] of f.doors || []) this.doors.add(at(a * 0.05, l * 0.05));
    for (const [k, v] of votes) { const old = this.c.get(k) || 0; if (old < 9) this.c.set(k, Math.max(-3, Math.min(4, old + v))); } // 9 = glass, looking doesn't wipe it out
  }
  // my eyes outrank my memory: drop what I remember around me, so the next look decides
  forget(r) { for (const k of [...this.c.keys()]) { const i = Math.floor(k / 4096) - OFF, j = k % 4096 - OFF; if (this.c.get(k) > 0 && this.c.get(k) < 9 && Math.hypot(i * CELL - this.x, j * CELL - this.y) < r) this.c.delete(k); } }
  // glass my eyes can't measure but my mind sees: a wall across my way, so the plan goes round it
  wall(ahead, half = 0.4) { const c = Math.cos(this.a * RAD), s = Math.sin(this.a * RAD); for (let l = -half; l <= half; l += CELL / 2) this.c.set(key(cell(this.x + ahead * c - l * s), cell(this.y + ahead * s + l * c)), 9); }
  // is there room for me at a spot that I have seen or stood on? (used before a blind step backwards)
  fits(ahead) { const h = this.a * RAD, i = cell(this.x + ahead * Math.cos(h)), j = cell(this.y + ahead * Math.sin(h)), R = Math.ceil((BODY + GLASS) / CELL); let bare = false; for (let p = -R; p <= R; p++) for (let q = -R; q <= R; q++) { const v = this.get(i + p, j + q); if (v > 0 && Math.hypot(p, q) * CELL < BODY + (v >= 9 || this.panes.has(key(i + p, j + q)) ? GLASS : 0)) return false; if (v < 0 && Math.abs(p) < 2 && Math.abs(q) < 2) bare = true; } return bare; }
  // which way to face so that I can lie down backwards: bare floor I have really seen, 1.5 m behind me and 0.45 m in front, 0.8 m wide. Returns { deg from where I look, seen: share of that floor I know, spare: metres to the nearest thing } or null
  bed(back = 1.5, front = 0.45, half = 0.4) {
    let best = null; for (let d = -180; d < 180; d += 10) { const h = (this.a + d) * RAD, c = Math.cos(h), s = Math.sin(h); let n = 0, bare = 0, bad = false, spare = 9;
      for (let a = -back; a <= front && !bad; a += CELL) for (let l = -half; l <= half; l += CELL) { const v = this.get(cell(this.x + a * c - l * s), cell(this.y + a * s + l * c)), mine = Math.hypot(a, l) < 0.35; n++; if (v > 0 && !mine) { bad = true; break; } if (v < 0 || mine) bare++; }
      if (bad || bare / n < 0.8) continue;
      for (const [k, v] of this.c) if (v > 0) { const x = (Math.floor(k / 4096) - OFF) * CELL - this.x, y = (k % 4096 - OFF) * CELL - this.y, a = x * c + y * s, l = -x * s + y * c; const e = Math.hypot(Math.max(0, -back - a, a - front), Math.max(0, Math.abs(l) - half)); if (v >= 9 || this.panes.has(k)) { if (e < 0.4) { bad = true; break; } } if (Math.hypot(a, l) > 0.35) spare = Math.min(spare, e); }
      if (bad) continue; // never down beside glass
      const score = Math.min(spare, 0.5) + bare / n - Math.abs(d) / 1000; if (!best || score > best.score) best = { deg: d, seen: Math.round(bare / n * 100) / 100, spare: Math.round(spare * 100) / 100, score }; }
    return best;
  }
  // how far every square is from the nearest thing, up to half a metre
  room(lo, hi) {
    const W = hi[0] - lo[0] + 1, H = hi[1] - lo[1] + 1, d = new Float32Array(W * H).fill(11 * CELL);
    for (const [k, v] of this.c) { if (v <= 0) continue; const i = Math.floor(k / 4096) - OFF - lo[0], j = k % 4096 - OFF - lo[1], far = v >= 9 || this.panes.has(k) ? GLASS : this.doors.has(k) ? DOOR : 0, R = 10 + Math.round(far / CELL); for (let p = -R; p <= R; p++) for (let q = -R; q <= R; q++) { const x = i + p, y = j + q; if (x < 0 || y < 0 || x >= W || y >= H) continue; const e = Math.max(0, Math.hypot(p, q) * CELL - far), n = y * W + x; if (e < d[n]) d[n] = e; } }
    return { d, W, H };
  }
  // the cheapest way to a point. Closer than my body to a thing is as good as shut, unseen floor costs double. The goal moves to the nearest place where I can stand.
  plan(gx, gy) {
    const s = [cell(this.x), cell(this.y)], g0 = [cell(gx), cell(gy)], lo = [Math.min(s[0], g0[0]) - 40, Math.min(s[1], g0[1]) - 40], hi = [Math.max(s[0], g0[0]) + 40, Math.max(s[1], g0[1]) + 40], { d, W, H } = this.room(lo, hi), id = (i, j) => (j - lo[1]) * W + i - lo[0];
    let g = g0, best = Infinity; for (let p = -14; p <= 14; p++) for (let q = -14; q <= 14; q++) { const n = id(g0[0] + p, g0[1] + q); if (d[n] >= BODY + 0.03) { const e = Math.hypot(p, q) + (this.get(g0[0] + p, g0[1] + q) < 0 ? 0 : 4); if (e < best) { best = e; g = [g0[0] + p, g0[1] + q]; } } }
    const cost = (i, j) => { const r = d[id(i, j)]; return (r < BODY ? 60 : r < EASY ? 1 + (EASY - r) * 8 : 1) * (this.get(i, j) < 0 ? 1 : 2); };
    const N = W * H, dist = new Float64Array(N).fill(Infinity), from = new Int32Array(N).fill(-1), heap = [[0, s[0], s[1]]]; dist[id(...s)] = 0;
    const up = (e) => { let i = heap.push(e) - 1; while (i) { const p = (i - 1) >> 1; if (heap[p][0] <= e[0]) break; heap[i] = heap[p]; i = p; } heap[i] = e; }, pop = () => { const top = heap[0], e = heap.pop(); if (heap.length) { let i = 0; for (;;) { let c = 2 * i + 1; if (c >= heap.length) break; if (c + 1 < heap.length && heap[c + 1][0] < heap[c][0]) c++; if (heap[c][0] >= e[0]) break; heap[i] = heap[c]; i = c; } heap[i] = e; } return top; };
    while (heap.length) { const [e0, i, j] = pop(), me = id(i, j); if (e0 > dist[me]) continue; if (i === g[0] && j === g[1]) break;
      for (const [a, b, l] of [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, 1.42], [1, -1, 1.42], [-1, 1, 1.42], [-1, -1, 1.42]]) { const p = i + a, q = j + b; if (p < lo[0] || q < lo[1] || p > hi[0] || q > hi[1]) continue; const n = id(p, q), e = e0 + l * cost(p, q); if (e < dist[n]) { dist[n] = e; from[n] = me; up([e, p, q]); } } }
    const path = []; for (let n = id(...g); n !== -1; n = from[n]) path.push([n % W + lo[0], Math.floor(n / W) + lo[1]]); path.reverse();
    return { path: path.map(([i, j]) => [i * CELL, j * CELL]), cost: dist[id(...g)], shut: path.filter(([i, j]) => d[id(i, j)] < BODY && Math.hypot(i - s[0], j - s[1]) > 6).length, clear: (x, y) => { const i = cell(x), j = cell(y); return i < lo[0] || j < lo[1] || i > hi[0] || j > hi[1] ? 0 : d[id(i, j)]; } };
  }
  // the doorway on the way to a point: both posts, the middle between them and the straight line through. From the narrowest spot of the way; null when nothing there is narrower than a metre
  gate(gx, gy) {
    const { path, clear } = this.plan(gx, gy); let at = -1, r = 0.5; path.forEach(([x, y], i) => { const c = clear(x, y); if (Math.hypot(x - this.x, y - this.y) > 0.3 && c < r - 0.01) { r = c; at = i; } }); if (at < 0) return null;
    let last = at; while (last + 1 < path.length && clear(...path[last + 1]) <= r + 0.01) last++; const [px, py] = path[(at + last) >> 1], things = []; for (let i = -14; i <= 14; i++) for (let j = -14; j <= 14; j++) if (this.get(cell(px) + i, cell(py) + j) > 0) things.push([(cell(px) + i) * CELL, (cell(py) + j) * CELL]);
    const p0 = path[Math.max(0, at - 5)], p1 = path[Math.min(path.length - 1, last + 5)], go = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]), side = ([x, y]) => -(x - px) * Math.sin(go) + (y - py) * Math.cos(go), near = (l) => l.sort((a, b) => Math.hypot(a[0] - px, a[1] - py) - Math.hypot(b[0] - px, b[1] - py))[0], L = things.filter((t) => side(t) > 0.05), R = things.filter((t) => side(t) < -0.05); if (!L.length || !R.length) return null;
    let a = near(L), b = near(R); for (let n = 0; n < 4; n++) { const by = (o) => (p, q) => Math.hypot(p[0] - o[0], p[1] - o[1]) - Math.hypot(q[0] - o[0], q[1] - o[1]); const a2 = [...L].sort(by(b))[0], b2 = [...R].sort(by(a2))[0]; if (a2 === a && b2 === b) break; a = a2; b = b2; } // the two posts are the pair closest to each other
    const w = Math.hypot(a[0] - b[0], a[1] - b[1]); if (w < 0.4 || w > 1.1) return null; const nx = (a[1] - b[1]) / w, ny = -(a[0] - b[0]) / w, s = nx * Math.cos(go) + ny * Math.sin(go) < 0 ? -1 : 1; return { x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, nx: nx * s, ny: ny * s, wide: w };
  }
  // the first straight piece of that way: { deg from where I look, metres, room at its narrowest, left: metres of the whole way, shut: it leads through something }
  next(gx, gy, most = 1.0, direct = 0) { // direct: on a drawn curve (lap.mjs) go straight for the point ahead when the way there has this much room
    const { path, clear, shut } = this.plan(gx, gy), line = ([x, y]) => { const l = Math.hypot(x - this.x, y - this.y); let n = 1; for (let r = 0.15; r <= l; r += CELL / 2) n = Math.min(n, clear(this.x + (x - this.x) * r / l, this.y + (y - this.y) * r / l)); return n; };
    if (direct) { const n = line([gx, gy]), m = Math.hypot(gx - this.x, gy - this.y); if (n >= direct && m > 0.28) return { x: gx, y: gy, deg: Math.round(wrap(Math.atan2(gy - this.y, gx - this.x) / RAD - this.a)), metres: m, room: n, left: m, shut: false }; }
    let to = path[Math.min(path.length - 1, 4)], room = line(to), left = 0; for (let i = 1; i < path.length; i++) left += Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]);
    let own = 1; for (const p of path) { const l = Math.hypot(p[0] - this.x, p[1] - this.y); if (l > most) break; if (l > 0.15) own = Math.min(own, clear(...p)); if (l < 0.25) continue; const n = line(p); if (n >= BODY && (n >= Math.min(0.36, own - 0.04) || room < BODY)) { to = p; room = n; } } // a short cut only when it leaves as much room as the way itself: no corner is cut
    if (Math.hypot(to[0] - this.x, to[1] - this.y) < 0.26 && left > 0.3) { // so near that my legs call it arrived and stand still: the roomiest spot a real step away instead, or say how little room there is
      let best = null; for (const p of path) { const l = Math.hypot(p[0] - this.x, p[1] - this.y); if (l < 0.28) continue; if (l > 0.65) break; const n = line(p); if (!best || n > best.n + 0.01) best = { p, n }; } if (best) { to = best.p; room = best.n; } }
    return { x: to[0], y: to[1], deg: Math.round(wrap(Math.atan2(to[1] - this.y, to[0] - this.x) / RAD - this.a)), metres: Math.hypot(to[0] - this.x, to[1] - this.y), room, left, shut: shut > 0 };
  }
  draw(goal) { const ks = [...this.c.keys()].map((k) => [Math.floor(k / 4096) - OFF, k % 4096 - OFF]); if (!ks.length) return ''; const g = goal && [cell(goal[0]), cell(goal[1])], me = [cell(this.x), cell(this.y)], all = [...ks, me, ...(g ? [g] : [])], lim = (f, n) => all.reduce((m, k) => f(m, k[n]), all[0][n]), x0 = lim(Math.min, 0), x1 = lim(Math.max, 0), y0 = lim(Math.min, 1), y1 = lim(Math.max, 1), out = [];
    for (let i = x1; i >= x0; i -= 2) { let l = ''; for (let j = y1; j >= y0; j -= 2) { const near = (p) => p && Math.abs(p[0] - i) < 2 && Math.abs(p[1] - j) < 2, v = Math.max(this.get(i, j), this.get(i - 1, j), this.get(i, j - 1), this.get(i - 1, j - 1)); l += near(me) ? 'A' : near(g) ? 'X' : v > 0 ? '#' : this.get(i, j) < 0 ? '.' : ' '; } out.push(l.trimEnd()); } return out.join('\n'); }
}
// where the goal is, from the directions I saw it in: two looks from different places cross there
export class Goal {
  constructor() { this.rays = []; }
  saw(map, deg, metres) { const r = { x: map.x, y: map.y, a: wrap(map.a + deg), m: metres }, at = this.at(); if (at && Math.hypot(at[0] - map.x, at[1] - map.y) > 0.5 && Math.abs(wrap(Math.atan2(at[1] - map.y, at[0] - map.x) / RAD - r.a)) > 35) this.rays = []; this.rays.push(r); if (this.rays.length > 6) this.rays.shift(); }
  at() { const R = this.rays; if (!R.length) return null; const last = R[R.length - 1]; let a = 0, b = 0, c = 0, p = 0, q = 0, base = 0;
    for (const r of R) { const nx = -Math.sin(r.a * RAD), ny = Math.cos(r.a * RAD), d = nx * r.x + ny * r.y; a += nx * nx; b += nx * ny; c += ny * ny; p += nx * d; q += ny * d; base = Math.max(base, Math.abs(wrap(r.a - last.a))); }
    const det = a * c - b * b, along = (x, y) => (x - last.x) * Math.cos(last.a * RAD) + (y - last.y) * Math.sin(last.a * RAD); let m = last.m || 3;
    if (base > 12 && det > 0.01) { const e = along((c * p - b * q) / det, (a * q - b * p) / det); if (e > 0.4 && e < 7) m = e; }
    return [last.x + m * Math.cos(last.a * RAD), last.y + m * Math.sin(last.a * RAD)]; }
}
