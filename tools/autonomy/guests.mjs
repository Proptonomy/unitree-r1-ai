// Where everybody is, in the room and not only in the picture: a person I saw stays where they were when I turn away, and I know who came closer.
// Fed with the people my eyes find (sight.mjs) and where my body was when the picture was taken. Room coordinates in metres since my body woke up; + = left.
const RAD = Math.PI / 180, wrap = (a) => ((a + 180) % 360 + 360) % 360 - 180, NOISE = 1.5, KEEP = 45000, VIEW = 60;
export class Guests {
  constructor(now = Date.now) { this.now = now; this.all = []; this.n = 0; this.last = 0; }
  // seen: [{ left (degrees), metres (null = unknown), face, sure (metres of error) }], p: { x, y, a } at that moment, at: when
  see(seen, p, at = this.now()) {
    if (!p || at <= this.last) return; this.last = at;
    for (const g of this.all) { const dt = Math.min(2, (at - g.t) / 1000); if (dt > 0) { g.x += g.vx * dt; g.y += g.vy * dt; const f = Math.exp(-dt / 0.8); g.vx *= f; g.vy *= f; g.var = Math.min(4, g.var + (NOISE * dt) ** 2 * 0.25 + 0.02 * dt); g.t = at; } }
    const free = new Set(this.all), pairs = [];
    seen.forEach((s, i) => { for (const g of this.all) { const d = this.from(p, g), off = Math.abs(wrap(s.left - d.left)), far = s.metres ? Math.abs(s.metres - d.metres) : 0; const cost = off / (8 + 25 * Math.sqrt(g.var) / Math.max(0.6, d.metres)) + far / (0.5 + Math.sqrt(g.var) + 0.15 * d.metres); if (cost < 2.2) pairs.push({ i, g, cost }); } });
    pairs.sort((a, b) => a.cost - b.cost); const taken = new Set();
    for (const { i, g } of pairs) { if (taken.has(i) || !free.has(g)) continue; taken.add(i); free.delete(g); this.fit(g, seen[i], p, at); }
    seen.forEach((s, i) => { if (taken.has(i)) return; const m = s.metres || 2, h = (p.a + s.left) * RAD; this.all.push({ id: ++this.n, x: p.x + m * Math.cos(h), y: p.y + m * Math.sin(h), vx: 0, vy: 0, var: s.metres ? 0.1 : 1, t: at, first: at, seen: at, n: 1, missed: 0, face: s.face }); });
    // someone I should see and don't, three pictures long, has left that place
    for (const g of free) { const d = this.from(p, g); if (Math.abs(d.left) < VIEW - 8 && d.metres > 0.5 && d.metres < 5) { if (++g.missed > (g.n > 3 ? 8 : 2)) g.gone = true; } }
    this.all = this.all.filter((g) => !g.gone && at - g.seen < KEEP);
  }
  fit(g, s, p, at) {
    const d = this.from(p, g), m = s.metres || d.metres, h = (p.a + s.left) * RAD, zx = p.x + m * Math.cos(h), zy = p.y + m * Math.sin(h), r = ((s.metres ? 0.12 * m : 0.7) ** 2) + 0.01, k = g.var / (g.var + r), dt = Math.max(0.15, (at - g.seen) / 1000);
    let ex = zx - g.x, ey = zy - g.y; g.x += k * ex; g.y += k * ey; // a direction alone says nothing about coming closer: speed towards me is only learnt from distances
    if (dt < 1.5) { const v = s.metres ? 0.6 * k + 0.1 : 0.35 * k; g.vx = Math.max(-1.5, Math.min(1.5, g.vx + v * ex / dt)); g.vy = Math.max(-1.5, Math.min(1.5, g.vy + v * ey / dt)); } g.var *= 1 - k; g.var = Math.max(g.var, 0.01); g.seen = at; g.missed = 0; g.n++; g.face = s.face; if (s.face) g.faced = at;
  }
  from(p, g) { return { left: wrap(Math.atan2(g.y - p.y, g.x - p.x) / RAD - p.a), metres: Math.hypot(g.x - p.x, g.y - p.y) }; }
  // everybody I believe in, seen from here, nearest first
  around(p) { return this.all.filter((g) => g.n >= 3).map((g) => ({ id: g.id, ...this.from(p, g), ago: this.now() - g.seen, face: g.face, coming: this.speed(p, g) })).sort((a, b) => a.metres - b.metres); }
  speed(p, g) { const d = Math.hypot(g.x - p.x, g.y - p.y) || 1; return -((g.x - p.x) * g.vx + (g.y - p.y) * g.vy) / d; } // metres per second towards me
  // may I walk `far` metres in direction `deg`? I take my space, people mind themselves, but I walk into nobody, and not through a talk between two people
  mayWalk(p, deg, far, { room = 0.6, ahead = 0.9 } = {}) {
    const h = (p.a + deg) * RAD, c = Math.cos(h), s = Math.sin(h), near = this.around(p).filter((g) => g.ago < 15000); let go = far, why = '';
    for (const g of near) { const a = g.metres * Math.cos((g.left - deg) * RAD), l = g.metres * Math.sin((g.left - deg) * RAD); if (a <= 0) continue; const keep = Math.abs(l) < 0.35 ? ahead : room; if (Math.abs(l) < keep) { const at = a - Math.sqrt(Math.max(0, keep * keep - l * l)); if (at < go) { go = Math.max(0, at); why = `someone is ${g.metres.toFixed(1)} m away, ${Math.abs(Math.round(g.left))} degrees to my ${g.left > 0 ? 'left' : 'right'}`; } } }
    for (let i = 0; i < near.length; i++) for (let j = i + 1; j < near.length; j++) { const P = this.spot(p, near[i]), Q = this.spot(p, near[j]); if (Math.hypot(P[0] - Q[0], P[1] - Q[1]) > 2.2) continue; const t = cross(p, [c, s], P, Q); if (t !== null && t - 0.5 < go) { go = Math.max(0, t - 0.5); why = 'two people stand there together'; } }
    return { go: Math.round(go * 100) / 100, why };
  }
  spot(p, g) { const h = (p.a + g.left) * RAD; return [p.x + g.metres * Math.cos(h), p.y + g.metres * Math.sin(h)]; }
}
function cross(p, [c, s], P, Q) { const ex = Q[0] - P[0], ey = Q[1] - P[1], det = c * -ey + s * ex; if (Math.abs(det) < 1e-6) return null; const bx = P[0] - p.x, by = P[1] - p.y, t = (bx * -ey + by * ex) / det, u = (c * by - s * bx) / det; return t > 0 && u > 0 && u < 1 ? t : null; }
