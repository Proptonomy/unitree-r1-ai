// The ways I know. Every place I have walked through is a crumb; crumbs next to each other are linked, and places people name are pinned to the crumb where I stood.
// With them I go somewhere I have been without asking my mind where it is: my legs follow the crumbs, my eyes only look for what stands in the way.
// Room coordinates of my legs since my body woke up. They drift slowly, so a door I measure again (known gate, new gate) shifts them back.
const STEP = 0.4, NEAR = 0.55;
export class Trail {
  constructor() { this.at = []; this.links = new Map(); this.places = {}; this.doors = []; this.off = { x: 0, y: 0 }; this.last = null; }
  // a restart of the program puts my legs' zero somewhere new, but I still stand where I stood: same direction, other numbers
  save(p) { return { at: this.at, links: [...this.links].map(([i, s]) => [i, [...s]]), places: this.places, doors: this.doors, here: this.fix(p), when: Date.now() }; }
  load(o, p, old = 180000) { if (!o?.here || Date.now() - o.when > old) return false; this.at = o.at; this.links = new Map(o.links.map(([i, s]) => [i, new Set(s)])); this.places = o.places; this.doors = o.doors; this.off = { x: o.here.x - p.x, y: o.here.y - p.y }; this.last = null; return true; }
  link(i, j) { if (i === j) return; for (const [a, b] of [[i, j], [j, i]]) { if (!this.links.has(a)) this.links.set(a, new Set()); this.links.get(a).add(b); } }
  fix(p) { return { x: p.x + this.off.x, y: p.y + this.off.y }; } // from what my legs feel to the trail
  back(q) { return [q.x - this.off.x, q.y - this.off.y]; } // and back
  nearest(q, most = Infinity) { let best = -1, d = most; this.at.forEach((c, i) => { const e = Math.hypot(c.x - q.x, c.y - q.y); if (e < d) { d = e; best = i; } }); return best; }
  // called all the time with where I am. walked: my own legs brought me here (not carried, not lost)
  add(p, walked = true) {
    const q = this.fix(p), l = this.last === null ? null : this.at[this.last]; if (l && Math.hypot(l.x - q.x, l.y - q.y) < STEP) return;
    if (l && Math.hypot(l.x - q.x, l.y - q.y) > 1.5) walked = false;
    let i = this.nearest(q, 0.28); if (i < 0) { i = this.at.length; this.at.push(q); } if (walked && this.last !== null) this.link(this.last, i);
    this.last = i;
  }
  name(place, p) { this.last = null; const q = this.fix(p); let i = this.nearest(q, 0.3); if (i < 0) { i = this.at.length; this.at.push(q); const j = this.nearest2(q, i, 0.7); if (j >= 0) this.link(i, j); } this.last = i; this.places[tidy(place)] = i; }
  nearest2(q, not, most) { let best = -1, d = most; this.at.forEach((c, i) => { if (i === not) return; const e = Math.hypot(c.x - q.x, c.y - q.y); if (e < d) { d = e; best = i; } }); return best; }
  find(place) { const t = tidy(place), k = Object.keys(this.places); return this.places[k.find((x) => x === t) ?? k.find((x) => x.split(' ').some((w) => w.length > 3 && t.split(' ').includes(w)))] ?? null; }
  // the crumbs from here to a place, or null when I don't know a way
  route(p, place) {
    const to = this.find(place), from = this.nearest(this.fix(p), 1.2); if (to === null || from < 0) return null; const dist = new Map([[from, 0]]), prev = new Map(), open = new Set([from]);
    while (open.size) { let i = null; for (const j of open) if (i === null || dist.get(j) < dist.get(i)) i = j; open.delete(i); if (i === to) break; for (const j of this.links.get(i) || []) { const d = dist.get(i) + Math.hypot(this.at[i].x - this.at[j].x, this.at[i].y - this.at[j].y); if (d < (dist.get(j) ?? Infinity)) { dist.set(j, d); prev.set(j, i); open.add(j); } } }
    if (!dist.has(to)) return null; const way = [to]; while (way[0] !== from) way.unshift(prev.get(way[0])); return way.map((i) => ({ ...this.at[i] }));
  }
  // the point `look` metres further along the way than where I am now: { x, y (what my legs feel), left: metres to go }
  static ahead(way, q, look = 1.1) {
    let best = 0, d = Infinity; for (let i = 0; i < way.length; i++) { const e = Math.hypot(way[i].x - q.x, way[i].y - q.y) + i * 0.001; if (e < d) { d = e; best = i; } }
    let left = 0, at = null; for (let i = best, l = -0.0001; i < way.length; i++) { if (i > best) { const s = Math.hypot(way[i].x - way[i - 1].x, way[i].y - way[i - 1].y); left += s; l += s; } if (!at && (l >= look || i === way.length - 1)) at = way[i]; } return { at, left: left + Math.min(d, 1), off: d };
  }
  // a doorway measured again: when it is one I know, my legs have drifted by the difference
  door(g) { const q = this.fix(g), k = this.doors.find((d) => Math.hypot(d.x - q.x, d.y - q.y) < 0.6 && Math.abs(d.nx * g.nx + d.ny * g.ny) > 0.85); if (!k) { this.doors.push({ x: q.x, y: q.y, nx: g.nx, ny: g.ny, n: 1 }); return null; } const dx = k.x - q.x, dy = k.y - q.y; k.n++; this.off.x += 0.5 * dx; this.off.y += 0.5 * dy; return Math.hypot(dx, dy); }
}
const tidy = (t) => t.toLowerCase().replace(/\b(the|a|an|to|by|at|next|over|beside|near|in|into|my)\b/g, ' ').replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
