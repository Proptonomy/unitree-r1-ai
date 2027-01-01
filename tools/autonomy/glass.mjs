// Never into glass. My quick mind looks at the picture before a walk of my own
// and says where there is glass I could walk into. It has to think first: without that it is faster but misses a window straight ahead (tested on 20 pictures). No clear answer counts as glass.
import { complete } from './model.mjs';
const ASK = `This is what a walking robot sees (very wide-angle camera, 1.1 m above the floor; the shape at the left edge is its own arm). It must never walk into glass. Which glass could it touch within its next two steps, about 1.5 metres: a glass door, a door with a glass strip, a window that reaches low, a glass wall, a mirror, a glass cabinet?
Not counted: glass behind a counter, table or island; glass further away; windows high in a wall; bottles, glasses, ovens and pictures.
Answer with one line and nothing else: none, or the directions of that glass, out of: left, ahead, right. Then in brackets what it is. Example: right (garden door)`;
const KIND = `This is what a walking robot sees (very wide-angle camera, 1.1 m above the floor; the shape at the left edge is its own arm). Which glass could it touch within its next two steps, about 1.5 metres?
Kinds: "window" = a window, a garden, terrace or balcony door, a sliding glass door, a glass wall, a mirror: anything with outdoors or a reflection behind the glass, also when you are not sure. "inner door" = a door between two rooms of the house with a pane in it, open or closed. "cabinet" = a glass cabinet.
Not counted: glass behind a counter, table or island; glass further away than 1.5 metres; windows high in a wall; bottles, glasses, ovens and pictures.
Answer with JSON only, [] for none: [{"where":"left" | "ahead" | "right","kind":"window" | "inner door" | "cabinet","what":"3 words"}]`;
const see = (picture, text) => [{ role: 'user', content: [{ type: 'image_url', image_url: { url: `data:image/jpeg;base64,${picture}` } }, { type: 'text', text }] }];
// where: glass that closes a whole direction. soft: an open kitchen door with a pane in it, or a glass cabinet: my floor check measures where its foot stands, so I pass beside it like beside other things, a little wider.
// Two questions at once. The first one alone decides whether there is glass; the second can only make a direction soft, and never one where it sees a window. No answer to the second: everything stays closed
export async function glass(picture, { ask = complete, ms = 5000 } = {}) {
  if (!picture) return { ok: false, where: ['left', 'ahead', 'right'], why: 'no fresh picture' };
  const kinds = (async () => { try { const { text } = await ask(see(picture, KIND), { maxTokens: 1500, temperature: 0, signal: AbortSignal.timeout(Math.min(ms, 2500)) }); const j = JSON.parse(text.slice(text.indexOf('['), text.lastIndexOf(']') + 1)); return Array.isArray(j) ? j : []; } catch { return []; } })();
  try {
    const { text } = await ask(see(picture, ASK), { maxTokens: 1500, temperature: 0, signal: AbortSignal.timeout(ms) });
    const t = text.toLowerCase().replace(/\(.*/s, ''), named = ['left', 'ahead', 'right'].filter((w) => t.includes(w));
    if (named.length) { const k = await kinds, window = (w) => k.some((g) => g.where === w && !['inner door', 'cabinet'].includes(g.kind)), other = (w) => k.some((g) => g.where === w && ['inner door', 'cabinet'].includes(g.kind));
      const soft = named.filter((w) => !window(w) && (other(w) || (w === 'ahead' && !k.some((g) => window(g.where)) && k.some((g) => g.kind === 'inner door')))); // an open door is often "ahead" for the one and "left" for the other
      return { ok: true, where: named.filter((w) => !soft.includes(w)), ...(soft.length ? { soft } : {}) }; }
    if (/\bnone\b/.test(t)) return { ok: true, where: [] };
    return { ok: false, where: ['left', 'ahead', 'right'], why: `unclear: ${text.slice(0, 40)}` };
  } catch (e) { return { ok: false, where: ['left', 'ahead', 'right'], why: `no answer about glass (${String(e.message || e).slice(0, 40)})` }; }
}
// Passing beside glass needs more room than passing beside a sofa: on 31.12.2026 I passed a glass cabinet with 25 cm to spare and touched it, or the post beside it. Metres from my middle to the glass:
export const SIDE = 0.45, NEARBY = 1.6, SOFT = 0.3; // SOFT: the same for an inner door or a cabinet, whose foot I can measure. A door frame 62 cm wide leaves 31
// (the first row of floor I can judge is 0.7 m ahead: nearer than that my camera has a blind patch in the middle, and only the things count)
// how much room there is on a side with glass, for the next `go` metres: up to the nearest thing, and no further than the floor I have really seen bare. Floor I haven't seen counts as glass.
export function beside(f, side, go) {
  const s = side === 'left' ? 1 : -1; let room = 9; for (const [a, l] of f.things || []) if (l * s > 0 && a * 0.05 > -0.1 && a * 0.05 < go + 0.4) room = Math.min(room, l * s * 0.05);
  const bare = new Set((f.bare || []).map(([a, l]) => `${a},${l * s}`)); let seen = false; for (let a = 7; a <= Math.max(seen ? 9 : 11, Math.round((go + 0.3) * 10)); a++) { let l = 0;
    // leaning back I only see the floor from 0.8 or 0.9 m on: a row with nothing in it at all, neither floor nor things, is one I can't see yet, not glass (1.1.2027: "glass left, 0 m" on open floor, twenty times in a row)
    if (!seen && a < 11 && ![-4, -3, -2, -1, 0, 1, 2, 3, 4].some((q) => bare.has(`${a},${q}`)) && !(f.things || []).some(([p, q]) => Math.round(p / 2) === a && Math.abs(q) < 10)) continue; seen = true; while (l < 9 && (bare.has(`${a},${l + 1}`) || bare.has(`${a},${l + 2}`))) l++; room = Math.min(room, l * 0.1); }
  return seen ? Math.round(room * 100) / 100 : 0;
}
// the same for a door or a cabinet: only what I measured
const foot = (f, side, go) => Math.min(9, ...(f.things || []).filter(([a, l]) => l * (side === 'left' ? 1 : -1) > 0 && a * 0.05 > -0.1 && a * 0.05 < go + 0.3).map(([, l]) => Math.abs(l) * 0.05));
// the furthest I may walk straight ahead without coming too near glass at my side; 0 = not at all
export function past(f, want) { for (const s of ['left', 'right']) if ((f.sides || []).includes(s)) while (want >= 0.2 && beside(f, s, want) < SIDE) want -= 0.1; for (const s of ['left', 'right']) if ((f.soft || []).includes(s)) while (want >= 0.2 && foot(f, s, want) < SOFT) want -= 0.1; return want < 0.2 ? 0 : want; }
// close the directions with glass in what the floor check answered
export function shut(f, g) {
  if (f.why) return f; const at = (w, d) => w === 'ahead' ? Math.abs(d) <= 20 : w === 'left' ? d > 5 : d < -5, within = (w) => (f.things || []).filter(([a, l]) => Math.hypot(a, l) * 0.05 < NEARBY && at(w, Math.atan2(l, a) * 180 / Math.PI));
  const soft = (g.soft || []).filter((w) => within(w).length > 2), where = [...g.where, ...(g.soft || []).filter((w) => !soft.includes(w))]; // soft, but I can't measure anything there: then it is glass like any other
  if (!where.length && !soft.length) return f; const on = (d) => where.some((w) => at(w, d)), beside_ = soft.flatMap(within);
  const fan = Object.fromEntries(Object.entries(f.fan || {}).map(([d, m]) => [d, on(Number(d)) ? Math.min(m, 0.3) : m])), ahead = where.includes('ahead');
  const near = (f.things || []).filter(([a, l]) => Math.hypot(a, l) * 0.05 < NEARBY && on(Math.atan2(l, a) * 180 / Math.PI)); // what stands in those directions counts as glass on my map
  return { ...f, fan, sides: where.filter((w) => w !== 'ahead'), panes: near, ...(soft.length ? { soft, doors: beside_ } : {}), free: ahead ? Math.min(f.free, 0.3) : f.free, ...(f.tight !== undefined && ahead ? { tight: 0.3 } : {}), ...(where.length ? { glass: where.join(' ') + (g.why ? ` (${g.why})` : '') } : {}) };
}
