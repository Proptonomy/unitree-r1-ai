// Never into glass. My quick mind looks at the picture before a walk of my own
// and says where there is glass I could walk into. It has to think first: without that it is faster but misses a window straight ahead (tested on 20 pictures). No clear answer counts as glass.
import { complete } from './model.mjs';
const ASK = `This is what a walking robot sees (very wide-angle camera, 1.1 m above the floor; the shape at the left edge is its own arm). It must never walk into glass. Which glass could it touch within its next two steps, about 1.5 metres: a glass door, a door with a glass strip, a window that reaches low, a glass wall, a mirror, a glass cabinet?
Not counted: glass behind a counter, table or island; glass further away; windows high in a wall; bottles, glasses, ovens and pictures.
Answer with one line and nothing else: none, or the directions of that glass, out of: left, ahead, right. Then in brackets what it is. Example: right (garden door)`;
export async function glass(picture, { ask = complete, ms = 5000 } = {}) {
  if (!picture) return { ok: false, where: ['left', 'ahead', 'right'], why: 'no fresh picture' };
  try {
    const { text } = await ask([{ role: 'user', content: [{ type: 'image_url', image_url: { url: `data:image/jpeg;base64,${picture}` } }, { type: 'text', text: ASK }] }], { maxTokens: 1500, temperature: 0, signal: AbortSignal.timeout(ms) });
    const t = text.toLowerCase().replace(/\(.*/s, ''), where = ['left', 'ahead', 'right'].filter((w) => t.includes(w));
    if (where.length) return { ok: true, where }; if (/\bnone\b/.test(t)) return { ok: true, where: [] };
    return { ok: false, where: ['left', 'ahead', 'right'], why: `unclear: ${text.slice(0, 40)}` };
  } catch (e) { return { ok: false, where: ['left', 'ahead', 'right'], why: `no answer about glass (${String(e.message || e).slice(0, 40)})` }; }
}
// Passing beside glass needs more room than passing beside a sofa: on 31.12.2026 I passed a glass cabinet with 25 cm to spare and touched it, or the post beside it. Metres from my middle to the glass:
export const SIDE = 0.45, NEARBY = 1.6;
// (the first row of floor I can judge is 0.7 m ahead: nearer than that my camera has a blind patch in the middle, and only the things count)
// how much room there is on a side with glass, for the next `go` metres: up to the nearest thing, and no further than the floor I have really seen bare. Floor I haven't seen counts as glass.
export function beside(f, side, go) {
  const s = side === 'left' ? 1 : -1; let room = 9; for (const [a, l] of f.things || []) if (l * s > 0 && a * 0.05 > -0.1 && a * 0.05 < go + 0.4) room = Math.min(room, l * s * 0.05);
  const bare = new Set((f.bare || []).map(([a, l]) => `${a},${l * s}`)); for (let a = 7; a <= Math.max(9, Math.round((go + 0.3) * 10)); a++) { let l = 0; while (l < 9 && (bare.has(`${a},${l + 1}`) || bare.has(`${a},${l + 2}`))) l++; room = Math.min(room, l * 0.1); }
  return Math.round(room * 100) / 100;
}
// the furthest I may walk straight ahead without coming too near glass at my side; 0 = not at all
export function past(f, want) { for (const s of ['left', 'right']) if ((f.sides || []).includes(s)) while (want >= 0.2 && beside(f, s, want) < SIDE) want -= 0.1; return want < 0.2 ? 0 : want; }
// close the directions with glass in what the floor check answered
export function shut(f, g) {
  if (f.why || !g.where.length) return f; const on = (d) => g.where.includes('ahead') && Math.abs(d) <= 20 || g.where.includes('left') && d > 5 || g.where.includes('right') && d < -5;
  const fan = Object.fromEntries(Object.entries(f.fan || {}).map(([d, m]) => [d, on(Number(d)) ? Math.min(m, 0.3) : m]));
  const near = (f.things || []).filter(([a, l]) => Math.hypot(a, l) * 0.05 < NEARBY && on(Math.atan2(l, a) * 180 / Math.PI)); // what stands in those directions counts as glass on my map
  return { ...f, fan, sides: g.where.filter((w) => w !== 'ahead'), panes: near, free: g.where.includes('ahead') ? Math.min(f.free, 0.3) : f.free, ...(f.tight !== undefined && g.where.includes('ahead') ? { tight: 0.3 } : {}), glass: g.where.join(' ') + (g.why ? ` (${g.why})` : '') };
}
