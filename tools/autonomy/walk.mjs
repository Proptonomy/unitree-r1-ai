// Walking as a reflex: never without a look at the floor first, and it stops when something comes into the way.
import net from 'node:net'; import { past, beside } from './glass.mjs';
const KEEP = 0.3, GLIDE = 0.2, wait = (ms) => new Promise((r) => setTimeout(r, ms)); // metres left in front of me when I stand still; how much further I come than I ask for
// eyes/ground.py: how many metres of floor are free in front of me
export const askFloor = (path, how = 'look') => new Promise((done) => {
  let t; const end = (r) => { clearTimeout(t); c.destroy(); done(r); }, c = net.connect(path); let b = '';
  t = setTimeout(() => end({ free: 0, why: 'no answer from the floor check' }), 1200); c.on('error', () => end({ free: 0, why: 'the floor check is not running' }));
  c.on('connect', () => c.write(`${how}\n`)); c.on('data', (d) => { b += d; if (b.includes('\n')) try { end(JSON.parse(b)); } catch { end({ free: 0, why: 'unclear answer from the floor check' }); } });
});
// before(): the slower, fuller look before I set off (floor and glass); floor(): the quick look while I walk
export async function walk(metres, { floor, before = floor, people = () => ({ go: Infinity }), move, stop, keep = KEEP, every = 200, tight = false, most = 0.8 }) { // tight: through a narrow place my map has measured, I only watch the strip my body really needs
  if (tight) keep = Math.min(keep, 0.22);
  const wide = (g) => (tight ? g.tight ?? g.free : g.free), f = await before(), room = wide(f) - keep - GLIDE;
  if (room < 0.2) return { move: `walk ${metres}`, done: false, why: f.why || (f.glass?.includes('ahead') ? 'there is glass in front of me' : `only ${wide(f)} metres free in front of me`), free: wide(f) };
  const may = past(f, Math.max(0.2, Math.min(metres, room, most))); if (!may) return { move: `walk ${metres}`, done: false, why: `there is glass at my side (${f.sides.map((s) => `${s} ${beside(f, s, 0.2)} m`).join(', ')})`, free: wide(f) };
  const who = people(0, may + 0.2); if (who.go < 0.4) return { move: `walk ${metres}`, done: false, why: who.why || 'someone is in the way', free: wide(f), person: true }; // people: how far I may go before I come too close to somebody
  const go = Math.round(Math.min(may, Math.max(0.2, who.go - GLIDE)) * 100) / 100; let over = false, near = null;
  const run = move(`walk ${go}`).finally(() => { over = true; });
  (async () => { let n = 0; while (!over) { await wait(every); if (over) break; const g = await floor(); if (over) break; if (people(0, 1).go < 0.1) { near = 1; stop(); break; } if (g.why) continue; n = wide(g) <= Math.max(0.3, Math.min(keep, 1)) ? n + 1 : 0; /* 0.3 is also what the floor check says when it means shut */ if (n >= 2) { near = wide(g); stop(); break; } } })(); // two looks in a row: one picture can be wrong while I sway
  const r = await run; return { ...r, free: f.free, ...(near === null ? {} : { done: false, why: `something came ${near} metres in front of me` }) };
}
// Follow the nearest person: turn towards them, walk when there is room, wait when they stand still. Ends when I lose them, after a minute, or on any other move.
export async function follow(sight, { floor, before = floor, move, stop, alive = () => true, sleep = wait, now = Date.now, limit = 60000, log = () => {} }) {
  const t0 = now(); let gone = 0, steps = 0;
  while (alive() && now() - t0 < limit) {
    const p = sight.on && sight.people[0];
    if (!p) { if (!gone) gone = now(); if (now() - gone > 5000) return { done: steps > 0, why: 'I lost them', steps }; await sleep(300); continue; }
    gone = 0;
    if (Math.abs(p.left) > 14) { const r = await move(`turn ${Math.round(p.left)}`); if (!r?.done) return { done: false, why: r?.why || 'no answer', steps }; sight.forget(); await sleep(700); continue; }
    const r = await walk(0.8, { floor, before, move, stop, keep: 1.0 }); // a person gets a full metre
    if (r.walked) { steps++; log(`follow: walked ${r.walked}, ${r.free} free`); sight.forget(); await sleep(500); } else await sleep(500);
  }
  return { done: true, why: alive() ? 'a minute has passed' : 'stopped', steps };
}
// Look around the house by myself: go where the floor is free longest and I have not been yet. Ends after `limit`, when I am boxed in, or on any other move.
export async function explore({ floor, before = floor, people, move, stop, alive = () => true, sleep = wait, now = Date.now, limit = 120000, log = () => {} }) {
  const t0 = now(), been = [[0, 0]], rad = Math.PI / 180; let x = 0, y = 0, a = 0, steps = 0, metres = 0, side = 0, looked = 0, dark = 0;
  const near = (px, py) => Math.min(...been.map(([bx, by]) => Math.hypot(px - bx, py - by)));
  while (alive() && now() - t0 < limit) {
    const f = await before(); if (f.why) { if (++dark > 8) return { done: false, why: f.why, steps, metres: Math.round(metres * 10) / 10 }; await sleep(700); continue; } dark = 0; // my eyes blink now and then
    if (f.glass || f.blocked) log(`explore: ${f.blocked || `glass ${f.glass}`}`);
    const ways = Object.entries(f.fan || { 0: f.free }).map(([d, m]) => ({ d: Number(d), m })).filter((w) => w.m >= 0.85)
      .map((w) => { const go = Math.min(w.m - 0.5, 0.8), h = (a + w.d) * rad; return { ...w, score: Math.min(w.m, 2.5) - Math.abs(w.d) * 0.012 + Math.min(near(x + go * Math.cos(h), y + go * Math.sin(h)), 1.2) }; }).sort((p, q) => q.score - p.score);
    const turn = async (d) => { const r = await move(`turn ${d}`); if (r?.done) a += r.turned ?? d; await sleep(500); return r?.done; };
    if (!ways.length) { // nothing free ahead: keep turning to the same side until there is
      if (++looked > 8) return { done: steps > 0, why: 'boxed in', steps, metres };
      side ||= (f.left ?? 0) >= (f.right ?? 0) ? 1 : -1; if (!await turn(45 * side)) return { done: false, why: 'could not turn', steps, metres }; continue;
    }
    looked = 0; side = 0; const w = ways[0]; if (Math.abs(w.d) >= 10 && !await turn(w.d)) return { done: false, why: 'could not turn', steps, metres };
    if (!alive()) break; const r = await walk(0.8, { floor, before, people, move, stop });
    if (r.walked) { steps++; metres += r.walked; x += r.walked * Math.cos(a * rad); y += r.walked * Math.sin(a * rad); a += r.drifted || 0; been.push([x, y]); log(`explore: ${metres.toFixed(1)} metres so far`); }
    else if (!await turn(45 * (side ||= 1))) return { done: false, why: 'could not turn', steps, metres };
    await sleep(500);
  }
  return { done: true, why: alive() ? 'time is up' : 'stopped', steps, metres: Math.round(metres * 10) / 10 };
}
