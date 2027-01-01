// "Go to the living room", with a map: my mind says where in the picture the way is, my eyes draw the room from above, and the whole way is planned on that.
import { walk } from './walk.mjs'; import { beside } from './glass.mjs';
import { think } from './goto.mjs';
import { FloorMap, Goal, BODY, wrap } from './map.mjs';
// Is the floor straight ahead in this one look big enough to lie on? Bare from 0.7 to 1.7 m ahead and 0.4 m to each side, nothing standing in it, and glass well away. Says how much of it I see, or why not.
// deg: the same question for a direction to the left (+) or right (-) of where I look: one look covers 130 degrees of the room
export function lieOn(f, half = 0.4, far = 1.7, deg = 0) {
  if (!f || f.why) return { ok: false, why: f?.why || 'no look' }; if (!deg && f.glass?.includes('ahead')) return { ok: false, why: 'glass' };
  const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180), turned = ([a, l], k) => [(a * c + l * s) * k, (l * c - a * s) * k];
  if (!deg) { for (const s of f.sides || []) if (beside(f, s, far - 0.4) < half + 0.3) return { ok: false, why: `glass ${s}, ${beside(f, s, far - 0.4)} m` }; } else if (f.glass) { // to the side of a window I only lie down when I look straight that way and ask again
    const near = f.sides?.includes(deg > 0 ? 'left' : 'right'); if (near) return { ok: false, why: `glass ${deg > 0 ? 'left' : 'right'}` }; }
  const close = [...(f.panes || []), ...(f.doors || [])].map((t) => turned(t, 0.05)).filter(([a, l]) => a > 0 && a < far + 0.2 && Math.abs(l) < half + 0.2).length; if (close > 2) return { ok: false, why: 'a glass door or cabinet beside it' };
  const n = (f.things || []).map((t) => turned(t, 0.05)).filter(([a, l]) => a > 0 && a < far && Math.abs(l) < half).length; if (n > 2) return { ok: false, why: `${n * 25} cm2 of things in it` };
  const bare = new Set((f.bare || []).map(([a, l]) => `${a},${l}`)); let k = 0, all = 0; for (let a = 7; a <= far * 10; a++) for (let l = -half * 10; l <= half * 10; l++) { all++; if (bare.has(`${Math.round(a * c - l * s)},${Math.round(a * s + l * c)}`)) k++; }
  return { ok: k / all > 0.85, seen: Math.round(k / all * 100) / 100, why: `see ${Math.round(k / all * 100)} % of it bare` };
}
// the direction in this one look with the most floor to lie on, straight ahead first
export const lieWhere = (f) => { if (!f || f.why) return null; let best = null; for (const deg of [0, 15, -15, 30, -30, 45, -45]) { const b = lieOn(f, 0.4, 1.7, deg); if (b.ok && (!best || b.seen > best.seen + 0.05)) best = { deg, ...b }; } return best; };
// Find floor to lie down on, backwards. One fresh look decides, not a map put together from many turns (that one smears: "too tight" on open floor, 31.12.2026).
// I look at the spot, turn my back to it, and look once more that there is half a metre in front of me.
export async function bed({ before, move, alive = () => true, sleep = (ms) => new Promise((r) => setTimeout(r, ms)), log = () => {} }) {
  const look = async () => { for (let i = 0; i < 6; i++) { const f = await before(); if (!f.why) return f; await sleep(500); } return null; }, turn = async (d) => { const r = await move(`turn ${Math.round(d)}`); await sleep(800); return r; };
  const turnBack = async () => { const r = await turn(180); if (r?.done === false) return { done: false, why: `could not turn: ${r.why}` }; const f = await look(), front = f ? Math.min(f.free, f.glass?.includes('ahead') ? 0.3 : 9) : 0, straight = Math.abs(Math.abs(r?.turned ?? 180) - 180) <= 12, good = front >= 0.6 && straight; log(`bed: ${front} m in front of me, turned ${r?.turned}`); return good ? { done: true, good, why: 'floor behind me', front, turned: r?.turned } : { good, front, straight }; };
  for (let tries = 0; tries < 4 && alive(); tries++) {
    let way = null; for (let i = 0; i < 5 && alive(); i++) {
      let f = await look(); const w = lieWhere(f); if (w?.deg) { log(`bed: good floor ${Math.abs(w.deg)} degrees to my ${w.deg > 0 ? 'left' : 'right'}`); await turn(w.deg); f = await look(); } const b = lieOn(f); log(`bed: ${b.why}${b.ok ? ', good' : ''}`);
      if (b.ok && lieOn(await look()).ok) { let t = await turnBack(); if (t.done === false) return t; if (t.good) return { ...t, seen: b.seen };
        // good floor, but a table right in front of me (on the robot: 25 cm, and it went looking elsewhere for a minute): face the spot again, step further in, and turn my back to it once more
        if (t.straight && t.front > 0) { const step = Math.min(0.6, Math.max(0.3, 0.75 - t.front)); log(`bed: good floor, only ${t.front} m in front of me: ${step.toFixed(1)} m further in`); await turn(180); const more = lieOn(await look(), 0.4, 1.7 + step);
          if (more.ok && alive()) { const r = await walk(step, { floor: before, before, move, stop: () => move('stop') }); await sleep(800); const still = lieOn(await look()); log(`bed: a step in (${r.why || 'ok'}), ${still.why}`); if (still.ok && alive()) { t = await turnBack(); if (t.done === false) return t; if (t.good) return { ...t, seen: still.seen }; await turn(180); } } else log(`bed: no further in: ${more.why}`); } else await turn(180);
        f = await look(); }
      if (f && (!way || f.free > way.free)) way = { free: f.free, i }; if (i < 4) await turn(75); else if (way && way.i !== 4) await turn(wrap((way.i - 4) * 75)); }
    if (!way) return { done: false, why: 'I cannot see' }; if (!alive()) break; const r = await walk(0.5, { floor: before, before, move, stop: () => move('stop') }); log(`bed: a step on (${r.why || 'ok'})`); await sleep(600);
  }
  return { done: false, why: 'no room to lie down here' };
}
export async function goTo(goal, { picture, floor, before = floor, people, move, stop, alive = () => true, sleep = (ms) => new Promise((r) => setTimeout(r, ms)), now = Date.now, limit = 300000, log = () => {}, home = '', map = new FloorMap(), decide = (g, p, f, past, hint) => think(g, p, f, past, { home, hint }) }) {
  const t0 = now(), past = [], aim = new Goal(), spots = []; let steps = 0, odd = 0, still = 0, lost = 0, metres = 0;
  const end = (done, why) => ({ done, why, steps, metres: Math.round(metres * 10) / 10, seconds: Math.round((now() - t0) / 1000), map });
  const turn = async (d) => { const r = await move(`turn ${Math.round(d)}`); if (r?.done === false && !r.turned) { await sleep(900); return move(`turn ${Math.round(d)}`).then((q) => { map.turned(q?.turned ?? 0); return q; }); } map.turned(r?.turned ?? d); return r; }; // my legs may still be settling: once more
  const degTo = ([x, y]) => wrap(Math.atan2(y - map.y, x - map.x) * 180 / Math.PI - map.a);
  while (alive() && now() - t0 < limit) {
    const pic = picture(); if (!pic) { if (++odd > 8) return end(false, 'no picture'); await sleep(400); continue; }
    const at0 = aim.at(), hint = at0 ? `I last saw the way about ${Math.abs(Math.round(degTo(at0)))} degrees to my ${degTo(at0) > 0 ? 'left' : 'right'}.` : '';
    const [f, t] = await Promise.all([before(), decide(goal, pic, {}, past, hint).catch((e) => ({ err: e.message }))]); // look and think at the same time
    if (f.why || t.err) { if (++odd > 8) return end(false, f.why || `cannot think: ${t.err}`); await sleep(300); continue; } odd = 0; if (!alive()) break;
    map.look(f);
    if (t.do === 'arrived') { log(`goto: arrived, ${t.see}`); return end(true, 'there'); }
    if (t.spot) { aim.saw(map, t.deg, t.metres); lost = 0; }
    let at = aim.at();
    if (!t.spot && (!at || ++lost > 2)) { log(`goto: looking around, ${t.see}`); if (lost > 9 || t.do === 'lost') return end(false, 'I cannot find the way'); await turn(75); past.push('turned 75 left to look around'); await sleep(400); lost++; continue; }
    if (t.door && Math.hypot(at[0] - map.x, at[1] - map.y) < 1.2) { const h = Math.atan2(at[1] - map.y, at[0] - map.x); at = [at[0] + 0.9 * Math.cos(h), at[1] + 0.9 * Math.sin(h)]; } // a doorway is there to go through, not to stand in
    const direct = Math.hypot(at[0] - map.x, at[1] - map.y), now1 = new FloorMap(); Object.assign(now1, { x: map.x, y: map.y, a: map.a }); now1.look(f); // what I see in this one look is sharper than what I remember
    let n = t.spot && Math.abs(t.deg) < 60 ? now1.next(at[0], at[1]) : null; if (n && (n.shut || n.left > 1.4 * direct + 0.6)) n = null; const sharp = !!n; n ||= map.next(at[0], at[1]);
    if (!sharp && t.spot && (n.shut || n.left > 2 * direct + 1.5)) { map.forget(2.2); map.look(f); const m = map.next(at[0], at[1]); if (m.left < n.left - 0.5 || (n.shut && !m.shut)) { log(`goto: ${n.left.toFixed(1)} m round about? I looked again instead of trusting my memory: ${m.left.toFixed(1)} m`); } n = m; }
    log(`goto: ${t.see}${t.door ? ' (door)' : ''}, ${t.deg}°${t.metres ? ` ${t.metres.toFixed(1)} m` : ""}. My way: ${n.deg}°, ${n.metres.toFixed(1)} of ${n.left.toFixed(1)} m, ${n.room >= 0.5 ? 'plenty of room' : `${Math.round(n.room * 100)} cm at my side`}${n.shut ? ', nothing open yet' : ''}${f.glass ? ` [glass ${f.glass}]` : ''}`);
    if (Math.abs(n.deg) >= 5) {
      await turn(n.deg); past.push(`turned ${Math.abs(n.deg)} ${n.deg > 0 ? 'left' : 'right'}`); await sleep(400); if (!alive()) break;
      if (Math.abs(n.deg) > 25) { const g = await before(); if (g.why) continue; map.look(g); { const m = new FloorMap(); Object.assign(m, { x: map.x, y: map.y, a: map.a }); m.look(g); const q = m.next(at[0], at[1]); n = q.shut || q.left > 1.4 * direct + 0.6 ? map.next(at[0], at[1]) : q; } if (Math.abs(n.deg) > 12) { if (++still > 12) return end(false, 'the way is blocked'); if (Math.abs(n.deg) > 60) continue; await turn(n.deg); await sleep(400); } }
    }
    if (n.room < BODY - 0.04) { if (++still > 12) return end(false, 'the way is blocked'); if (still % 4 === 3) { await turn(60); await sleep(400); } continue; }
    const tight = n.room < 0.36, sill = t.door && tight; // big steps over a door sill
    const r = await walk(sill ? 1 : Math.max(0.3, n.metres), { floor, before, people, move: (m) => move(sill ? m.replace('walk', 'stride') : m), stop, tight, most: 1 });
    if (r.walked) { map.walked(r.walked, r.drifted || 0); metres += r.walked; steps++; still = 0; past.push(`walked ${r.walked.toFixed(1)} m${r.done ? '' : ` (${r.why})`}`); }
    else { log(`goto: could not walk, ${r.why}`); past.push(`could not walk: ${r.why}`); if (/glass/.test(r.why || '')) map.wall(0.9); if (++still > 12) return end(false, r.why); if (still % 3 === 2 && map.fits(-0.35) && map.fits(-0.6)) { const b = await move('back 0.2'); if (b?.walked) map.walked(-b.walked, b.drifted || 0); await sleep(400); } }
    spots.push([map.x, map.y]);
  }
  return end(false, alive() ? 'it took too long' : 'stopped');
}
