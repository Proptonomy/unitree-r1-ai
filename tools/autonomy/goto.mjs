// "Go to the kitchen": look, decide the way, take a step, look again. The quick mind chooses where to go; the floor and glass checks still decide whether I may.
import { complete } from './model.mjs';
import { walk } from './walk.mjs';
import { direction, floorAt } from './sight.mjs';
// My quick mind is right about what it sees, but not about where: sideways it is off by up to a tenth of the picture, always the same way (0.20 becomes 0.30, 0.54 becomes 0.70). Measured with a red ball
// at 96 known places, 1.1.2027; at nine real doorways the error went from 13 degrees to 2. What it says -> where it is. Up and down it is right
const SAID = [0, 0.15, 0.3, 0.45, 0.6, 0.72, 0.85, 1], IS = [0.026, 0.082, 0.216, 0.426, 0.5, 0.715, 0.829, 1];
export const straighten = (x) => { let i = 1; while (i < SAID.length - 1 && x > SAID[i]) i++; return IS[i - 1] + (x - SAID[i - 1]) / (SAID[i] - SAID[i - 1]) * (IS[i] - IS[i - 1]); };
const RULES = `You steer a small walking robot indoors. You get the picture from its head camera (very wide angle: about 73 degrees to each side; the grey or white shape at the left edge is its own arm) and a goal. Choose the next move.
Answer with one line of JSON and nothing else: {"see":"what in the picture tells you the way, at most 12 words","do":"go" | "look" | "arrived" | "lost","x":0-1000,"y":0-1000,"door":true | false,"round":"left" | "right" | "no"}
- go: the goal, or the open doorway that leads to it, is in the picture. x,y is the spot on the floor to walk to next, in the picture: 0,0 = top left, 1000,1000 = bottom right. For a doorway: the floor in the middle of its opening. For a thing: the floor in front of it.
- round: when furniture stands between me and the way (an island, a table), the side with free floor on which I should walk round it. Otherwise no.
- look: neither the goal nor a way to it is in the picture. I then turn and look again.
- If the goal is another room, go to the open doorway that most likely leads there.
- Around furniture: aim at the free floor beside it, not at the furniture.
- door is true when a doorway or door sill is on the way and less than about 1.5 metres away.
- arrived: for a person, when they are within about one metre. For a thing (a table, a chair, a tree), only when I stand right in front of it, an arm's length away: its foot is then at the bottom edge of the picture. For a room, only when you stand inside it, past the doorway.
- lost: after several looks all around without any hint of the way.`;
export async function think(goal, picture, f, past, { ask = complete, ms = 4000, home = '', hint = '', lean } = {}) {
  const free = Object.entries(f.fan || {}).map(([d, m]) => [Number(d), m]).sort((a, b) => b[0] - a[0]).map(([d, m]) => `${d > 0 ? `${d} left` : d < 0 ? `${-d} right` : 'ahead'}: ${m} m`).join(', ');
  const { text } = await ask([{ role: 'system', content: home ? `${RULES}\n\n${home}` : RULES }, { role: 'user', content: [{ type: 'image_url', image_url: { url: `data:image/jpeg;base64,${picture}` } },
    { type: 'text', text: `Goal: ${goal}\nFree floor in each direction: ${free || 'unknown'}\nMy last moves: ${past.length ? past.slice(-8).join('; ') : 'none yet'}${hint ? `\n${hint}` : ''}` }] }], { maxTokens: 400, temperature: 0.2, signal: AbortSignal.timeout(ms) });
  const j = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1)), x0 = Number(j.x), x = straighten(x0 / 1000) * 1000, y = Number(j.y), spot = Number.isFinite(x0) && Number.isFinite(y) && x0 >= 0 && x0 <= 1000 && y >= 0 && y <= 1000;
  const deg = j.do === 'go' && spot ? Math.round(direction(x / 1000, y / 1000)) : 0, what = j.do === 'go' ? (!spot ? 'turn' : Math.abs(deg) > 32 ? 'turn' : 'walk') : ['arrived', 'lost'].includes(j.do) ? j.do : 'turn';
  return { see: String(j.see || '').slice(0, 120), do: what, deg: what === 'turn' && !deg ? 75 : deg, spot: j.do === 'go' && spot, metres: j.do === 'go' && spot ? Math.min(6, floorAt(x / 1000, y / 1000, lean)?.metres || 0) || undefined : undefined, door: j.door === true, round: ['left', 'right'].includes(j.round) ? j.round : null };
}
const NEED = 0.8; // metres of free floor before a direction counts as open
export async function goTo(goal, { picture, floor, before = floor, move, stop, alive = () => true, sleep = (ms) => new Promise((r) => setTimeout(r, ms)), now = Date.now, limit = 360000, log = () => {}, home = '', decide = (g, p, f, past, hint) => think(g, p, f, past, { home, hint }) }) {
  const t0 = now(), past = []; let steps = 0, stuck = 0, odd = 0, face = 0, way0 = null, round = 0, rounds = 0; // face: which way I look, way0: where I last saw the way, both in degrees since the start
  const wrap = (a) => ((a + 180) % 360 + 360) % 360 - 180, side = (a) => `${Math.abs(a)} degrees to my ${a > 0 ? 'left' : 'right'}`, turn = async (d) => { const r = await move(`turn ${d}`); face += r?.turned ?? d; return r; };
  while (alive() && now() - t0 < limit) {
    const pic = picture(), f = await before(); if (!pic || f.why) { if (++odd > 5) return { done: false, why: f.why || 'no picture', steps }; await sleep(500); continue; }
    let t; try { const at = way0 && wrap(Math.round(way0.at - face)); t = await decide(goal, pic, f, past, way0 && steps - way0.steps < 3 ? `I last saw the way (${way0.see}) about ${side(at)}.` : ''); odd = 0; } catch (e) { if (++odd > 5) return { done: false, why: `cannot think: ${e.message}`, steps }; await sleep(300); continue; }
    if (!alive()) break; log(`goto: ${t.do} ${t.deg}${t.door ? ' (door)' : ''}, ${t.see}${f.glass ? ` [glass ${f.glass}]` : ''}`);
    if (t.do === 'arrived') return { done: true, why: 'there', steps }; if (t.do === 'lost') return { done: false, why: 'I cannot find the way', steps };
    let deg = t.deg;
    if (t.spot) way0 = { at: face + deg, see: t.see, steps }; else if (way0 && !way0.used && steps - way0.steps < 3 && Math.abs(wrap(way0.at - face)) > 25) { deg = Math.round(wrap(way0.at - face)); way0.used = true; } // out of sight: first back to where I saw it
    if (t.do === 'walk') { // straight to it when the floor is free that way; otherwise round whatever stands there, always on the same side until the way is free again
      const open = (g, at, within) => Object.entries(g.fan || { 0: g.free }).map(([d, m]) => ({ d: Number(d), m })).filter((w) => w.m >= NEED && Math.abs(w.d - at) <= within).sort((a, b) => Math.abs(a.d - at) - Math.abs(b.d - at) || b.m - a.m)[0];
      let way = open(f, deg, 12), to = face + deg;
      if (way) round = 0;
      else {
        const room = (s) => Math.max(0, ...Object.entries(f.fan || {}).filter(([d]) => s * (Number(d) - deg) >= 10).map(([, m]) => m)), more = room(1) - room(-1);
        if (!round) { round = Math.abs(more) > 0.4 ? Math.sign(more) : t.round === 'left' ? 1 : t.round === 'right' ? -1 : more >= 0 ? 1 : -1; rounds = 0; } // the side with clearly more floor, else the side my mind sees
        else if (++rounds > 4) { round = -round; rounds = 0; } // four steps along it and still no way: the other side
        if (++stuck > 14) return { done: false, why: 'the way is blocked', steps };
        log(`goto: something in the way, round it on the ${round > 0 ? 'left' : 'right'}`);
        let g = f; for (let off = 0; alive() && off <= 150; off += 45) { // look further and further to that side until there is floor
          if (off) { await turn(Math.round(wrap(to + round * off - face))); await sleep(600); g = await before(); if (g.why) { await sleep(500); g = await before(); } }
          const at = Object.entries(g.fan || {}).map(([d, m]) => ({ d: Number(d), m })).filter((w) => w.m >= NEED && round * wrap(face + w.d - to) >= 10).sort((a, b) => round * (wrap(face + a.d - to) - wrap(face + b.d - to)))[0];
          if (at) { way = at; break; }
        }
        if (!way) { round = -round; past.push('no free floor on that side, trying the other side'); await turn(Math.round(wrap(to - face))); await sleep(500); continue; }
      }
      if (Math.abs(way.d) >= 10) { await turn(way.d); await sleep(500); }
      if (!alive()) break;
      const r = await walk(t.door && !round ? 1 : 0.8, { floor, before, move: (m) => move(t.door && !round ? m.replace('walk', 'stride') : m), stop }); // bigger steps over a door sill
      face += r.drifted || 0;
      if (r.walked) { steps++; if (!round) stuck = 0; past.push(`walked ${r.walked.toFixed(1)} m${round ? `, going round something on its ${round > 0 ? 'left' : 'right'} side` : ''}${r.done ? '' : ` (${r.why})`}`); } else { past.push(`could not walk: ${r.why}`); if (++stuck > 14) return { done: false, why: r.why, steps }; }
      if (round) { const back = Math.round(wrap(to - face)); if (Math.abs(back) >= 10) { await sleep(400); await turn(back); } } // and look towards where I want to go again
    } else { await turn(deg); past.push(`turned ${Math.abs(deg)} ${deg > 0 ? 'left' : 'right'}`); }
    await sleep(700);
  }
  return { done: false, why: alive() ? 'it took too long' : 'stopped', steps };
}
