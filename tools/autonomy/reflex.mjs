// Reflexes: the quick voice puts <move>turn 45</move> in its answer and the body does it as soon as the turn is really theirs.
// Replies are prepared while people still speak and are often thrown away, so a move only runs once its words were confirmed, and once.
import { spawn } from 'node:child_process';
import readline from 'node:readline';
const MOVE = /<\s*move\s*>([\s\S]*?)<\s*\/\s*move\s*>/gi, STOP = /\b(stop|freeze|halt|watch out)\b|^\W*careful\W*$/i, FRESH = 8000;
const tidy = (t) => t.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();

export class Reflex {
  constructor(send, now = Date.now) { this.send = send; this.now = now; this.planned = new Map(); this.turn = null; }
  // the model's answer to what was heard -> the words without the moves
  reply(heard, answer) {
    const moves = [...answer.matchAll(MOVE)].map((m) => m[1].trim().toLowerCase()).filter(Boolean).slice(0, 2);
    if (moves.length) { const key = tidy(heard); if (this.turn && !this.turn.done && this.now() - this.turn.at < FRESH && key.endsWith(this.turn.text)) this.run(moves); else this.planned.set(key, { moves, at: this.now() }); }
    return answer.replace(MOVE, ' ').replace(/<\/?\s*move[^>]*>/gi, ' ').replace(/\s+/g, ' ').trim();
  }
  // they really said this, to me
  heard(text, aside = false) {
    if (/\b(stop|pause|turn off|kill|cut)\b[^.?!]{0,20}\b(music|song|track|tune)\b/i.test(text)) this.send('music pause'); // "stop" also stops my legs, below
    if (STOP.test(text)) { this.planned.clear(); this.turn = null; this.send('stop'); return; }
    const t = tidy(text); if (!t || aside) { this.planned.clear(); return; }
    this.turn = { text: t, at: this.now(), done: false };
    const hit = [...this.planned].reverse().find(([k, p]) => k.endsWith(t) && this.now() - p.at < FRESH);
    this.planned.clear(); if (hit) this.run(hit[1].moves);
  }
  run(moves) { this.turn.done = true; for (const m of moves) this.send(m); }
}

// The awake program on the body, started again if the connection drops.
// It also tells 20 times a second where I am and how I lean: pose() is now, at(ms) is back then (times of this computer; the robot's clock runs differently)
export class Track {
  constructor(now = Date.now) { this.now = now; this.h = []; this.off = null; }
  add([t, x, y, a, up, fwd = 0, right = 0]) { const n = this.now(), o = n - t * 1000; this.off = this.off === null || Math.abs(o - this.off) > 2000 ? o : Math.min(this.off + 0.05, o); this.h.push({ t: t * 1000 + this.off, x, y, a, up, fwd, right }); if (this.h.length > 200) this.h.shift(); } // the quickest line had the shortest way
  pose() { const p = this.h.at(-1); return p && this.now() - p.t < 1000 ? p : null; }
  at(ms) { const h = this.h; if (!h.length || ms < h[0].t - 200 || ms > h.at(-1).t + 400) return null; let i = h.findIndex((p) => p.t >= ms); if (i < 1) return i ? h.at(-1) : h[0]; const p = h[i - 1], q = h[i], k = (ms - p.t) / Math.max(1, q.t - p.t), mix = (u) => p[u] + (q[u] - p[u]) * k; return { t: ms, x: mix('x'), y: mix('y'), a: ((p.a + (((q.a - p.a + 540) % 360) - 180) * k + 540) % 360) - 180, up: mix('up'), fwd: mix('fwd'), right: mix('right') }; }
}
export function connectBody(command, log) {
  const track = new Track(); let flowing = false, quiet = 0, touch = null; // flowing: my legs are following a spot right now
  let child = null, over = false, awake = false; const waiting = [];
  const start = () => {
    if (over) return;
    child = spawn(command, [], { stdio: ['pipe', 'pipe', 'ignore'] }); child.stdin.on('error', () => {}); child.on('error', () => {});
    readline.createInterface({ input: child.stdout }).on('line', (l) => {
      let r; try { r = JSON.parse(l); } catch { return; } if (r.pose) { track.add(r.pose); return; }
      if (/^flow/.test(r.move || '')) { if (r.started) flowing = true; else if (!/spot is more/.test(r.why || '')) { flowing = false; if (r.side) touch = { side: r.side, at: Date.now() }; } }
      if (!r.started && r.move !== 'state') log(`  [body] ${l}`);
      awake = r.awake !== false;
      const i = waiting.findIndex((w) => w.move === r.move); if (i >= 0 && !r.started) waiting.splice(i, 1)[0].done(r);
    });
    child.on('exit', () => { awake = false; flowing = false; for (const w of waiting.splice(0)) w.done({ done: false, why: 'connection lost' }); if (!over) { log('  [body] connection lost, trying again'); setTimeout(start, 3000); } });
  };
  start();
  const send = (m) => { log(`  [body] -> ${m}${awake ? '' : ' (not awake, dropped)'}`); if (awake) child.stdin.write(`${m}\n`); return awake; };
  // the same, and wait for the body's answer
  const move = (m) => new Promise((done) => { const w = { move: m, done }; waiting.push(w); setTimeout(() => { const i = waiting.indexOf(w); if (i >= 0) { waiting.splice(i, 1); done({ done: false, why: 'no answer' }); } }, 20000); if (!send(m)) { waiting.splice(waiting.indexOf(w), 1); done({ done: false, why: 'not awake' }); } });
  // walk towards a spot, and move that spot while I walk. Not every one goes into the log, there are ten a second
  const flow = (x, y, big) => { if (!awake) return; const m = `flow ${x.toFixed(2)} ${y.toFixed(2)}${big ? ' big' : ''}`; if (Date.now() - quiet > 2000) { quiet = Date.now(); log(`  [body] -> ${m}`); } child.stdin.write(`${m}\n`); };
  return { send, move, flow, get walking() { return flowing; }, get touch() { return touch; }, stop: () => send('stop'), pose: () => track.pose(), at: (ms) => track.at(ms), end: () => { over = true; child?.stdin.end(); } };
}
