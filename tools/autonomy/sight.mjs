// What my eyes see right now: people and faces, five times a second, as directions from my body (+ = left, like a turn).
import { spawn } from 'node:child_process';
import readline from 'node:readline';
const W = 1280, H = 720, F = 1.02 * (W / 2) / (73 * Math.PI / 180), DOWN = 17.16 * Math.PI / 180, DEG = 180 / Math.PI, FRESH = 1500; // the head camera's lens and tilt (docs/robot.md)
export function direction(u, v) { // a spot in the picture (0..1) -> degrees to the left of straight ahead
  const x = u * W - W / 2, y = v * H - H / 2, r = Math.hypot(x, y) || 1e-9, s = Math.sin(r / F), xc = s * x / r, yc = s * y / r, zc = Math.cos(r / F);
  return Math.atan2(-xc, zc * Math.cos(DOWN) - yc * Math.sin(DOWN)) * DEG;
}
export const LEAN = -3.5; // degrees forward, only for when nobody measured it. Standing, it was anything from -4 to +9 on 31.12.2026: pass the lean of the picture itself. With a wrong one a goal 3 m away was put at 2.1 m
export function floorAt(u, v, lean = LEAN) { // the same spot as a place on the floor: { ahead, left, metres }, or null when it is not below the horizon (eyes/floor.py)
  const x = u * W - W / 2, y = v * H - H / 2, r = Math.hypot(x, y) || 1e-9, s = Math.sin(r / F), xc = s * x / r, yc = s * y / r, zc = Math.cos(r / F), p = DOWN + lean / DEG, up = -zc * Math.sin(p) - yc * Math.cos(p);
  if (up > -0.1) return null; const ahead = (zc * Math.cos(p) - yc * Math.sin(p)) * 1.115 / -up, left = -xc * 1.115 / -up; return { ahead, left, metres: Math.hypot(ahead, left) };
}
export class Sight {
  constructor(now = Date.now, { guests = null, pose = () => null, who = () => null } = {}) { this.who = who; this.now = now; this.frames = []; this.side = 1; this.guests = guests; this.pose = pose; }
  see(f) {
    const people = f.people.filter((b) => b[4] > 0.5).map((b) => ({ box: b, face: null })), size = (b) => (b[2] - b[0]) * (b[3] - b[1]);
    for (const b of f.faces.filter((x) => x[4] > 0.5)) { const x = (b[0] + b[2]) / 2, y = (b[1] + b[3]) / 2, p = people.find((q) => !q.face && x > q.box[0] && x < q.box[2] && y > q.box[1] && y < q.box[3]); if (p) p.face = b; else people.push({ box: b, face: b }); }
    const seen = people.map(({ box, face }) => { const b = face || box; return { left: direction((b[0] + b[2]) / 2, face ? (b[1] + b[3]) / 2 : b[1]), metres: face ? 0.16 / ((b[3] - b[1]) * H / F) : null, face: !!face, size: size(box) }; }).sort((a, b) => b.size - a.size);
    if (this.guests) { const at = f.at ? f.at * 1000 : this.now(), p = this.pose(at), before = this.pose(at - 150); if (p && before && Math.abs(((p.a - before.a + 540) % 360) - 180) < 6) this.guests.see(seen, p, at); } // not while I turn: the picture is smeared
    this.frames.push({ at: this.now(), seen }); if (this.frames.length > 8) this.frames.shift(); if (seen[0]) this.side = Math.sign(seen[0].left) || 1;
  }
  get on() { return this.frames.length > 0 && this.now() - this.frames.at(-1).at < FRESH; }
  forget() { this.frames = this.frames.slice(-1).map((f) => ({ at: f.at, seen: [] })); } // after a turn everything is somewhere else
  // who is there: seen in at least two pictures of the last second and a half. One mistake is not a person, one missed picture is not an empty room.
  get people() {
    const found = [];
    for (const f of this.frames.filter((x) => this.now() - x.at < FRESH).reverse()) for (const p of f.seen) { const q = found.find((x) => x.frame !== f && Math.abs(x.left - p.left) < 12); if (!q) found.push({ ...p, n: 1, frame: f }); else if (q.last !== f) { q.n++; q.last = f; q.metres ??= p.metres; q.face ||= p.face; } }
    return found.filter((p) => p.n > 1).sort((a, b) => b.size - a.size);
  }
  say() {
    if (!this.on) return 'MY EYES: off right now.';
    const where = (a) => (Math.abs(a) < 12 ? 'straight ahead' : `${Math.abs(a) < 35 ? 'a little ' : ''}to my ${a > 0 ? 'left' : 'right'}`), p = this.people;
    const me = this.guests && this.pose(this.now()), unseen = me ? this.guests.around(me).filter((g) => Math.abs(g.left) > 60 && g.ago < 45000) : [], back = unseen.length ? ` Outside my view I remember ${unseen.map((g) => `${g.name || 'someone'} ${Math.abs(g.left) > 135 ? 'behind me' : `to my ${g.left > 0 ? 'left' : 'right'}`}, about ${Math.max(1, Math.round(g.metres))} m`).join('; ')}.` : '';
    return `MY EYES, live: ${p.length ? p.map((q) => `${this.who(q.left) || 'a person'} ${where(q.left)}${q.metres ? `, about ${q.metres < 0.75 ? 'half a metre' : q.metres < 1.75 ? Math.round(q.metres * 2) / 2 + ' metre' + (q.metres < 1.25 ? '' : 's') : Math.round(q.metres) + ' metres'} away, face towards me` : ''}`).join('; ') : 'nobody in view'}.${back} (${p.some((q) => this.who(q.left)) ? '"A person" is somebody whose face I do not know, or cannot make out from here.' : 'I know none of these faces, or cannot make them out from here.'})`;
  }
}
// Turn until the nearest person is straight ahead; look around when nobody is in view. move(m) -> a promise for the body's answer.
export async function face(sight, move, alive = () => true, wait = (ms) => new Promise((r) => setTimeout(r, ms))) {
  for (let i = 0, looks = 0; i < 6 && alive(); i++) {
    const p = sight.on && sight.people[0]; let by;
    if (p) { if (Math.abs(p.left) < 9) return 'facing them'; by = Math.round(p.left); } else { if (!sight.on) return 'eyes off'; if (++looks > 3) return 'nobody found'; by = 90 * sight.side; }
    const r = await move(`turn ${by}`); if (!r?.done) return `turn: ${r?.why || 'no answer'}`; sight.forget(); await wait(900);
  }
  return alive() ? 'close enough' : 'stopped';
}
export function connectEyes(command, sight, log, seen = () => {}) {
  let child = null, over = false, was = '';
  const start = () => {
    if (over) return; child = spawn(command, [], { stdio: ['ignore', 'pipe', 'ignore'], detached: true }); child.on('error', () => {});
    readline.createInterface({ input: child.stdout }).on('line', (l) => { try { sight.see(JSON.parse(l)); } catch { return; } seen(); const s = sight.say(); if (s.replace(/, about [^,;]+ away/g, '') !== was) { was = s.replace(/, about [^,;]+ away/g, ''); log(`  [eyes] ${s}`); } });
    child.on('exit', () => { if (!over) { log('  [eyes] connection lost, trying again'); setTimeout(start, 3000); } });
  };
  start(); return { end: () => { over = true; try { process.kill(-child.pid); } catch {} } };
}
