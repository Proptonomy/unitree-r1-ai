// People I have met. A small program on this Mac (first-day/people/faces.py) knows the faces of those who told me their name; this keeps who stands where, and what I noted about them.
import { spawn } from 'node:child_process'; import readline from 'node:readline'; import fs from 'node:fs'; import { direction } from './sight.mjs';
const FRESH = 1500, AWAY = 20 * 60000;
export const MEET = /<\s*(meet|forget)\s*>([\s\S]*?)<\s*\/\s*\1\s*>/gi;
const tidy = (n) => String(n).replace(/[^\p{L}\p{N} .'-]/gu, ' ').replace(/\s+/g, ' ').trim().slice(0, 40), first = (n) => tidy(n).split(' ')[0].toLowerCase();
// my ears write names the English way (31.12.2026: "Paul" for Pål). names.txt: "Pål: Paul, Neil" per line, guests as just their name; a name that sounds nearly the same becomes the one on the list
const plain = (n) => tidy(n).toLowerCase().replace(/æ/g, 'e').replace(/[øœ]/g, 'o').replace(/å/g, 'o').normalize('NFD').replace(/\p{M}/gu, '').replace(/ph/g, 'f').replace(/ch/g, 'k').replace(/c(?=[eiy])/g, 's').replace(/[cq]/g, 'k').replace(/h/g, '').replace(/[jy]/g, 'i').replace(/w/g, 'v').replace(/z/g, 's').replace(/(.)\1+/g, '$1');
const far = (a, b) => { let r = [...Array(b.length + 1).keys()]; for (let i = 1; i <= a.length; i++) { const q = [i]; for (let j = 1; j <= b.length; j++) q[j] = Math.min(q[j - 1] + 1, r[j] + 1, r[j - 1] + (a[i - 1] !== b[j - 1])); r = q; } return r[b.length]; };
export function spelled(name, list) {
  const n = tidy(name), all = String(list || '').split('\n').filter((l) => l.trim() && !l.startsWith('#')).map((l) => { const [a, b = ''] = l.split(':'); return { right: tidy(a), as: [a, ...b.split(',')].map(tidy).filter(Boolean) }; });
  for (const o of all) if (o.as.some((x) => x.toLowerCase() === n.toLowerCase())) return o.right;
  const p = plain(n), near = all.map((o) => ({ right: o.right, d: far(p, plain(o.right)) })).sort((a, b) => a.d - b.d); return near[0] && near[0].d <= (p.length >= 6 ? 1 : 0) && !(near[1]?.d === near[0].d) ? near[0].right : n;
}
export class Memory {
  constructor({ send = () => {}, log = () => {}, now = Date.now, called = () => {}, standing = () => [], speaker = () => null, names = null, place = () => null, ask = null, wait = (f, ms) => setTimeout(f, ms) } = {}) { this.names = names; this.place = place; this.from = new Map(); this.ask = ask; this.wait = wait; this.tries = new Map(); this.called = called; this.standing = standing; this.speaker = speaker; this.send = send; this.log = log; this.now = now; this.faces = []; this.at = 0; this.seen = new Map(); this.known = []; this.news = ''; this.newsAt = 0; }
  // one line from faces.py
  hear(o) {
    if (o.ready || (o.known && !o.faces)) { this.known = o.known; return; }
    // I promised to remember them and did not get a good look: ask for one, and try twice more
    if ('met' in o && !o.met && /no face|two people/.test(o.why || '') && this.ask && (this.tries.get(o.asked) || 0) < 2 && !this.moved(o.asked)) { const n = (this.tries.get(o.asked) || 0) + 1; this.tries.set(o.asked, n); this.log(`  [people] no good look at ${o.asked} yet (${o.why}), trying again`); if (n === 1) this.ask(/two people/.test(o.why) ? `${o.asked}, could you stand in front of me alone for a second? Then I learn your face.` : `${o.asked}, could you look at me from two steps away for a second? Then I learn your face.`); this.wait(() => { if (this.moved(o.asked)) { this.tries.delete(o.asked); this.log(`  [people] I have moved since ${o.asked} told me the name, so I do not put it on whoever stands here now`); return; } this.send(`meet ${o.asked}`); }, n === 1 ? 5000 : 1000); return; }
    if ('met' in o) { this.tries.delete(o.asked || o.met); this.tell(o.met ? `I will know ${o.met}'s face from now on.` : `I could not learn the face of ${o.asked}: ${o.why}.`); if (o.met) { if (!this.known.includes(o.met)) this.known.push(o.met); this.seen.set(o.met, { at: this.now(), back: 0 }); } return; }
    if ('forgot' in o) { this.known = this.known.filter((n) => n !== o.forgot); this.seen.delete(o.forgot); this.tell(o.forgot ? `The face of ${o.forgot} is erased.` : `I did not have the face of ${o.asked}.`); return; }
    if (!o.faces) return; const t = this.now(); this.at = t; this.faces = o.faces.map((f) => ({ ...f, left: direction(f.x, f.y) }));
    for (const f of this.faces) if (f.name) this.called(f.left, f.name, o.at); else if (f.w >= 42 && f.sure > 0 && f.sure < 0.4) this.called(f.left, null, o.at); // looked at five times and not known
    for (const f of this.faces) if (f.name) { const s = this.seen.get(f.name); if (!s || t - s.at > AWAY) { this.log(`  [people] I see ${f.name} (${f.sure})`); this.seen.set(f.name, { at: t, back: t }); } else s.at = t; }
  }
  tell(s) { this.news = s; this.newsAt = this.now(); this.log(`  [people] ${s}`); }
  // whose face is in this direction? null: nobody I know
  who(left) { if (this.now() - this.at > FRESH) return null; const f = this.faces.filter((q) => q.name && Math.abs(q.left - left) < 9).sort((a, b) => Math.abs(a.left - left) - Math.abs(b.left - left))[0]; return f?.name || null; }
  get here() { return [...new Set([...(this.now() - this.at > FRESH ? [] : this.faces.map((f) => f.name)), ...this.standing()].filter(Boolean))]; }
  // did I turn or walk since this name was said? then the face in front of me may be somebody else's (a: degrees)
  moved(name) { const a = this.from.get(name), b = this.place(); if (!a || !b) return false; const d = Math.abs((((b.a - a.a) % 360) + 540) % 360 - 180); return Math.hypot(b.x - a.x, b.y - a.y) > 0.25 || d > 15; }
  meet(name) { let n = tidy(name); if (this.names) try { n = spelled(n, fs.readFileSync(this.names, 'utf8')); } catch {} const x = this.speaker(), here = this.place(); if (n && here) this.from.set(n, { ...here }); if (n) this.send(`meet ${x === null ? '' : `@${Math.round(x)} `}${n}`); return n; }
  forget(name) { const n = tidy(name), k = this.known.find((x) => x.toLowerCase() === n.toLowerCase()) || this.known.find((x) => first(x) === first(n)) || n; if (n) this.send(`forget ${k}`); return k; }
  // for my mind: who I recognise and everything I ever noted about them, also when it is long ago
  say(notebook = null) {
    const here = this.here, out = []; let lines = []; if (here.length && notebook) try { lines = fs.readFileSync(notebook, 'utf8').split('\n').filter(Boolean); } catch {}
    for (const n of here) { const about = lines.filter((l) => first(l.split(':')[0]) === first(n)).slice(-12), s = this.seen.get(n); out.push(`I RECOGNISE ${n}${s?.back && this.now() - s.back < 60000 ? ' (just came into view: I greet them by name if I have not yet)' : ''}. I never ask ${n} for their name again.${about.length ? ` What I noted: ${about.map((l) => l.replace(/^[^:]*:\s*/, '')).join('; ')}.` : ''}`); }
    if (this.news && this.now() - this.newsAt < 30000) out.push(`MY MEMORY FOR FACES: ${this.news}`);
    return out.join('\n');
  }
}
// erase what is noted about somebody as well
export function wipe(notebook, name) { try { const l = fs.readFileSync(notebook, 'utf8').split('\n'), keep = l.filter((x) => first(x.split(':')[0]) !== first(name) || !x.includes(':')); fs.writeFileSync(notebook, keep.join('\n')); return l.length - keep.length; } catch { return 0; } }
export function connectMemory(python, script, log, more = {}) {
  let child = null, over = false; const memory = new Memory({ ...more, log, send: (l) => { if (child?.stdin.writable) child.stdin.write(`${l}\n`); } });
  const start = () => { if (over) return; child = spawn(python, [script], { stdio: ['pipe', 'pipe', 'ignore'] }); child.on('error', () => {}); child.stdin.on('error', () => {}); readline.createInterface({ input: child.stdout }).on('line', (l) => { try { memory.hear(JSON.parse(l)); } catch {} }); child.on('exit', () => { if (!over) { log('  [people] my memory for faces ended, starting it again'); setTimeout(start, 5000); } }); };
  start(); memory.stop = () => { over = true; child?.kill(); }; return memory;
}
