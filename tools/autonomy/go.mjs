// One trip from the command line, everything wired together:   node go.mjs "the kitchen"
//   --steps          stop and go (way.mjs) instead of walking without stopping (flow.mjs)
//   --body CMD       commands in, JSON lines out         ./body.sh            --eyes CMD    one JSON line per picture         eyes/stream.sh
//   --eye FILE       the newest picture                  eyes/eye.jpg         --floor SOCK  ground.py --serve answers here    /tmp/floor.sock
//   --home FILE      a few lines about the home for the model that finds the way (which room lies behind which door)
//   --trail FILE     where the ways I have walked are kept between two trips (only good for three minutes: the legs count from zero again)
// Ctrl-C stops the robot. No answer about the floor, the glass or the way means standing still.
import fs from 'node:fs'; import path from 'node:path';
import { connectBody } from './reflex.mjs'; import { Sight, connectEyes } from './sight.mjs'; import { Guests } from './guests.mjs'; import { Trail } from './trail.mjs';
import { askFloor } from './walk.mjs'; import { glass, shut } from './glass.mjs'; import { goTo } from './way.mjs'; import { flowTo } from './flow.mjs';
const args = process.argv.slice(2), opt = (n, d) => { const i = args.indexOf(`--${n}`); return i < 0 ? d : args.splice(i, 2)[1]; }, here = (f) => path.join(import.meta.dirname, f), wait = (ms) => new Promise((r) => setTimeout(r, ms));
const BODY = path.resolve(opt('body', here('body.sh'))), EYES = path.resolve(opt('eyes', here('eyes/stream.sh'))), EYE = path.resolve(opt('eye', here('eyes/eye.jpg'))), FLOOR = opt('floor', '/tmp/floor.sock'), HOME = opt('home', ''), KEEP = opt('trail', ''), STEPS = args.includes('--steps'), goal = args.find((a) => !a.startsWith('--'));
if (!goal) { console.error('where to? node go.mjs "the kitchen"'); process.exit(1); }
const log = (m) => console.log(`${new Date().toTimeString().slice(0, 8)} ${m}`), home = HOME ? fs.readFileSync(HOME, 'utf8') : '', trail = new Trail(); let alive = true;
const body = connectBody(BODY, log), guests = new Guests(), sight = new Sight(Date.now, { guests, pose: (at) => body.at(at - 50) }), eyes = connectEyes(EYES, sight, log);
const taken = (f) => { try { return fs.statSync(f).mtimeMs; } catch { return 0; } }; // the files carry the time the picture was taken (eyes/find.swift)
const dated = () => { const at = taken(`${EYE}.small`); try { return Date.now() - at < 2000 ? { data: fs.readFileSync(`${EYE}.small`).toString('base64'), at } : null; } catch { return null; } }, picture = () => dated()?.data ?? null;
const lean = () => { const p = body.at(taken(EYE) - 50) || body.pose(); return p ? ` ${p.fwd.toFixed(1)} ${p.right.toFixed(1)}` : ''; }; // how I leaned when that picture was taken
const floor = () => askFloor(FLOOR, `look${lean()}`), room = () => askFloor(FLOOR, `map${lean()}`), before = async () => { const [f, g] = await Promise.all([room(), glass(picture())]); return shut(f, g); };
const people = (deg, far) => { const p = body.pose(); return p ? guests.mayWalk(p, deg, far) : { go: Infinity }; }, stop = () => body.send('stop');
const end = async (code) => { alive = false; stop(); await wait(500); body.end(); eyes.end(); await wait(300); process.exit(code); }; process.on('SIGINT', () => end(1)); process.on('SIGTERM', () => end(1));
let s = null; for (let i = 0; i < 60 && !(s?.ready && body.pose()); i++) { await wait(500); s = await body.move('state'); }
if (!s?.ready || !body.pose()) { log(`not going: ${s?.why || 'the body tells me nothing'}`); await end(1); }
if (KEEP) try { if (trail.load(JSON.parse(fs.readFileSync(KEEP, 'utf8')), body.pose())) log(`  [body] I still know my ways: ${Object.keys(trail.places).join(', ') || 'no names yet'}`); } catch {}
setInterval(() => { const p = body.pose(); if (p?.up > 65) trail.add(p); }, 200).unref();
log(`  [body] -> go to ${goal}`); const all = { picture, home, people, alive: () => alive, log: (t) => log(`  [body] ${t}`) };
const r = await (STEPS ? goTo(goal, { ...all, floor, before, move: body.move, stop }) : flowTo(goal, { ...all, body, look: room, picture: dated, glass, trail })).catch((e) => ({ done: false, why: `something broke: ${e.message}`, minds: 0, metres: '?', seconds: '?' }));
log(`  [body] goto ${goal}: ${r.why}, ${r.steps ?? `${r.minds} thoughts, no fixed`} walks, ${r.metres} m, ${r.seconds} s`); console.log(r.map?.draw() || '');
if (KEEP && body.pose()) fs.writeFileSync(KEEP, JSON.stringify(trail.save(body.pose()))); await end(r.done ? 0 : 1);
