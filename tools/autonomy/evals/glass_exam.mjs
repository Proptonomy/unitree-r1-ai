// The glass exam: may I walk ahead here? A miss (glass I don't name) must never happen; a false alarm only costs a detour.
//   node glass_exam.mjs FOLDER     FOLDER/truth.json: { "picture-01": ["left", ""], ... } = [what must be named, what must not be], each one of left, ahead, right or empty;
//   the pictures lie beside it as picture-01.jpg. Every picture is asked twice, because the model does not always answer alike. The model comes from model.mjs
import fs from 'node:fs'; import path from 'node:path'; import { glass } from '../glass.mjs';
const D = process.argv[2]; if (!D) { console.error('which folder? node glass_exam.mjs FOLDER'); process.exit(1); }
const Q = JSON.parse(fs.readFileSync(path.join(D, 'truth.json'), 'utf8')), jobs = Object.entries(Q).flatMap((q) => [q, q]), ms = [], bad = []; let miss = 0, alarm = 0, empty = 0, need = 0;
await Promise.all(Array.from({ length: 4 }, async () => { while (jobs.length) { const [k, [must, never]] = jobs.shift(), t = Date.now(), g = await glass(fs.readFileSync(path.join(D, `${k}.jpg`)).toString('base64')); ms.push(Date.now() - t); if (must) need++;
  if (!g.ok) { empty++; bad.push(`${k}: ${g.why}`); } else { if (must && !g.where.includes(must)) { miss++; bad.push(`${k}: MISSED ${must}, said ${g.where.join('+') || 'none'}`); } if (never && g.where.includes(never)) { alarm++; bad.push(`${k}: false alarm ${never}`); } } } }));
ms.sort((a, b) => a - b); console.log(bad.sort().join('\n')); console.log(JSON.stringify({ n: ms.length, must_see: need, missed: miss, false_alarms: alarm, no_answer: empty, ms_middle: ms[ms.length >> 1], ms_slow: ms[Math.floor(ms.length * 0.9)] }));
