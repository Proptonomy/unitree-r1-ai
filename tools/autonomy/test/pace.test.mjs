import test from 'node:test'; import assert from 'node:assert/strict'; import { allowed, LEAD } from '../pace.mjs';
// Wi-Fi that stops for `gap` ms now and then and then delivers everything; a speaker with 200 ms of its own. How many ms of speech broke up, and when did it start?
const talk = (lead, gap, every = 1500) => { const speech = 200, from = 50; let sent = 0, inPipe = [], arrived = 0, played = 0, broken = 0, first = null;
  for (let ms = 0; ms < 9000; ms += 10) { const q = sent - from, talking = ms >= from * 20 && q < speech; while (sent < allowed(ms, talking, lead)) { inPipe.push(sent); sent++; } const stuck = ms % every < gap && ms > 1100; if (!stuck) { arrived += inPipe.length; inPipe = []; }
    if (ms >= 200 && ms % 20 === 0) { if (played < arrived) { if (played === from && first === null) first = ms; played++; } else if (played >= from && played < from + speech) broken += 20; } } return { broken, first }; };
test('gaps of 0.6 s break my words without the lead and not with it', () => { const old = talk(0, 600), now = talk(LEAD, 600); assert.ok(old.broken > 300, `old ${old.broken}`); assert.equal(now.broken, 0); assert.equal(now.first, old.first); });
test('silence is never sent ahead', () => { assert.equal(allowed(1000, false), 51); assert.equal(allowed(1000, true), 51 + LEAD); });
