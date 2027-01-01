import test from 'node:test'; import assert from 'node:assert/strict'; import { CASES, ask, grade } from '../evals/mind_exam.mjs';
const mind = (text) => ({ mind: async () => ({ text }) }), one = (says) => CASES.find((c) => c[1] === says);
test('the conversation exam passes right answers and names what is wrong', async () => {
  assert.deepEqual((await ask(one('Can you wave?'), '', mind('Sure! <move>gesture wave</move>'))).bad, []); assert.match((await ask(one('Can you wave?'), '', mind('Sure!'))).bad[0], /moved nothing/);
  assert.deepEqual((await ask(one('Emma, are you coming to the table?'), '', mind('<wait/>'))).bad, []); assert.match((await ask(one('Emma, are you coming to the table?'), '', mind('I am coming!'))).bad[0], /talked into it/);
  assert.deepEqual((await ask(one("Hi robot, I'm Emma."), '', mind('Hello Emma! <note>Emma: a guest</note>'))).bad, []); assert.match(grade('Did you just turn around?', one('Did you just turn around?')[2], 'Yes, I did.')[0], /wrong or missing/);
  assert.match((await ask(one('Can you wave?'), '', { mind: async () => { throw new Error('timeout'); } })).bad[0], /no answer/); });
test('every question has something to be judged by', () => { for (const [kind, says, want] of CASES) assert.ok(kind && says && ['move', 'ask', 'note', 'quiet', 'wait', 'yes', 'no'].some((k) => k in want), says); });
