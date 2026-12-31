import test from 'node:test'; import assert from 'node:assert/strict'; process.argv[1] = 'test'; const { trip } = await import('../sim/flow.sim.mjs');
test('three practice trips through the door, without stopping and without touching anything', async () => { for (let i = 0; i < 3; i++) { const r = await trip(); assert.ok(r.done, r.why); assert.equal(r.hits, 0); } });
