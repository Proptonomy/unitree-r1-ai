import test from 'node:test'; import assert from 'node:assert/strict'; process.argv[1] = 'test'; const { trip } = await import('../sim/flow.sim.mjs');
const { inside } = await import('../flow.mjs');
test('the fence: only the floor in front of where I looked', () => { const f = { x: 1, y: 1, a: 170, far: 3, wide: 40 }; assert.ok(inside(f, -1, 1)); assert.ok(inside(f, -1.5, 0.2)); assert.ok(!inside(f, -2.5, 1)); assert.ok(!inside(f, 1, 2.5)); assert.ok(!inside(f, 3, 1)); assert.ok(inside(f, 1.1, 1.1)); });
test('three practice trips through the door, without stopping and without touching anything', async () => { for (let i = 0; i < 3; i++) { const r = await trip(); assert.ok(r.done, r.why); assert.equal(r.hits, 0); } });
