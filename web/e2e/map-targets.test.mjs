import { test } from "node:test";
import assert from "node:assert/strict";
import { canvasToWorld, mapObjects, pickObject, targetRef } from "../src/lib/map-targets.ts";

test("memory and simulator transforms use their different axes and CSS pixel dimensions", () => {
  const xf = { s: 20, cx: 2, cy: 3, W: 400, H: 200 };
  assert.deepEqual(canvasToWorld("sim", 240, 80, xf), [4, 4]);
  assert.deepEqual(canvasToWorld("memory", 240, 80, xf), [4, -4]);
});

test("rotated boxes, circular objects, and door segments have real hit footprints", () => {
  const objects = mapObjects("sim", { name: "test", boxes: [{ name: "bench", pos: [0, 0], size: [4, 1], yaw_deg: 90 }],
    pillars: [{ name: "post", pos: [4, 0], r: 0.3 }], door: { name: "exit", a: [5, 0], b: [5, 3] } });
  assert.equal(pickObject(objects, 0, 1.7, 0.1)?.label, "bench");
  assert.equal(pickObject(objects, 1.7, 0, 0.1), null);
  assert.equal(pickObject(objects, 4.35, 0, 0.1)?.label, "post");
  assert.equal(pickObject(objects, 5.08, 2.9, 0.1)?.label, "exit");
  assert.equal(pickObject(objects, 9, 9, 0.2), null);
});

test("landmark identity survives duplicate labels and does not include browser coordinates in pilot reference", () => {
  const objects = mapObjects("memory", { map_id: "new-map", landmarks: [{ id: 1, label: "chair", x: 0, y: 1 }, { id: 2, label: "chair", x: 3, y: 1 }] });
  const picked = pickObject(objects, 3, 1, 0.2);
  assert.equal(picked.key, "2");
  assert.deepEqual(targetRef(picked), { source: "memory", kind: "landmark", key: "2", map_id: "new-map", label: "chair" });
  assert.deepEqual(mapObjects("memory", { landmarks: [{ id: 1, x: 0, y: 1 }] }), []);
});

test("moving people use stable IDs and small targets allow a touch-sized tolerance", () => {
  const objects = mapObjects("sim", { people: [{ id: "p2", pos: [2, 3] }], animals: [{ id: "dog1", kind: "dog", pos: [5, 6] }] });
  assert.equal(pickObject(objects, 2.4, 3, 0.3)?.key, "p2");
  assert.equal(objects[1].label, "Dog dog1");
});
