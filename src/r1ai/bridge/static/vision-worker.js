// Module worker for the viewer's object detection and click-to-segment (MediaPipe Tasks Vision, Apache-2.0).
// Runs off the page's main thread, so a slow detection never delays keyboard driving or STOP.
// Messages in:  {type: "init", sources}        -> {type: "ready", delegate, model, from} | {type: "error", error}
//               {type: "detect", bitmap, t}    -> {type: "det", t, dets, sig, ms}  (two passes, see detectAll)
//               {type: "segment", bitmap, x, y, id} -> {type: "seg", id, w, h, mask, ms}  (mask: Uint8Array, 1 = object)
//               detect with pose: true also returns poses for the two biggest people (see posesFor)
//               {type: "poseImage", bitmap, t} -> {type: "poses", t, poses, ms}  (one person, the whole picture: the webcam)
// init with sources.only === "pose" loads just the pose model (the webcam's own worker).
let vision = null, detector = null, segmenter = null, fileset = null, segmenterInit = null, src = null;
let poser = null, poserInit = null, delegateUsed = "GPU";
const sigCanvas = new OffscreenCanvas(24, 14), sigCtx = sigCanvas.getContext("2d", { willReadFrequently: true });

// [local, remote]: the bridge's cached copy when it has one, else the internet. Only the local copy is probed:
// Google's model bucket answers some HEAD requests without CORS headers, which a probe would read as "missing".
async function pick([local, remote]) {
  try { if ((await fetch(local, { method: "HEAD", cache: "no-store" })).ok) return local; } catch (e) { /* use remote */ }
  return remote;
}

async function init(sources) {
  src = sources;
  await import("/static/vision-follow.js");  // pure helpers, incl. mergePasses (unit-tested in tests/js)
  // the library: the bridge's local copy first (events with bad internet), then the CDN
  let from = null;
  for (const [name, base] of src.libs) {
    try { vision = await import(base + "/vision_bundle.mjs"); from = { name, base }; break; } catch (e) { /* next */ }
  }
  if (!vision) throw new Error("could not load MediaPipe (no local copy and no internet?)");
  // a module worker needs the ES-module build of the wasm
  fileset = await vision.FilesetResolver.forVisionTasks(from.base + "/wasm", true);
  if (src.only === "pose") {
    await ensurePose();
    postMessage({ type: "ready", delegate: delegateUsed, model: "pose_lite", from: from.name, skipped: [] });
    return;
  }
  const detUrls = { lite2: await pick(src.models.lite2), lite0: await pick(src.models.lite0) };
  // Lite2 on the GPU (~43 ms per frame in headless Chrome); on the CPU only the smaller Lite0 keeps up (~60 ms vs ~190 ms)
  const tries = [["GPU", "lite2"], ["GPU", "lite0"], ["CPU", "lite0"]];
  let err = null;
  const skipped = [];  // why a better option was not used, shown in the viewer's status tooltip
  for (const [delegate, model] of tries) {
    try {
      detector = await vision.ObjectDetector.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: detUrls[model], delegate },
        runningMode: "IMAGE", scoreThreshold: src.scoreThreshold, maxResults: 25,
      });
      delegateUsed = delegate;
      postMessage({ type: "ready", delegate, model, from: from.name, skipped });
      segmenterInit = (async () => {
        const segUrl = await pick(src.models.seg);
        // each task loads the wasm glue once and MediaPipe clears its global after use; a module import is cached,
        // so the second task needs its own URL to run the glue again ("ModuleFactory not set" otherwise)
        const own = Object.assign({}, fileset, { wasmLoaderPath: fileset.wasmLoaderPath + "?task=segmenter" });
        segmenter = await vision.InteractiveSegmenter.createFromOptions(own, {
          baseOptions: { modelAssetPath: segUrl, delegate },
          outputCategoryMask: true, outputConfidenceMasks: false,
        });
      })();
      segmenterInit.catch(() => {});
      return;
    } catch (e) { err = e; skipped.push(`${model} on ${delegate}: ${(e && e.message) || e}`); }
  }
  throw err || new Error("no detection model reachable");
}

// -- skeletons: MediaPipe PoseLandmarker (lite), loaded on first use
function ensurePose() {
  if (!poserInit) {
    poserInit = (async () => {
      const url = await pick(src.models.pose);
      const own = Object.assign({}, fileset, { wasmLoaderPath: fileset.wasmLoaderPath + "?task=pose" });  // see the segmenter
      for (const delegate of delegateUsed === "GPU" ? ["GPU", "CPU"] : ["CPU"]) {
        try {
          poser = await vision.PoseLandmarker.createFromOptions(own, {
            baseOptions: { modelAssetPath: url, delegate }, runningMode: "IMAGE", numPoses: 1,
            minPoseDetectionConfidence: 0.3, minPosePresenceConfidence: 0.3, minTrackingConfidence: 0.3,
          });
          delegateUsed = delegate;
          return;
        } catch (e) { if (delegate === "CPU") throw e; }
      }
    })();
    poserInit.catch(() => { poserInit = null; });
  }
  return poserInit;
}

// One pose from a landmarker result, in the given crop's coordinates mapped back to the whole picture:
// lm = [x, y, visibility] * 33 (0..1 of the picture), world = [x, y, z] * 33 (metres, MediaPipe's world frame).
function onePose(r, c) {
  if (!r.landmarks || !r.landmarks.length) return null;
  const l = r.landmarks[0], w = r.worldLandmarks[0];
  return {
    lm: l.flatMap((p) => [c.x + c.w * p.x, c.y + c.h * p.y, p.visibility ?? 1]),
    world: w.flatMap((p) => [p.x, p.y, p.z]),
  };
}

// Skeletons for the two biggest people: each from a padded crop around its box, so people a few metres away
// on the fisheye are big enough for the pose model (which looks at a 256 px person).
async function posesFor(bitmap, dets) {
  await ensurePose();
  const people = dets.filter((d) => d.label === "person" && d.score >= 0.25 && d.box.h >= 0.12)
    .sort((a, b) => b.box.w * b.box.h - a.box.w * a.box.h).slice(0, 2);
  const out = [];
  for (const d of people) {
    const b = d.box, padX = b.w * 0.35 + 0.01, padY = b.h * 0.12;
    const c = { x: Math.max(0, b.x - padX), y: Math.max(0, b.y - padY) };
    c.w = Math.min(1, b.x + b.w + padX) - c.x; c.h = Math.min(1, b.y + b.h + padY) - c.y;
    const sw = Math.max(8, Math.round(c.w * bitmap.width)), sh = Math.max(8, Math.round(c.h * bitmap.height));
    const crop = await createImageBitmap(bitmap, Math.round(c.x * bitmap.width), Math.round(c.y * bitmap.height), sw, sh);
    const p = onePose(poser.detect(crop), c);
    crop.close();
    if (p) out.push(Object.assign(p, { box: b }));
  }
  return out;
}

// a tiny greyscale thumbnail sum: changes whenever the picture does (sensor noise included), equal when the stream froze
function signature(bitmap) {
  sigCtx.drawImage(bitmap, 0, 0, sigCanvas.width, sigCanvas.height);
  const d = sigCtx.getImageData(0, 0, sigCanvas.width, sigCanvas.height).data;
  let h = 0;
  for (let i = 0; i < d.length; i += 4) h = (h * 31 + d[i] + 2 * d[i + 1] + d[i + 2]) >>> 0;
  return h;
}

// Two passes per frame: the whole picture, and the centre (src.crop, where the robot is heading) at twice the
// resolution. The fisheye makes things small: at the detector's 448 px a person 2.5 m away is ~70 px tall and
// scores 0.1-0.25; in the zoomed centre the same person scores 0.5-0.7, and a small dog at 2-4 m 0.8 instead of
// nothing (venue sim, 2026-10-24). Boxes from the centre pass are mapped back to whole-frame coordinates.
function toDets(r, W, H, c) {
  return r.detections.map((d) => ({
    label: d.categories[0].categoryName, score: d.categories[0].score,
    box: { x: c.x + c.w * d.boundingBox.originX / W, y: c.y + c.h * d.boundingBox.originY / H, w: c.w * d.boundingBox.width / W, h: c.h * d.boundingBox.height / H },
  }));
}
async function detectAll(bitmap) {
  const W = src.detectWidth, H = Math.round(W * bitmap.height / bitmap.width), c = src.crop;
  const whole = await createImageBitmap(bitmap, { resizeWidth: W, resizeHeight: H, resizeQuality: "medium" });
  const full = toDets(detector.detect(whole), W, H, { x: 0, y: 0, w: 1, h: 1 });
  whole.close();
  if (!c) return full;
  const sx = c.x * bitmap.width, sy = c.y * bitmap.height, sw = c.w * bitmap.width, sh = c.h * bitmap.height;
  const ch = Math.round(W * sh / sw);
  const zoom = await createImageBitmap(bitmap, sx, sy, sw, sh, { resizeWidth: W, resizeHeight: ch, resizeQuality: "medium" });
  const centre = toDets(detector.detect(zoom), W, ch, c);
  zoom.close();
  return self.R1Follow.mergePasses(full, centre, c);
}
onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.type === "init") { await init(m.sources); return; }
    if (m.type === "detect") {
      const t0 = performance.now();
      const dets = await detectAll(m.bitmap);
      let poses = null;
      if (m.pose) { try { poses = await posesFor(m.bitmap, dets); } catch (e) { poses = { error: String((e && e.message) || e) }; } }
      const sig = signature(m.bitmap);
      m.bitmap.close();
      postMessage({ type: "det", t: m.t, dets, poses, sig, ms: performance.now() - t0 });
      return;
    }
    if (m.type === "poseImage") {
      const t0 = performance.now();
      await ensurePose();
      const p = onePose(poser.detect(m.bitmap), { x: 0, y: 0, w: 1, h: 1 });
      m.bitmap.close();
      postMessage({ type: "poses", t: m.t, poses: p ? [p] : [], ms: performance.now() - t0 });
      return;
    }
    if (m.type === "segment") {
      const t0 = performance.now();
      if (segmenterInit) await segmenterInit;
      if (!segmenter) throw new Error("segmentation model unavailable");
      let out = null;
      segmenter.segment(m.bitmap, { keypoint: { x: m.x, y: m.y } }, (res) => {
        const cm = res.categoryMask;
        const raw = cm.getAsUint8Array();
        // magic_touch marks the object with 0 and the rest with 255 in 0.10.x; normalise to 1 = object
        const mask = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) mask[i] = raw[i] < 128 ? 1 : 0;
        out = { w: cm.width, h: cm.height, mask };
      });
      m.bitmap.close();
      postMessage({ type: "seg", id: m.id, ...out, ms: performance.now() - t0 }, [out.mask.buffer]);
      return;
    }
  } catch (e) {
    if (m.bitmap) try { m.bitmap.close(); } catch (_) {}
    postMessage({ type: "error", of: m.type, id: m.id, t: m.t, error: String((e && e.message) || e) });
  }
};
