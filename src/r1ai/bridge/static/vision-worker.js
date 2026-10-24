// Module worker for the viewer's object detection and click-to-segment (MediaPipe Tasks Vision, Apache-2.0).
// Runs off the page's main thread, so a slow detection never delays keyboard driving or STOP.
// Messages in:  {type: "init", sources}        -> {type: "ready", delegate, model, from} | {type: "error", error}
//               {type: "detect", bitmap, t}    -> {type: "det", t, dets, sig, ms}
//               {type: "segment", bitmap, x, y, id} -> {type: "seg", id, w, h, mask, ms}  (mask: Uint8Array, 1 = object)
let vision = null, detector = null, segmenter = null, fileset = null, segmenterInit = null;
const sigCanvas = new OffscreenCanvas(24, 14), sigCtx = sigCanvas.getContext("2d", { willReadFrequently: true });

// [local, remote]: the bridge's cached copy when it has one, else the internet. Only the local copy is probed:
// Google's model bucket answers some HEAD requests without CORS headers, which a probe would read as "missing".
async function pick([local, remote]) {
  try { if ((await fetch(local, { method: "HEAD", cache: "no-store" })).ok) return local; } catch (e) { /* use remote */ }
  return remote;
}

async function init(src) {
  // the library: the bridge's local copy first (events with bad internet), then the CDN
  let from = null;
  for (const [name, base] of src.libs) {
    try { vision = await import(base + "/vision_bundle.mjs"); from = { name, base }; break; } catch (e) { /* next */ }
  }
  if (!vision) throw new Error("could not load MediaPipe (no local copy and no internet?)");
  // a module worker needs the ES-module build of the wasm
  fileset = await vision.FilesetResolver.forVisionTasks(from.base + "/wasm", true);
  const detUrls = { lite2: await pick(src.models.lite2), lite0: await pick(src.models.lite0) };
  // Lite2 on the GPU (~43 ms per frame in headless Chrome); on the CPU only the smaller Lite0 keeps up (~60 ms vs ~190 ms)
  const tries = [["GPU", "lite2"], ["GPU", "lite0"], ["CPU", "lite0"]];
  let err = null;
  const skipped = [];  // why a better option was not used, shown in the viewer's status tooltip
  for (const [delegate, model] of tries) {
    try {
      detector = await vision.ObjectDetector.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: detUrls[model], delegate },
        runningMode: "VIDEO", scoreThreshold: src.scoreThreshold, maxResults: 25,
      });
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

// a tiny greyscale thumbnail sum: changes whenever the picture does (sensor noise included), equal when the stream froze
function signature(bitmap) {
  sigCtx.drawImage(bitmap, 0, 0, sigCanvas.width, sigCanvas.height);
  const d = sigCtx.getImageData(0, 0, sigCanvas.width, sigCanvas.height).data;
  let h = 0;
  for (let i = 0; i < d.length; i += 4) h = (h * 31 + d[i] + 2 * d[i + 1] + d[i + 2]) >>> 0;
  return h;
}

let lastTs = 0;
onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.type === "init") { await init(m.sources); return; }
    if (m.type === "detect") {
      const t0 = performance.now();
      const ts = Math.max(lastTs + 1, Math.round(m.t));  // VIDEO mode needs increasing timestamps
      lastTs = ts;
      const W = m.bitmap.width, H = m.bitmap.height;
      const r = detector.detectForVideo(m.bitmap, ts);
      const sig = signature(m.bitmap);
      m.bitmap.close();
      const dets = r.detections.map((d) => ({
        label: d.categories[0].categoryName, score: d.categories[0].score,
        box: { x: d.boundingBox.originX / W, y: d.boundingBox.originY / H, w: d.boundingBox.width / W, h: d.boundingBox.height / H },
      }));
      postMessage({ type: "det", t: m.t, dets, sig, ms: performance.now() - t0 });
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
