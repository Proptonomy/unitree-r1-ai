// Hand (21 points each, both hands) and body (33 points) pose with MediaPipe, the same library and hand model as
// the teleop game's webcam input. Runs on the device that owns the camera.
const MP = "0.10.14";
const BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP}`;
const MODELS = "https://storage.googleapis.com/mediapipe-models";
export const LEFT = "#5aa2ff", RIGHT = "#ff9440", BODY = "rgba(230,228,224,0.75)";

export async function loadPose({ body = true } = {}) {
  const { FilesetResolver, HandLandmarker, PoseLandmarker } = await import(`${BASE}/vision_bundle.mjs`);
  const fs = await FilesetResolver.forVisionTasks(`${BASE}/wasm`);
  const make = async (Cls, opts) => {
    try { return await Cls.createFromOptions(fs, { ...opts, baseOptions: { ...opts.baseOptions, delegate: "GPU" } }); }
    catch { return await Cls.createFromOptions(fs, { ...opts, baseOptions: { ...opts.baseOptions, delegate: "CPU" } }); }
  };
  const hands = await make(HandLandmarker, {
    baseOptions: { modelAssetPath: `${MODELS}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task` },
    runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  const pose = body ? await make(PoseLandmarker, {
    baseOptions: { modelAssetPath: `${MODELS}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task` },
    runningMode: "VIDEO", numPoses: 1,
  }) : null;
  let last = -1;
  return {
    HAND: HandLandmarker.HAND_CONNECTIONS, BODY: PoseLandmarker.POSE_CONNECTIONS,
    /** one frame: {hands: [{side, score, lm: [[x,y,z]x21], world: [[x,y,z]x21]}], body: {lm: [[x,y,z,vis]x33], world} | null} */
    detect(video, tMs) {
      const t = Math.max(tMs, last + 1); last = t;           // MediaPipe needs increasing timestamps
      const h = hands.detectForVideo(video, t);
      const out = { hands: [], body: null };
      const r4 = (v) => Math.round(v * 1e4) / 1e4;
      (h.landmarks || []).forEach((lm, i) => {
        const c = (h.handedness || h.handednesses || [])[i]?.[0] || {};
        out.hands.push({ side: c.categoryName || "?", score: r4(c.score || 0), lm: lm.map((p) => [r4(p.x), r4(p.y), r4(p.z)]),
                         world: (h.worldLandmarks?.[i] || []).map((p) => [r4(p.x), r4(p.y), r4(p.z)]) });
      });
      if (pose) {
        const p = pose.detectForVideo(video, t);
        if (p.landmarks?.[0]) out.body = { lm: p.landmarks[0].map((q) => [r4(q.x), r4(q.y), r4(q.z), r4(q.visibility ?? 0)]),
                                           world: (p.worldLandmarks?.[0] || []).map((q) => [r4(q.x), r4(q.y), r4(q.z)]) };
      }
      return out;
    },
  };
}

/** Draw a frame's pose on a 2D context of size w x h (landmarks are normalised 0..1). */
export function drawPose(ctx, res, w, h, conn, scale = 1) {
  if (!res) return;
  const line = (pts, pairs, color, width) => {
    ctx.strokeStyle = color; ctx.lineWidth = width * scale; ctx.beginPath();
    for (const { start, end } of pairs) {
      const a = pts[start], b = pts[end];
      if (!a || !b || (a[3] !== undefined && (a[3] < 0.5 || b[3] < 0.5))) continue;
      ctx.moveTo(a[0] * w, a[1] * h); ctx.lineTo(b[0] * w, b[1] * h);
    }
    ctx.stroke();
  };
  if (res.body && conn.BODY) line(res.body.lm, conn.BODY, BODY, 2);
  for (const hd of res.hands) {
    // MediaPipe names the hands as if the image were a mirror (a selfie): from a camera looking at you it's swapped
    const color = hd.side === "Left" ? RIGHT : LEFT;
    line(hd.lm, conn.HAND, color, 3);
    ctx.fillStyle = color;
    for (const p of hd.lm) { ctx.beginPath(); ctx.arc(p[0] * w, p[1] * h, 2.5 * scale, 0, 7); ctx.fill(); }
  }
}
