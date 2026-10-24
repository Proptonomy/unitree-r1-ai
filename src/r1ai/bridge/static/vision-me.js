// "Me": a small picture-in-picture of the laptop's webcam, with your skeleton, that turns your poses into the
// robot's built-in gestures, like `r1ai poses` (same rules: vision-poses.js, a port of poses.py; hold 0.8 s, wave
// 0.4 s, 8 s cooldown, lower your hands before the same gesture fires again). Opt-in: the camera starts only when
// you press "Me", and "Dry run" (on by default) shows what it would send without sending. Only POST /api/gesture,
// never while the pilot, a sequence, Follow or manual driving is going on.
// Loaded by vision-overlay.js, which passes in its helpers.
export function setupMe({ $, css, post, q, headers, PZ, BONES, busyElsewhere, toast }) {
  const btn = document.createElement("button");
  btn.id = "meToggle"; btn.className = "tool"; btn.setAttribute("aria-pressed", "false");
  btn.title = "Me: your webcam, with your poses sent to the robot as gestures (opt-in; dry run first)";
  btn.innerHTML = '<svg class="ico" viewBox="0 0 24 24"><rect x="3" y="6" width="13" height="12" rx="2"/><path d="M16 10l5-3v10l-5-3"/></svg><span class="lbl">Me</span>';
  $("overlayTools").prepend(btn);

  const panel = document.createElement("div");
  panel.id = "mePanel"; panel.className = "glass"; panel.hidden = true;
  panel.innerHTML = `
    <div class="mehead"><b>Me</b><span id="meFps"></span><button class="icon" id="meClose" aria-label="Close the webcam">✕</button></div>
    <div class="mevideo"><video id="meVideo" playsinline muted></video><canvas id="meCanvas"></canvas></div>
    <div id="mePose" class="mepose"><span id="meLabel">starting the camera…</span><i id="meBar"></i></div>
    <div class="merow">
      <label><input type="checkbox" id="meDry" checked> Dry run</label>
      <label title="Mirror: your left hand is the robot's right (as in a mirror)"><input type="checkbox" id="meMirror"> Mirror</label>
    </div>
    <div id="meResult" class="meresult" role="status"></div>`;
  $("popupLayer").append(panel);
  const P = (id) => panel.querySelector("#" + id);
  const video = P("meVideo"), canvas = P("meCanvas");

  let stream = null, worker = null, ready = false, busy = false, running = false, allowed = null;
  let clf = new PZ.PoseClassifier(), trig = null, lastPose = null, sending = false;
  let frames = 0, fpsT = performance.now();

  function place() {  // wide: just right of the left column (AI card, drive pad), so it covers neither
    if (panel.hidden || innerWidth <= 760) { panel.style.left = ""; return; }
    const right = Math.max(...["aiPanel", "drivePanel"].map((id) => $(id)).filter((e) => e && !e.hidden && e.offsetParent).map((e) => e.getBoundingClientRect().right), 0);
    panel.style.left = Math.round(Math.min(right + 12, innerWidth - panel.offsetWidth - 16)) + "px";
  }
  addEventListener("resize", place);
  async function start() {
    btn.setAttribute("aria-pressed", "true"); panel.hidden = false; running = true; place();
    P("meResult").textContent = ""; P("meLabel").textContent = "starting the camera…";
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
    } catch (e) { P("meLabel").textContent = "no webcam: " + ((e && e.message) || e); return; }
    if (!running) { stopTracks(); return; }
    video.srcObject = stream;
    await video.play().catch(() => {});
    trig = new PZ.GestureTrigger({ allowed: [] });
    await refreshAllowed();
    clf = new PZ.PoseClassifier({ mirror: P("meMirror").checked });
    if (!worker) {
      worker = new Worker("/static/vision-worker.js", { type: "module" });
      worker.onmessage = onWorker;
      worker.postMessage({ type: "init", sources: Object.assign({}, window.r1vision.sources, { only: "pose" }) });
    } else if (ready) loop();
    P("meLabel").textContent = "loading the pose model…";
  }
  // the robot's own gestures, as `r1ai poses` reads them; again every 10 s, in case the bridge wasn't answering
  async function refreshAllowed() {
    try {
      const st = await (await fetch(q("/api/state"), { signal: AbortSignal.timeout(3000) })).json();
      allowed = (st.gestures || []).filter((g) => PZ.GESTURES.includes(g));
      if (trig) trig.allowed = new Set(allowed);
    } catch (e) { /* keep the last list */ }
  }
  setInterval(() => { if (running) refreshAllowed(); }, 10000);
  function stopTracks() { if (stream) for (const t of stream.getTracks()) t.stop(); stream = null; video.srcObject = null; }
  function stop() {
    running = false; stopTracks(); panel.hidden = true; btn.setAttribute("aria-pressed", "false");
    const g = canvas.getContext("2d"); g.clearRect(0, 0, canvas.width, canvas.height);
  }
  btn.onclick = () => (running ? stop() : start());
  P("meClose").onclick = stop;
  P("meMirror").onchange = () => { clf = new PZ.PoseClassifier({ mirror: P("meMirror").checked }); };
  document.addEventListener("visibilitychange", () => { if (document.hidden && running) stop(); });  // no camera in a hidden tab

  function onWorker(ev) {
    const m = ev.data;
    if (m.type === "ready") { ready = true; if (running) loop(); return; }
    if (m.type === "error") { busy = false; if (m.of === "init") P("meLabel").textContent = "no pose model: " + m.error; return; }
    if (m.type !== "poses") return;
    busy = false;
    if (!running) return;
    frames++;
    const now = performance.now();
    if (now - fpsT >= 1000) { P("meFps").textContent = `${Math.round(frames * 1000 / (now - fpsT))} fps`; frames = 0; fpsT = now; }
    const t = m.t / 1000;
    lastPose = m.poses[0] || null;
    let label = null;
    if (lastPose) {
      const lm = [], vis = [];
      for (let i = 0; i < 33; i++) { lm.push(lastPose.world.slice(3 * i, 3 * i + 3)); vis.push(lastPose.lm[3 * i + 2]); }
      label = clf.update(lm, vis, t);
    } else clf.reset();
    const fire = trig.update(label, t);
    show(label, trig.status(t));
    drawMe();
    if (fire) send(fire, t);
    loop();
  }
  async function loop() {
    if (!running || !ready || busy || !video.videoWidth) { if (running && ready && !busy) setTimeout(loop, 100); return; }
    busy = true;
    try {
      const w = 480, h = Math.round(w * video.videoHeight / video.videoWidth);
      const bitmap = await createImageBitmap(video, { resizeWidth: w, resizeHeight: h });
      worker.postMessage({ type: "poseImage", bitmap, t: performance.now() }, [bitmap]);
    } catch (e) { busy = false; setTimeout(loop, 200); }
  }

  function show(label, st) {
    const name = (s) => s.replace(/_/g, " ");
    let text = label == null ? "…" : label === PZ.NEUTRAL ? "neutral (hands down)" : name(label);
    if (st.candidate && !st.allowed) text += " (not one of this robot's gestures)";
    else if (st.blocked) text += " (lower your hands to repeat)";
    else if (st.cooldownLeft > 0) text += ` (wait ${Math.ceil(st.cooldownLeft)} s)`;
    P("meLabel").textContent = text;
    P("meBar").style.width = Math.round(st.progress * 100) + "%";
  }
  function drawMe() {
    const W = video.clientWidth, H = video.clientHeight, dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(W * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    if (!lastPose) return;
    const L = lastPose.lm, Pt = (i) => [L[3 * i] * W, L[3 * i + 1] * H], seen = (i) => L[3 * i + 2] >= 0.5;
    g.lineCap = "round"; g.lineWidth = 3; g.strokeStyle = css("--ok") || "#34c759"; g.fillStyle = g.strokeStyle;
    for (const [a, b] of BONES) {
      if (!seen(a) || !seen(b)) continue;
      const [x0, y0] = Pt(a), [x1, y1] = Pt(b);
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    }
  }
  async function send(name, t) {
    if (P("meDry").checked) { result(`dry run: would send ${name.replace(/_/g, " ")}`); return; }
    if (sending) return;
    const why = await busyElsewhere();
    if (why) { result(`${name.replace(/_/g, " ")} not sent: ${why}`, "bad"); return; }
    sending = true;
    trig.holdOff(t + 30);  // nothing else fires before the robot has answered (some gestures answer only when done)
    result(`sending ${name.replace(/_/g, " ")}…`);
    try {
      const r = await fetch(q("/api/gesture"), { method: "POST", headers, body: JSON.stringify({ name }), signal: AbortSignal.timeout(15000) });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) result(`${name.replace(/_/g, " ")} refused: ${d.detail || r.statusText}`, "bad");
      else result(d.confirmed === false ? `${name.replace(/_/g, " ")} sent (the robot confirms it when done)` : `${name.replace(/_/g, " ")} sent`, "ok");
    } catch (e) { result(`${name.replace(/_/g, " ")}: ${e}`, "bad"); }
    finally {  // as poses_run: 8 s from the gesture, and never before the robot has answered
      sending = false;
      if (trig) trig.cooldownUntil = Math.max(t + trig.cooldownS, performance.now() / 1000);
    }
  }
  function result(text, cls) { const r = P("meResult"); r.textContent = text; r.className = "meresult" + (cls ? " " + cls : ""); }
  return { stop };
}
