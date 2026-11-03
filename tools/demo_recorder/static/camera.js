// One camera: the device's own full-quality recording (MediaRecorder, sent to the server in 1 s pieces while it
// records), hand + body pose on every processed frame (in server time), and a small preview for the controller.
// Used by the phone page (cam.html) and for the Mac's own camera on the controller page.
import { Link } from "./sync.js";
import { loadPose, drawPose } from "./pose.js";

const QUALITY = {
  "1080p30": { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
  "720p60": { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
  "720p30": { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
};
const MIMES = ["video/mp4;codecs=avc1.640028", "video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
export const ROLES = { robot: "robot view (behind your shoulder)", side: "side view (across the bed)", top: "top view", other: "other" };
const POSE_HZ = 15;
const storage = (prefix) => (k, v) => {
  try { if (v === undefined) return localStorage.getItem(prefix + k); localStorage.setItem(prefix + k, v); } catch { return null; }
};

export class Camera {
  /** root: element to build in; opts: {preview: send previews to the controller, onState} */
  constructor(root, opts = {}) {
    this.root = root; this.opts = opts;
    const store = this.store = storage(opts.storeKey ?? "rec.");
    this.name = store("rec.name") || (opts.defaultName ?? `cam-${Math.random().toString(36).slice(2, 5)}`);
    this.role = store("rec.role") || opts.defaultRole || "side";
    this.quality = store("rec.quality") || "1080p30";
    this.state = "off"; this.msg = ""; this.take = null; this.sent = 0; this.rows = []; this.frames = 0;
    this.fps = 0; this.poseFps = 0; this.last = null; this.pose = null;
    this.build();
    this.link = new Link((m) => this.onMessage(m));
    this.link.setHello({ type: "hello", kind: "cam", name: this.name, role: this.role });
    setInterval(() => this.tickStats(), 1000);
    addEventListener("beforeunload", (e) => { if (["armed", "rec", "finishing"].includes(this.state)) e.preventDefault(); });
    if (opts.preview !== false) setInterval(() => this.sendPreview(), 400);
  }

  build() {
    this.root.classList.add("camera");
    this.root.innerHTML = `
      <div class="stage"><video playsinline muted autoplay></video><canvas class="overlay"></canvas>
        <div class="badge"><span class="dot"></span><span class="state">camera off</span></div>
        <button class="btn primary startcam">Start camera</button></div>
      <div class="camctl">
        <label>Name <input class="name" maxlength="20"></label>
        <label>Placement <select class="role">${Object.entries(ROLES).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select></label>
        <label>Camera <select class="device"><option value="">${this.opts.facing === "user" ? "default camera" : "back camera"}</option></select></label>
        <label>Quality <select class="quality">${Object.keys(QUALITY).map((q) => `<option>${q}</option>`).join("")}</select></label>
        <div class="stats mono"></div>
      </div>`;
    const q = (s) => this.root.querySelector(s);
    this.video = q("video"); this.canvas = q("canvas.overlay"); this.ctx = this.canvas.getContext("2d");
    this.el = { state: q(".state"), dot: q(".dot"), stats: q(".stats"), start: q(".startcam"), name: q(".name"),
                role: q(".role"), device: q(".device"), quality: q(".quality") };
    this.el.name.value = this.name; this.el.role.value = this.role; this.el.quality.value = this.quality;
    this.el.start.onclick = () => this.startCamera();
    this.el.name.onchange = () => { this.name = this.el.name.value.trim() || this.name; this.store("rec.name", this.name); this.hello(); };
    this.el.role.onchange = () => { this.role = this.el.role.value; this.store("rec.role", this.role); this.hello(); };
    this.el.device.onchange = () => this.startCamera();
    this.el.quality.onchange = () => { this.quality = this.el.quality.value; this.store("rec.quality", this.quality); this.startCamera(); };
  }
  hello() { this.link.setHello({ type: "hello", kind: "cam", name: this.name, role: this.role }); }

  setState(state, msg = "") {
    this.state = state; this.msg = msg;
    const txt = { off: "camera off", loading: "starting…", ready: "ready", armed: "starting recording…", rec: "REC",
                  finishing: "saving…", saved: "saved", error: "error" }[state] || state;
    this.el.state.textContent = msg ? `${txt} · ${msg}` : txt;
    this.root.dataset.state = state;
    this.link.send({ type: "status", state, msg, take: this.take, mb: +(this.sent / 1e6).toFixed(1) });
    this.opts.onState?.(this);
  }

  async startCamera() {
    if (this.recorder && this.recorder.state === "recording") return;
    this.setState("loading");
    this.stream?.getTracks().forEach((t) => t.stop());
    const dev = this.el.device.value;
    const video = { ...QUALITY[this.quality], ...(dev ? { deviceId: { exact: dev } } : { facingMode: this.opts.facing ?? "environment" }) };
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    } catch (e) {
      this.setState("error", e.name === "NotAllowedError" ? "camera not allowed" : e.message); return;
    }
    this.video.srcObject = this.stream; await this.video.play().catch(() => {});
    this.el.start.classList.add("hidden");
    try { this.wake = await navigator.wakeLock?.request("screen"); } catch { /* not supported */ }
    if (this.el.device.options.length <= 1) {
      const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
      this.el.device.innerHTML = `<option value="">${this.opts.facing === "user" ? "default camera" : "back camera"}</option>` +
        devs.map((d, i) => `<option value="${d.deviceId}">${d.label || "camera " + (i + 1)}</option>`).join("");
      if (dev) this.el.device.value = dev;
    }
    this.setState("ready", "loading pose model…");
    if (!this.pose) {
      try { this.pose = await loadPose(); } catch (e) { this.setState("ready", "no pose model: " + e.message); }
    }
    this.setState("ready");
    if (!this.looping) { this.looping = true; this.frameLoop(); }
  }

  frameLoop() {
    const v = this.video;
    const next = (cb) => (v.requestVideoFrameCallback ? v.requestVideoFrameCallback(cb) : requestAnimationFrame((t) => cb(t, {})));
    let lastPose = 0;
    const onFrame = (now, md) => {
      this.frames++;
      const tFrame = md.captureTime || md.expectedDisplayTime || now;
      if (this.pose && v.videoWidth && now - lastPose >= 1000 / POSE_HZ - 2) {
        lastPose = now;
        try {
          const res = this.pose.detect(v, now);
          this.last = res; this.poseCount = (this.poseCount || 0) + 1;
          if (this.state === "rec") this.rows.push({ t: Math.round(this.link.server(tFrame) * 10) / 10, ...res });
        } catch (e) { /* a frame the model refused: skip it */ }
        this.drawOverlay();
      }
      next(onFrame);
    };
    next(onFrame);
  }

  drawOverlay() {
    const v = this.video, c = this.canvas;
    if (c.width !== v.videoWidth) { c.width = v.videoWidth; c.height = v.videoHeight; }
    this.ctx.clearRect(0, 0, c.width, c.height);
    drawPose(this.ctx, this.last, c.width, c.height, this.pose, c.width / 640);
  }

  tickStats() {
    this.fps = this.frames; this.frames = 0; this.poseFps = this.poseCount || 0; this.poseCount = 0;
    const s = this.stream?.getVideoTracks()[0]?.getSettings() || {};
    const rec = this.state === "rec" ? ` · ${fmt((performance.now() - this.recT0) / 1000)} · ${(this.sent / 1e6).toFixed(1)} MB sent` : "";
    this.el.stats.textContent = `${s.width || "–"}×${s.height || "–"} · ${this.fps} fps · pose ${this.poseFps}/s · ` +
      `clock ±${this.link.rtt == null ? "?" : Math.round(this.link.rtt / 2)} ms${rec}`;
    if (this.state === "rec") this.el.state.textContent = `REC ${fmt((performance.now() - this.recT0) / 1000)}`;
  }

  sendPreview() {
    if (!this.stream || !this.video.videoWidth || !this.link.open) return;
    const w = 360, h = Math.round(w * this.video.videoHeight / this.video.videoWidth);
    this.thumb ??= document.createElement("canvas");
    const t = this.thumb; t.width = w; t.height = h;
    const g = t.getContext("2d"); g.drawImage(this.video, 0, 0, w, h);
    drawPose(g, this.last, w, h, this.pose || {}, w / 640);
    const s = this.stream.getVideoTracks()[0].getSettings();
    this.link.send({ type: "preview", jpg: t.toDataURL("image/jpeg", 0.55), state: this.state, take: this.take,
                     fps: this.fps, pose_fps: this.poseFps, hands: this.last?.hands.length ?? 0, body: !!this.last?.body,
                     res: `${s.width}x${s.height}`, mb: +(this.sent / 1e6).toFixed(1), rtt: this.link.rtt });
  }

  onMessage(m) {
    // the server's running take (on connect and on every change): a camera still recording another take, or one
    // when none runs, missed its stop (a dropped connection) and stops now
    if ((m.type === "welcome" || m.type === "roster") && this.recorder?.state === "recording" && m.take?.take !== this.take)
      this.finish({ at: this.link.server() });
    if (m.type === "welcome") this.id = m.id;
    else if (m.type === "_closed") this.el.stats.textContent = "reconnecting to the Mac…";
    else if (m.type === "start") this.arm(m);
    else if (m.type === "stop") this.finish(m);
  }

  arm(m) {
    if (!this.stream) { this.setState("error", "take started but the camera is off"); return; }
    if ((this.recorder && this.recorder.state === "recording") || this.pending) return;
    this.take = m.take; this.sent = 0; this.rows = []; this.seq = 0; this.queue = Promise.resolve(); this.failed = 0;
    this.poseSent = false; this.poseRows = 0; this.poseLost = false;
    this.mime = MIMES.find((t) => window.MediaRecorder?.isTypeSupported?.(t)) || "";
    this.ext = this.mime.includes("mp4") ? "mp4" : "webm";
    const s = this.stream.getVideoTracks()[0].getSettings();
    this.recorder = new MediaRecorder(this.stream, { ...(this.mime ? { mimeType: this.mime } : {}),
      videoBitsPerSecond: (s.height || 1080) >= 1000 ? 12e6 : 8e6 });
    this.recorder.ondataavailable = (e) => { if (e.data.size) this.upload(e.data, this.seq++); this.flushPose(); };
    this.recorder.onstart = () => { this.recStart = this.link.server(); this.recT0 = performance.now(); this.setState("rec"); };
    this.recorder.onstop = () => this.afterStop();
    this.setState("armed");
    this.startAt = m.at;
    const wait = this.link.local(m.at) - performance.now();
    this.pending = setTimeout(() => { this.pending = null; this.recorder.start(1000); }, Math.max(0, Math.min(wait, 5000)));
  }

  flushPose(final = false) {
    const rows = this.rows.splice(0), take = this.take, cam = encodeURIComponent(this.name), first = !this.poseSent;
    this.poseRows = (this.poseRows || 0) + rows.length;
    if (!rows.length && !final) return this.queue;
    this.poseSent = true;
    const body = rows.map((r) => JSON.stringify(r)).join("\n") + (rows.length ? "\n" : "");
    this.queue = this.queue.then(() => fetch(`/api/take/${take}/file?cam=${cam}&name=pose.jsonl&append=${first ? 0 : 1}`,
                                             { method: "POST", body }).catch(() => { this.poseLost = true; }));
    return this.queue;
  }

  upload(blob, seq) {
    const take = this.take, cam = this.name, ext = this.ext;
    this.queue = this.queue.then(async () => {
      for (let i = 0; i < 6; i++) {
        try {
          const r = await fetch(`/api/take/${take}/piece?cam=${encodeURIComponent(cam)}&seq=${seq}&ext=${ext}`, { method: "POST", body: blob });
          if (r.ok) { this.sent += blob.size; return; }
          if (r.status === 409) { this.failed++; return; }
        } catch { /* network: retry */ }
        await new Promise((res) => setTimeout(res, 500 * (i + 1)));
      }
      this.failed++;
    });
  }

  finish(m) {
    if (this.pending) {        // stopped before it started (a late start): never start
      clearTimeout(this.pending); this.pending = null; this.setState("ready", "take ended before this camera started"); return;
    }
    if (!this.recorder || this.recorder.state !== "recording") return;
    setTimeout(() => { if (this.recorder.state === "recording") { this.recStop = this.link.server(); this.recorder.stop(); } },
               Math.max(0, this.link.local(m.at) - performance.now()));
  }

  async afterStop() {
    this.setState("finishing");
    await this.flushPose(true);
    const take = this.take, cam = encodeURIComponent(this.name);
    const s = this.stream.getVideoTracks()[0].getSettings();
    const info = { name: this.name, role: this.role, file: `${this.name}.${this.ext}`, mime: this.mime,
                   width: s.width, height: s.height, frame_rate: s.frameRate, device: s.deviceId ? this.el.device.selectedOptions[0]?.text : "",
                   quality: this.quality, rec_start_ms: this.recStart, rec_stop_ms: this.recStop,
                   start_lag_ms: this.startAt ? Math.round(this.recStart - this.startAt) : null,
                   clock: { offset_ms: this.link.offset, rtt_ms: this.link.rtt }, pieces: this.seq, pieces_lost: this.failed,
                   pose: { model: "MediaPipe tasks-vision 0.10.14: hand_landmarker float16, pose_landmarker_lite", hz: POSE_HZ,
                           rows: this.poseRows, upload_failed: !!this.poseLost, note: "hand 'side' is MediaPipe's handedness, named as in a mirror" },
                   user_agent: navigator.userAgent };
    try {
      await fetch(`/api/take/${take}/file?cam=${cam}&name=json`, { method: "POST", body: JSON.stringify(info, null, 1) });
      const lag = info.start_lag_ms;
      this.setState("saved", `${(this.sent / 1e6).toFixed(1)} MB${this.failed ? `, ${this.failed} pieces lost` : ""}` +
                             (lag > 500 ? `, started ${(lag / 1000).toFixed(1)} s late` : ""));
    } catch (e) { this.setState("error", "upload failed: " + e.message); }
  }
}

export const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
