// The "3rd person" view: what the robot knows, in 3D, around a chase camera. Loaded on demand (its own chunk with
// three.js), so the default POV viewer stays as small as before.
//
// Everything is in the memory map frame (x forward, y left, z up, metres): the dead-reckoned pose and path from
// GET /api/memory (mapStore.mem, polled by maps.ts), the occupancy cells the obstacle scanner marked, and the live
// point cloud the depth worker builds from the recorded keyframes (GET /api/recon/live/points, geometry.pack_points
// chunks). The sim's true walls are deliberately not drawn: this view shows only what the robot itself has built.
// The live head camera (#cam, one MJPEG stream) is copied into the picture-in-picture canvas each frame, and that
// canvas is also the texture on the camera frustum in the scene, so there is still only one stream from the robot.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { q } from "./api";
import { bodyPose, mapStore } from "./maps";
import { DARK_LINKS, linkFrames } from "./r1Body";
import { R1_AIR_MESHES } from "./r1Meshes";

const CAM_HEIGHT = 1.05, CAM_PITCH = (20 * Math.PI) / 180;  // head camera, as in r1ai.recon.geometry
const RINGS: [number, number][] = [[1, 0xe9b44c], [2, 0xffffff], [3, 0x9aa7a3], [5, 0x6f7c78]];
const CELL = 0.12;  // obstacle grid cell (obstacle.OccupancyGrid.cell_m)

function textSprite(text: string, x: number, y: number) {
  const c = document.createElement("canvas"); c.width = 128; c.height = 56;
  const g = c.getContext("2d")!;
  g.fillStyle = "rgba(0,0,0,0.55)"; g.beginPath(); g.roundRect(8, 8, 112, 40, 8); g.fill();
  g.fillStyle = "#ffffff"; g.font = "600 26px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(text, 64, 29);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true }));
  sp.scale.set(0.42, 0.18, 1); sp.position.set(x, y, 0.06); sp.renderOrder = 8;
  return sp;
}

/** A landmark's name tag: as wide as its text, so "dining table" fits. */
function tagSprite(text: string, z: number) {
  const c = document.createElement("canvas"), g = c.getContext("2d")!, font = "600 24px system-ui, sans-serif";
  g.font = font;
  const w = Math.min(320, Math.ceil(g.measureText(text).width) + 28);
  c.width = w; c.height = 44;
  g.fillStyle = "rgba(20,16,8,0.72)"; g.beginPath(); g.roundRect(2, 2, w - 4, 40, 10); g.fill();
  g.fillStyle = "#ffd58a"; g.font = font; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, w / 2, 23);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true }));
  sp.scale.set(0.16 * w / 44, 0.16, 1); sp.position.set(0, 0, z + 0.12); sp.renderOrder = 9;
  return sp;
}

export type ColorMode = "photo" | "distance" | "height";
export type CamMode = "chase" | "top";

export interface WorldStats { points: number; chunks: number; session: string | null; recording: boolean }

export function createWorld(host: HTMLElement, pip: HTMLCanvasElement, onStats: (s: WorldStats) => void) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
  renderer.domElement.className = "w3dCanvas";
  host.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0d1110);
  scene.fog = new THREE.Fog(0x0d1110, 14, 40);
  const camera = new THREE.PerspectiveCamera(60, 1, 0.05, 200);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.maxPolarAngle = Math.PI * 0.49;  // never under the floor
  controls.minDistance = 0.8; controls.maxDistance = 25;
  scene.add(new THREE.HemisphereLight(0xdfe8e4, 0x20262a, 1.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(3, 2, 6); scene.add(sun);

  // floor grid in the xy plane (GridHelper is xz)
  const grid = new THREE.GridHelper(40, 40, 0x3a4744, 0x232b29);
  grid.rotation.x = Math.PI / 2; (grid.material as THREE.Material).transparent = true; (grid.material as THREE.Material).opacity = 0.7;
  scene.add(grid);

  // the robot: the same R1 AIR meshes and live joints as the Robot panel's 3D figure (bodyPose, linkFrames), its heading,
  // the 1 m / 2 m rings, the head-camera frustum showing the feed. Built once from the bundled meshes; per frame only the
  // 19 link matrices change. The body is lifted so the lower foot stands on the floor, so walking legs step on it, and
  // drawn after the live picture (which is in front of it from the chase camera), so raised arms are not hidden by it.
  const robot = new THREE.Group(); scene.add(robot);
  const shell = new THREE.MeshStandardMaterial({ color: 0xc4cad0, roughness: 0.55, metalness: 0.25, flatShading: true, side: THREE.DoubleSide });
  const dark = new THREE.MeshStandardMaterial({ color: 0x3d444b, roughness: 0.7, flatShading: true, side: THREE.DoubleSide });
  const body = new THREE.Group(); robot.add(body);
  const links: [string, THREE.Mesh][] = [];
  let soleZ = 0;  // the foot meshes' lowest point in their own frame
  for (const [link, mesh] of Object.entries(R1_AIR_MESHES)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(mesh.v.flat().map((v) => v * 0.001), 3));
    g.setIndex(mesh.f.flat());
    const o = new THREE.Mesh(g, DARK_LINKS.has(link) ? dark : shell);
    o.matrixAutoUpdate = false; o.renderOrder = 11; body.add(o); links.push([link, o]);
    if (link.endsWith("_ankle_roll")) soleZ = Math.min(soleZ, ...mesh.v.map((v) => v[2] * 0.001));
  }
  function poseBody() {
    const bp = bodyPose();
    const frames = linkFrames(bp?.joints, bp?.roll || 0, bp?.pitch || 0);
    for (const [link, o] of links) {
      const f = frames[link];
      if (!f) continue;
      const { R, p } = f;
      o.matrix.set(R[0][0], R[0][1], R[0][2], p[0], R[1][0], R[1][1], R[1][2], p[1], R[2][0], R[2][1], R[2][2], p[2], 0, 0, 0, 1);
      o.matrixWorldNeedsUpdate = true;
    }
    body.position.z = -Math.min(frames.left_ankle_roll.p[2], frames.right_ankle_roll.p[2]) - soleZ;
  }
  const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.22, 16), new THREE.MeshBasicMaterial({ color: 0xe07a5f }));
  arrow.rotation.z = -Math.PI / 2; arrow.position.set(0.42, 0, 0.02); robot.add(arrow);
  for (const [r, col] of RINGS) {
    const pts = Array.from({ length: 129 }, (_, i) => new THREE.Vector3(r * Math.cos((i / 128) * 2 * Math.PI), r * Math.sin((i / 128) * 2 * Math.PI), 0.012));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: col, dashSize: 0.12, gapSize: 0.09 }));
    line.computeLineDistances(); robot.add(line);
    const a = (-62 * Math.PI) / 180;  // front right, clear of the camera cone (+-55 deg)
    robot.add(textSprite(`${r} m`, r * Math.cos(a), r * Math.sin(a)));
  }
  // frustum: optical axis pitched down, image plane 0.75 m out, 110 degrees wide (the rectified view), 16:9 picture
  const fwd = new THREE.Vector3(Math.cos(CAM_PITCH), 0, -Math.sin(CAM_PITCH)), up = new THREE.Vector3(Math.sin(CAM_PITCH), 0, Math.cos(CAM_PITCH));
  const right = new THREE.Vector3(0, -1, 0), eye = new THREE.Vector3(0.12, 0, CAM_HEIGHT);
  const d = 0.75, hw = d * Math.tan((55 * Math.PI) / 180), hh = (hw * 9) / 16;
  const c = eye.clone().addScaledVector(fwd, d);
  const corner = (sx: number, sy: number) => c.clone().addScaledVector(right, sx * hw).addScaledVector(up, sy * hh);
  const [tl, tr, br, bl] = [corner(-1, 1), corner(1, 1), corner(1, -1), corner(-1, -1)];
  const frame = new THREE.BufferGeometry().setFromPoints([eye, tl, eye, tr, eye, br, eye, bl, tl, tr, tr, br, br, bl, bl, tl]);
  const frameLines = new THREE.LineSegments(frame, new THREE.LineBasicMaterial({ color: 0xe07a5f, transparent: true, opacity: 0.85, depthTest: false }));
  frameLines.renderOrder = 9; robot.add(frameLines);
  const tex = new THREE.CanvasTexture(pip); tex.colorSpace = THREE.SRGBColorSpace;
  const screen = new THREE.BufferGeometry();
  screen.setAttribute("position", new THREE.Float32BufferAttribute([...tl.toArray(), ...tr.toArray(), ...br.toArray(), ...bl.toArray()], 3));
  screen.setAttribute("uv", new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2));
  screen.setIndex([0, 2, 1, 0, 3, 2]);
  const screenMesh = new THREE.Mesh(screen, new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, depthTest: false, depthWrite: false }));
  screenMesh.renderOrder = 10; robot.add(screenMesh);  // the live picture is never hidden by the cloud

  // what the robot remembers: its path and the obstacle cells it marked
  const pathLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x7fb7ff }));
  scene.add(pathLine);
  const cellGeo = new THREE.BoxGeometry(CELL * 0.92, CELL * 0.92, 0.04);
  const cells = new THREE.InstancedMesh(cellGeo, new THREE.MeshBasicMaterial({ color: 0xe0605f, transparent: true, opacity: 0.75 }), 4000);
  cells.count = 0; scene.add(cells);
  // what it has seen: the memory's landmarks (the object detector adds what it tracks), a pin with a name tag each
  const marks = new THREE.Group(); scene.add(marks);
  const pinMat = new THREE.LineBasicMaterial({ color: 0xe9b44c, transparent: true, opacity: 0.85 });
  let marksSig = "";
  function clearMarks() {
    for (const o of [...marks.children]) {
      o.traverse((c) => {
        if (c instanceof THREE.Sprite) { c.material.map?.dispose(); c.material.dispose(); }
        if (c instanceof THREE.Line) c.geometry.dispose();
      });
      marks.remove(o);
    }
  }
  function syncMarks(lms: { id: number; label: string; x: number; y: number }[]) {
    const sig = lms.map((l) => `${l.id}:${l.x}:${l.y}`).join("|");
    if (sig === marksSig) return;
    marksSig = sig; clearMarks();
    for (const l of lms.slice(-150)) {
      const h = l.label === "person" ? 1.7 : 0.9, pin = new THREE.Group();
      pin.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, h)]), pinMat));
      pin.add(tagSprite(String(l.label || "?").slice(0, 28), h));
      pin.position.set(l.x, l.y, 0); marks.add(pin);
    }
  }

  // the live map. Preferred: the worker's fused log-odds map (live/fused.bin), replaced whole when it changes, so noise
  // the worker carves away disappears here too and the size stays bounded. Fallback (older workers): append-only chunks.
  // Points are round, sized in metres, hidden above MAX_Z (ceilings) and hidden between the chase camera and the robot,
  // so the robot is never buried in its own map.
  const MAX_Z = 2.2;
  const cloud = new THREE.Group(); scene.add(cloud);
  const BG = new THREE.Color(0x0d1110);
  const ptMat = new THREE.ShaderMaterial({
    uniforms: {
      uCam: { value: new THREE.Vector3() }, uCut: { value: 0 }, uMaxZ: { value: MAX_Z }, uSize: { value: 0.03 }, uScale: { value: 500 },
      uMode: { value: 1 }, uRobot: { value: new THREE.Vector2() }, uBg: { value: new THREE.Vector3(BG.r, BG.g, BG.b) },
    },
    vertexShader: `
      attribute vec3 rgb; varying vec3 vC;
      uniform vec3 uCam; uniform float uCut; uniform float uMaxZ; uniform float uSize; uniform float uScale;
      uniform float uMode; uniform vec2 uRobot; uniform vec3 uBg;
      vec3 turbo(float x) {  // Google Turbo, as on the depth maps
        x = clamp(x, 0.0, 1.0); vec4 v4 = vec4(1.0, x, x * x, x * x * x); vec2 v2 = v4.zw * v4.z;
        return vec3(dot(v4, vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2(-152.94239396, 59.28637943)),
                    dot(v4, vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2(4.27729857, 2.82956604)),
                    dot(v4, vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2(-89.90310912, 27.34824973)));
      }
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        vec3 c = rgb;
        if (uMode > 0.5 && uMode < 1.5) {  // distance from the robot: red 0.4 m ... blue 8 m, log scale like the depth maps
          float d = clamp(distance(position.xy, uRobot), 0.4, 8.0);
          c = turbo(0.92 - 0.84 * log(d / 0.4) / log(20.0));
        } else if (uMode > 1.5) {          // height above the floor: dark blue floor ... red 2 m
          c = turbo(0.12 + 0.8 * clamp(position.z / 2.0, 0.0, 1.0));
        }
        bool floorPt = position.z < 0.08;
        if (floorPt) c = mix(c, uBg, 0.6);                                   // the floor recedes, things standing on it pop
        c = mix(c, uBg, 0.85 * smoothstep(5.0, 18.0, -mv.z));               // fog: far is faint
        vC = c;
        float show = (position.z > uMaxZ || distance(position, uCam) < uCut) ? 0.0 : 1.0;
        gl_PointSize = show * (floorPt ? 0.7 : 1.0) * uSize * uScale / max(0.2, -mv.z);
      }`,
    fragmentShader: `
      varying vec3 vC;
      void main() { vec2 c = gl_PointCoord - 0.5; if (dot(c, c) > 0.25) discard; gl_FragColor = vec4(vC, 1.0); }`,
  });
  let session: string | null = null, since = 0, points = 0, chunks = 0, polling = false, fusedVer = "", fused: boolean | null = null;
  function clearCloud() {
    for (const o of [...cloud.children]) { (o as THREE.Points).geometry.dispose(); cloud.remove(o); }
    since = 0; points = 0; chunks = 0;
  }
  function parse(buf: ArrayBuffer): THREE.Points[] {
    const out: THREE.Points[] = [];
    const dv = new DataView(buf); let off = 0;
    while (off + 4 <= buf.byteLength) {
      const n = dv.getUint32(off, true); off += 4;
      if (!n) continue;
      const pos = new Float32Array(buf.slice(off, off + n * 12)); off += n * 12;
      const col = new Uint8Array(buf.slice(off, off + n * 3)); off += n * 3 + ((4 - ((n * 3) % 4)) % 4);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("rgb", new THREE.BufferAttribute(col, 3, true));
      const p = new THREE.Points(g, ptMat); p.frustumCulled = false;
      out.push(p);
    }
    return out;
  }
  async function pollCloud() {
    if (polling || !session) return;
    polling = true;
    try {
      if (fused !== false) {
        const r = await fetch(q(`/api/recon/live/fused?name=${encodeURIComponent(session)}&have=${fusedVer}`), { signal: AbortSignal.timeout(8000) });
        if (r.status === 200) {
          const ps = parse(await r.arrayBuffer());
          clearCloud();
          for (const p of ps) { cloud.add(p); points += p.geometry.getAttribute("position").count; }
          fusedVer = r.headers.get("X-Fused-Version") || ""; fused = true; chunks = ps.length;
        } else if (r.status === 404 && fused === null && since > 2) {
          fused = false;  // this worker writes no fused map: use its chunks
        }
        if (fused) return;
      }
      const r = await fetch(q(`/api/recon/live/points?name=${encodeURIComponent(session)}&since=${since}`), { signal: AbortSignal.timeout(5000) });
      if (r.ok) {
        const last = Number(r.headers.get("X-Last-Chunk") || since);
        const buf = await r.arrayBuffer();
        if (buf.byteLength) for (const p of parse(buf)) { cloud.add(p); points += p.geometry.getAttribute("position").count; chunks += 1; }
        since = Math.max(since, last);
      }
    } catch { /* next time */ } finally { polling = false; }
  }

  // pose: the 1 Hz memory pose, eased so the robot glides instead of jumping
  const shown = { x: 0, y: 0, yaw: 0, ok: false };
  let mem: any = null;
  function syncMem() {
    mem = mapStore.get().mem;
    if (!mem) return;
    const name = mem.session ? String(mem.session).split("/").pop() || null : null;
    if (name !== session) { session = name; clearCloud(); fusedVer = ""; fused = null; }
    const path = (mem.path || []) as number[][];
    pathLine.geometry.dispose();
    pathLine.geometry = new THREE.BufferGeometry().setFromPoints(path.map((p) => new THREE.Vector3(p[0], p[1], 0.02)));
    const obs = (mem.obstacles || []) as { x: number; y: number }[];
    const m = new THREE.Matrix4();
    cells.count = Math.min(obs.length, 4000);
    for (let i = 0; i < cells.count; i++) { m.makeTranslation(obs[i].x, obs[i].y, 0.02); cells.setMatrixAt(i, m); }
    cells.instanceMatrix.needsUpdate = true;
    syncMarks(mem.landmarks || []);
    onStats({ points, chunks, session, recording: !!mem.recording });
  }
  const unsub = mapStore.subscribe(syncMem);
  syncMem();
  const cloudTimer = setInterval(() => { pollCloud().then(() => onStats({ points, chunks, session, recording: !!mem?.recording })); }, 1500);

  // chase camera: keep the user's orbit offset in the robot's frame, so it follows and turns with the robot
  const HOME = new THREE.Vector3(-2.6, 0.0, 3.3);  // behind and well above, so walls behind the robot don't hide it
  const TOP = new THREE.Vector3(-0.8, 0.0, 9.0);   // almost straight down, forward up on screen: reads like a floor plan
  const offset = HOME.clone();
  let camMode: CamMode = "chase";
  let dragging = false;
  controls.addEventListener("start", () => { dragging = true; });
  controls.addEventListener("end", () => {
    dragging = false;
    const rel = camera.position.clone().sub(controls.target);
    offset.copy(rel.applyAxisAngle(new THREE.Vector3(0, 0, 1), -shown.yaw));
  });
  function follow() {
    const target = new THREE.Vector3(shown.x, shown.y, 0.6);
    if (!dragging) {
      const rel = offset.clone().applyAxisAngle(new THREE.Vector3(0, 0, 1), shown.yaw);
      controls.target.copy(target); camera.position.copy(target).add(rel);
    } else {
      const shift = target.clone().sub(controls.target);
      controls.target.add(shift); camera.position.add(shift);
    }
    controls.update();
  }

  const img = document.getElementById("cam") as HTMLImageElement | null;
  const g2 = pip.getContext("2d");
  // the 1 m / 2 m floor rings (GET /api/camera/floor_rings, runs of [u, v] in 0..1), painted onto the feed so they
  // show on the camera frustum and the dock's camera tile as in the POV view
  let ringRuns: { radius_m: number; runs: number[][][] }[] = [];
  function paintRings(g: CanvasRenderingContext2D, w: number, h: number) {
    g.save(); g.lineWidth = 2; g.setLineDash([7, 5]); g.font = "600 13px ui-monospace, monospace"; g.textAlign = "center";
    for (const r of ringRuns) {
      const half = !Number.isInteger(r.radius_m);
      const col = r.radius_m === 1 ? "#e9b44c" : half ? "rgba(255,255,255,0.6)" : "#ffffff";
      g.strokeStyle = col; g.lineWidth = half ? 1.5 : 2; g.setLineDash(half ? [3, 6] : [7, 5]);
      let best: number[] | null = null;
      for (const run of r.runs) {
        g.beginPath();
        run.forEach((p, i) => (i ? g.lineTo(p[0] * w, p[1] * h) : g.moveTo(p[0] * w, p[1] * h)));
        g.stroke();
        for (const p of run) if (!best || Math.abs(p[0] - 0.5) < Math.abs(best[0] - 0.5)) best = p;
      }
      if (best && best[1] < 0.95 && !half) {  // whole metres only: the half-metre rings go unlabelled
        const t = r.radius_m + " m", x = best[0] * w, y = best[1] * h - 9, tw = g.measureText(t).width + 8;
        g.fillStyle = "rgba(0,0,0,0.6)"; g.fillRect(x - tw / 2, y - 11, tw, 15);
        g.fillStyle = col; g.fillText(t, x, y);
      }
    }
    g.restore();
  }
  let lastPip = 0, raf = 0, last = performance.now();
  function frameLoop(now: number) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    const p = mem?.pose;
    if (p) {
      const yaw = (p.yaw_deg * Math.PI) / 180;
      if (!shown.ok) { shown.x = p.x; shown.y = p.y; shown.yaw = yaw; shown.ok = true; }
      const k = 1 - Math.exp(-dt / 0.25);
      shown.x += (p.x - shown.x) * k; shown.y += (p.y - shown.y) * k;
      let dy = yaw - shown.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); shown.yaw += dy * k;
    }
    robot.position.set(shown.x, shown.y, 0); robot.rotation.z = shown.yaw;
    poseBody();
    grid.position.set(Math.round(shown.x), Math.round(shown.y), 0);
    if (img && g2 && img.naturalWidth && now - lastPip > 66) {  // the camera feed into the PiP / texture, ~15 fps
      try {
        g2.drawImage(img, 0, 0, pip.width, pip.height);
        if (ringRuns.length) paintRings(g2, pip.width, pip.height);
        tex.needsUpdate = true;
      } catch { /* frame not ready */ }
      lastPip = now;
    }
    follow();
    ptMat.uniforms.uCam.value.copy(camera.position);
    ptMat.uniforms.uRobot.value.set(shown.x, shown.y);
    ptMat.uniforms.uCut.value = Math.max(0, camera.position.distanceTo(robot.position) - 0.9);
    renderer.render(scene, camera);
    raf = requestAnimationFrame(frameLoop);
  }
  const resize = () => {
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    ptMat.uniforms.uScale.value = renderer.getPixelRatio() * h / (2 * Math.tan((camera.fov * Math.PI) / 360));
  };
  const ro = new ResizeObserver(resize); ro.observe(host); resize();
  raf = requestAnimationFrame(frameLoop);

  return {
    resetView() { offset.copy(camMode === "top" ? TOP : HOME); },
    setColor(m: ColorMode) { ptMat.uniforms.uMode.value = m === "photo" ? 0 : m === "distance" ? 1 : 2; },
    setCam(m: CamMode) { camMode = m; offset.copy(m === "top" ? TOP : HOME); },
    setSize(cm: number) { ptMat.uniforms.uSize.value = cm / 100; },  // point diameter in centimetres (default 3)
    setRings(r: { radius_m: number; runs: number[][][] }[]) { ringRuns = r || []; },
    dispose() {
      cancelAnimationFrame(raf); clearInterval(cloudTimer); unsub(); ro.disconnect(); controls.dispose();
      clearCloud(); clearMarks(); pinMat.dispose(); ptMat.dispose();
      scene.traverse((o) => { const m = o as THREE.Mesh; m.geometry?.dispose?.(); });
      shell.dispose(); dark.dispose();
      tex.dispose(); renderer.dispose(); renderer.domElement.remove();
    },
  };
}
