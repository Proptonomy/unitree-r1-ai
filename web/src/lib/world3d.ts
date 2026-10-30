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
import { mapStore } from "./maps";

const CAM_HEIGHT = 1.05, CAM_PITCH = (20 * Math.PI) / 180;  // head camera, as in r1ai.recon.geometry
const RINGS: [number, number][] = [[1, 0xe9b44c], [2, 0xffffff]];
const CELL = 0.12;  // obstacle grid cell (obstacle.OccupancyGrid.cell_m)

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

  // the robot: a simple body proxy with its heading, the 1 m / 2 m rings, the head-camera frustum showing the feed
  const robot = new THREE.Group(); scene.add(robot);
  const shell = new THREE.MeshStandardMaterial({ color: 0xc4cad0, roughness: 0.55, metalness: 0.25 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x3d444b, roughness: 0.7 });
  const add = (g: THREE.BufferGeometry, m: THREE.Material, x: number, y: number, z: number, rx = 0) => {
    const o = new THREE.Mesh(g, m); o.position.set(x, y, z); o.rotation.x = rx; robot.add(o); return o;
  };
  add(new THREE.CapsuleGeometry(0.15, 0.32, 6, 14), shell, 0, 0, 0.82, Math.PI / 2);   // torso
  add(new THREE.CapsuleGeometry(0.06, 0.38, 4, 10), dark, 0, 0.09, 0.32, Math.PI / 2);  // legs
  add(new THREE.CapsuleGeometry(0.06, 0.38, 4, 10), dark, 0, -0.09, 0.32, Math.PI / 2);
  add(new THREE.SphereGeometry(0.11, 20, 14), shell, 0.02, 0, 1.13);                    // head
  add(new THREE.BoxGeometry(0.05, 0.12, 0.05), dark, 0.12, 0, CAM_HEIGHT);              // the camera on the face
  const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.22, 16), new THREE.MeshBasicMaterial({ color: 0xe07a5f }));
  arrow.rotation.z = -Math.PI / 2; arrow.position.set(0.42, 0, 0.02); robot.add(arrow);
  for (const [r, col] of RINGS) {
    const pts = Array.from({ length: 129 }, (_, i) => new THREE.Vector3(r * Math.cos((i / 128) * 2 * Math.PI), r * Math.sin((i / 128) * 2 * Math.PI), 0.012));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: col, dashSize: 0.12, gapSize: 0.09 }));
    line.computeLineDistances(); robot.add(line);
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

  // the live map. Preferred: the worker's fused log-odds map (live/fused.bin), replaced whole when it changes, so noise
  // the worker carves away disappears here too and the size stays bounded. Fallback (older workers): append-only chunks.
  // Points are round, sized in metres, hidden above MAX_Z (ceilings) and hidden between the chase camera and the robot,
  // so the robot is never buried in its own map.
  const MAX_Z = 2.2;
  const cloud = new THREE.Group(); scene.add(cloud);
  const ptMat = new THREE.ShaderMaterial({
    uniforms: { uCam: { value: new THREE.Vector3() }, uCut: { value: 0 }, uMaxZ: { value: MAX_Z }, uSize: { value: 0.035 }, uScale: { value: 500 } },
    vertexShader: `
      attribute vec3 rgb; varying vec3 vC;
      uniform vec3 uCam; uniform float uCut; uniform float uMaxZ; uniform float uSize; uniform float uScale;
      void main() {
        vC = rgb;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        float show = (position.z > uMaxZ || distance(position, uCam) < uCut) ? 0.0 : 1.0;
        gl_PointSize = show * uSize * uScale / max(0.2, -mv.z);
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
    onStats({ points, chunks, session, recording: !!mem.recording });
  }
  const unsub = mapStore.subscribe(syncMem);
  syncMem();
  const cloudTimer = setInterval(() => { pollCloud().then(() => onStats({ points, chunks, session, recording: !!mem?.recording })); }, 1500);

  // chase camera: keep the user's orbit offset in the robot's frame, so it follows and turns with the robot
  const HOME = new THREE.Vector3(-2.6, 0.0, 3.3);  // behind and well above, so walls behind the robot don't hide it
  const offset = HOME.clone();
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
    grid.position.set(Math.round(shown.x), Math.round(shown.y), 0);
    if (img && g2 && img.naturalWidth && now - lastPip > 66) {  // the camera feed into the PiP / texture, ~15 fps
      try { g2.drawImage(img, 0, 0, pip.width, pip.height); tex.needsUpdate = true; } catch { /* frame not ready */ }
      lastPip = now;
    }
    follow();
    ptMat.uniforms.uCam.value.copy(camera.position);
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
    resetView() { offset.copy(HOME); },
    dispose() {
      cancelAnimationFrame(raf); clearInterval(cloudTimer); unsub(); ro.disconnect(); controls.dispose();
      clearCloud(); ptMat.dispose();
      scene.traverse((o) => { const m = o as THREE.Mesh; m.geometry?.dispose?.(); });
      tex.dispose(); renderer.dispose(); renderer.domElement.remove();
    },
  };
}
