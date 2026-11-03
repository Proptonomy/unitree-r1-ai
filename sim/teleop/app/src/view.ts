// The three.js view: the scene the server describes (bodies, meshes, cloth), per-frame poses, and the hand markers.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { OutlinePass } from "three/examples/jsm/postprocessing/OutlinePass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { BED, HANDS, S, graspPoint, palmDown, type Frame, type Side } from "./state";

export const COLORS: Record<Side, number> = { left: 0x5aa2ff, right: 0xff9440 };   // blue / orange, as the HUD
const view = document.getElementById("view")!;
export const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
view.prepend(renderer.domElement);

export const scene3 = new THREE.Scene();
scene3.background = new THREE.Color(0x8c8884);   // the walls' tone: the gap between the back wall and the floor showed as a black band
export const camera = new THREE.PerspectiveCamera(48, 1, 0.02, 100);
camera.up.set(0, 0, 1);
export const controls = new OrbitControls(camera, renderer.domElement);
// the left button and the scroll wheel belong to the hands: orbit with the right button, zoom with pinch or +/-
controls.mouseButtons = { LEFT: null as unknown as THREE.MOUSE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
controls.enableZoom = false;
controls.enableDamping = true;
controls.dampingFactor = 0.12;

const VIEWS = [
  { name: "foot", pos: [1.3, 3.2, 2.1], tgt: [1.3, 5.6, 0.55] },
  { name: "side", pos: [-0.8, 5.2, 1.9], tgt: [1.3, 5.75, 0.55] },
  { name: "top", pos: [1.3, 5.0, 3.6], tgt: [1.3, 5.75, 0.55] },
];
let viewIdx = 0;
export function setView(i: number) {
  viewIdx = ((i % VIEWS.length) + VIEWS.length) % VIEWS.length;
  const v = VIEWS[viewIdx];
  camera.position.set(v.pos[0], v.pos[1], v.pos[2]); controls.target.set(v.tgt[0], v.tgt[1], v.tgt[2]); controls.update();
  return v.name;
}
export const nextView = () => setView(viewIdx + 1);
setView(0);

scene3.add(new THREE.HemisphereLight(0xfff4e8, 0x2a2622, 1.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(2, 3, 6); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.radius = 4;
Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 0.5, far: 20 });
sun.target.position.set(1.5, 5.8, 0.5);
scene3.add(sun, sun.target);
const rim = new THREE.DirectionalLight(0xc47f64, 0.35);
rim.position.set(-3, 9, 3);
scene3.add(rim);

// a gripped cloth is outlined in the colour of the hand holding it (both colours when both hands hold it)
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene3, camera));
const outline = {} as Record<Side, OutlinePass>;
for (const s of HANDS) {
  const o = new OutlinePass(new THREE.Vector2(innerWidth, innerHeight), scene3, camera);
  o.visibleEdgeColor.set(COLORS[s]); o.hiddenEdgeColor.set(COLORS[s]);
  // no glow: the pass adds its colour, and with glow on the pale cloth both colours washed out to white
  o.edgeStrength = 6; o.edgeThickness = 2.2; o.edgeGlow = 0; o.pulsePeriod = 0;
  composer.addPass(o); outline[s] = o;
}
// an item held by both hands: one outline alternating blue and orange (the passes add their colours, so two outlines
// on the same edge mixed to near-white)
const shared = new OutlinePass(new THREE.Vector2(innerWidth, innerHeight), scene3, camera);
shared.edgeStrength = 6; shared.edgeThickness = 2.2; shared.edgeGlow = 0; shared.pulsePeriod = 0;
composer.addPass(shared);
composer.addPass(new OutputPass());

function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false);
  composer.setSize(w, h);
  camera.aspect = w / Math.max(1, h); camera.updateProjectionMatrix();
}
addEventListener("resize", resize); resize();

const b64 = <T>(s: string, T: new (b: ArrayBuffer) => T) => { const b = atob(s); const u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
const qmj = (q: number[]) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);   // MuJoCo (w,x,y,z) -> three (x,y,z,w)

// cloth drawn with its thickness (half of it, in m: the flex's collision radius in linen.py). A duvet drawn as a
// paper-thin sheet looked like a sheet, not a duvet.
const THICK: Record<string, number> = { duvet1: 0.04, duvet2: 0.02 };   // duvet1: linen.NORDIC (8 cm), duvet2: linen.S
const sheets: Record<string, { tri: Uint32Array; n: number; half: number; normals: Float32Array }> = {};
let world: THREE.Group | null = null;
let bodies: THREE.Group[] = [];
let bodyIndex: Record<string, number> = {};     // body name -> index, for the rigid things a hand can hold (the pillow)
export let sceneKind: "cover" | "case" = "cover";
const cloths: Record<string, THREE.Mesh> = {};
export function buildScene(sc: any) {
  if (world) scene3.remove(world);
  world = new THREE.Group(); bodies = [];
  for (const k of Object.keys(cloths)) delete cloths[k];
  bodyIndex = {};
  sceneKind = sc.kind === "case" || (sc.flex || []).some((f: any) => f.name === "case1") ? "case" : "cover";
  for (let i = 0; i < sc.bodies.length; i++) {
    const g = new THREE.Group(); bodies.push(g); world.add(g);
    const nm = typeof sc.bodies[i] === "string" ? sc.bodies[i] : sc.bodies[i]?.name;
    if (nm) bodyIndex[nm] = i;
  }
  const meshGeo: Record<string, THREE.BufferGeometry> = {};
  for (const [id, m] of Object.entries<any>(sc.meshes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(b64(m.v, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(b64(m.f, Uint32Array), 1));
    g.computeVertexNormals(); meshGeo[id] = g;
  }
  for (const e of sc.geoms) {
    const [a, b, c] = e.size; let geo: THREE.BufferGeometry | undefined, axisZ = false;
    switch (e.type) {
      case "plane": geo = new THREE.PlaneGeometry(a ? 2 * a : 40, b ? 2 * b : 40); break;
      case "box": geo = new THREE.BoxGeometry(2 * a, 2 * b, 2 * c); break;
      case "sphere": geo = new THREE.SphereGeometry(a, 20, 14); break;
      case "ellipsoid": geo = new THREE.SphereGeometry(1, 20, 14); geo.scale(a, b, c); break;
      case "capsule": geo = new THREE.CapsuleGeometry(a, 2 * b, 6, 14); axisZ = true; break;
      case "cylinder": geo = new THREE.CylinderGeometry(a, a, 2 * b, 20); axisZ = true; break;
      case "mesh": geo = meshGeo[e.mesh]; break;
    }
    if (!geo) continue;
    if (axisZ) { geo = geo.clone(); geo.rotateX(Math.PI / 2); }
    const [r, g, bb, al] = e.rgba;
    const robotPart = e.type === "mesh" && e.body >= 0;
    const mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(r, g, bb), roughness: robotPart ? 0.35 : 0.8, metalness: robotPart ? 0.45 : 0.0, transparent: al < 1, opacity: al });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(e.pos[0], e.pos[1], e.pos[2]); mesh.quaternion.copy(qmj(e.quat));
    mesh.castShadow = e.type !== "plane"; mesh.receiveShadow = true;
    (e.body >= 0 ? bodies[e.body] : world).add(mesh);
  }
  for (const f of sc.flex) {
    const tri = b64(f.tri, Uint32Array);
    let n = 0; for (const v of tri) if (v > n) n = v;
    n += 1;
    const half = THICK[f.name] ?? 0;
    const g = new THREE.BufferGeometry();
    let index: Uint32Array = tri;
    if (half) {      // a thick slab: top and bottom surfaces, sides along the sheet's free edges
      const count = new Map<string, number>(), dir = new Map<string, [number, number]>();
      for (let i = 0; i < tri.length; i += 3) for (const [a, b] of [[tri[i], tri[i + 1]], [tri[i + 1], tri[i + 2]], [tri[i + 2], tri[i]]]) {
        const key = a < b ? `${a},${b}` : `${b},${a}`; count.set(key, (count.get(key) ?? 0) + 1); dir.set(key, [a, b]);
      }
      const sides: number[] = [];
      for (const [key, c] of count) if (c === 1) { const [a, b] = dir.get(key)!; sides.push(a, b, n + b, a, n + b, n + a); }
      index = new Uint32Array(2 * tri.length + sides.length);
      index.set(tri, 0);
      for (let i = 0; i < tri.length; i += 3) { index[tri.length + i] = n + tri[i]; index[tri.length + i + 1] = n + tri[i + 2]; index[tri.length + i + 2] = n + tri[i + 1]; }
      index.set(sides, 2 * tri.length);
    }
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * n * (half ? 2 : 1)), 3));
    g.setIndex(new THREE.BufferAttribute(index, 1));
    const mat = new THREE.MeshPhysicalMaterial({ color: new THREE.Color(f.rgba[0], f.rgba[1], f.rgba[2]), side: THREE.DoubleSide, roughness: 0.95,
      sheen: half ? 0.6 : 0.4, sheenRoughness: 0.8, sheenColor: new THREE.Color(1, 1, 1) });
    const m = new THREE.Mesh(g, mat);
    m.castShadow = m.receiveShadow = true;
    world.add(m); cloths[f.name] = m;
    sheets[f.name] = { tri, n, half, normals: new Float32Array(3 * n) };
  }
  scene3.add(world);
}

export function showFrame(fr: Frame) {
  const b = fr.b;
  for (let i = 0; i < bodies.length; i++) {
    const k = 7 * i;
    bodies[i].position.set(b[k], b[k + 1], b[k + 2]);
    bodies[i].quaternion.set(b[k + 4], b[k + 5], b[k + 6], b[k + 3]);
  }
  for (const [name, pts] of Object.entries(fr.f || {})) {
    const m = cloths[name]; if (!m) continue;
    const attr = m.geometry.attributes.position as THREE.BufferAttribute, arr = attr.array as Float32Array;
    const sh = sheets[name];
    if (sh && sh.half) {        // offset the sheet both ways along its own normals
      const N = sh.normals; N.fill(0);
      const t = sh.tri;
      for (let i = 0; i < t.length; i += 3) {
        const a = 3 * t[i], b = 3 * t[i + 1], c = 3 * t[i + 2];
        const ux = pts[b] - pts[a], uy = pts[b + 1] - pts[a + 1], uz = pts[b + 2] - pts[a + 2];
        const vx = pts[c] - pts[a], vy = pts[c + 1] - pts[a + 1], vz = pts[c + 2] - pts[a + 2];
        const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        for (const k of [a, b, c]) { N[k] += nx; N[k + 1] += ny; N[k + 2] += nz; }
      }
      for (let i = 0; i < sh.n; i++) {
        const k = 3 * i, l = Math.hypot(N[k], N[k + 1], N[k + 2]) || 1, s = sh.half / l;
        // the sheet's normal can point down: the slab is symmetric, so either way gives the same thickness
        for (let j = 0; j < 3; j++) { arr[k + j] = pts[k + j] + s * N[k + j]; arr[3 * sh.n + k + j] = pts[k + j] - s * N[k + j]; }
      }
    } else arr.set(pts);
    attr.needsUpdate = true;
    m.geometry.computeVertexNormals(); m.geometry.computeBoundingSphere();
  }
  updateMarks(fr);
}

// hand markers: the grasp point (glows when holding), a thin drop line and a ring where it would touch, the target
const marks = {} as Record<Side, { dot: THREE.Mesh; halo: THREE.Mesh; ghost: THREE.Mesh; line: THREE.Line; ring: THREE.Mesh }>;
for (const s of HANDS) {
  const c = COLORS[s];
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.014, 16, 12), new THREE.MeshBasicMaterial({ color: c }));
  const halo = new THREE.Mesh(new THREE.SphereGeometry(0.034, 16, 12), new THREE.MeshBasicMaterial({ color: 0xc47f64, transparent: true, opacity: 0, depthWrite: false }));
  const ghost = new THREE.Mesh(new THREE.SphereGeometry(0.018, 12, 8), new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.35, depthWrite: false }));
  const lg = new THREE.BufferGeometry(); lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
  const line = new THREE.Line(lg, new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0.45 }));
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.022, 0.028, 32), new THREE.MeshBasicMaterial({ color: c, side: THREE.DoubleSide, transparent: true, opacity: 0.8, depthWrite: false }));
  scene3.add(dot, halo, ghost, line, ring);
  marks[s] = { dot, halo, ghost, line, ring };
}
const held: Record<Side, THREE.Object3D[]> = { left: [], right: [] };
function updateMarks(fr: Frame) {
  for (const s of HANDS) {
    // what this hand holds: the server's point counts per cloth, else its grip kind
    const hh = fr.hands?.[s], kind = hh?.holding ?? fr.grip_kind?.[s] ?? "";
    // the outer piece (cover / case) and the inner one (duvet / pillow); the server counts them as cover_points and
    // duvet_points in both scenes (for the pillow, duvet_points is 1 while it's held)
    const outerOn = hh ? hh.cover_points > 0 : !!fr.held?.[s] && /hem|cover|case|stack/.test(kind);
    const innerOn = hh ? hh.duvet_points > 0 : !!fr.held?.[s] && /duvet|pillow|stack/.test(kind);
    const outerObj = cloths.cover1 ?? cloths.case1, pillow = bodyIndex.pillow1 ?? bodyIndex.pillow;
    const innerObj = cloths.duvet1 ?? (pillow != null ? bodies[pillow] : undefined);
    held[s] = [...(outerOn && outerObj ? [outerObj] : []), ...(innerOn && innerObj ? [innerObj] : [])];
  }
  const both = held.left.filter((o) => held.right.includes(o));
  for (const s of HANDS) outline[s].selectedObjects = held[s].filter((o) => !both.includes(o));
  shared.selectedObjects = both;
  for (const s of HANDS) {
    const w = fr.wrists?.[s]; if (!w) continue;
    const n = fr.held?.[s] || 0, mk = marks[s], t = S.tgt[s];
    const gp = graspPoint(s, w.pos, w.quat);
    mk.dot.position.set(gp[0], gp[1], gp[2]);
    mk.halo.position.copy(mk.dot.position);
    // the glow grows with how hard the held cloth pulls, against where the grip slips
    const h = fr.hands?.[s], q = h?.grip_force != null ? Math.min(1, h.grip_force / (h.grip_limit || 40)) : 0;
    (mk.halo.material as THREE.MeshBasicMaterial).opacity = n ? 0.3 + 0.35 * q : t.grip ? 0.15 : 0;
    (mk.halo.material as THREE.MeshBasicMaterial).color.set(q > 0.9 ? 0xe08585 : q > 0.7 ? 0xcca65c : 0xc47f64);
    mk.halo.scale.setScalar(1 + 0.8 * q);
    (mk.dot.material as THREE.MeshBasicMaterial).color.set(n ? 0xffffff : COLORS[s]);
    const onBed = Math.abs(gp[0] - BED.cx) < BED.w / 2 && Math.abs(gp[1] - BED.cy) < BED.l / 2;
    const zf = onBed ? BED.top + 0.003 : 0.003;
    const la = mk.line.geometry.attributes.position as THREE.BufferAttribute;
    (la.array as Float32Array).set([gp[0], gp[1], gp[2], gp[0], gp[1], zf]); la.needsUpdate = true;
    mk.ring.position.set(gp[0], gp[1], zf + 0.06);
    const tg = graspPoint(s, t.pos, palmDown(s, t.yaw, t.roll));
    mk.ghost.position.set(tg[0], tg[1], tg[2]);
  }
}

export function zoom(f: number) {
  const d = new THREE.Vector3().subVectors(camera.position, controls.target).multiplyScalar(f);
  if (d.length() > 0.4 && d.length() < 8) camera.position.copy(controls.target).add(d);
}
// camera-relative directions in the bed plane
export function camAxes() {
  const f = new THREE.Vector3(); camera.getWorldDirection(f); f.z = 0;
  if (f.lengthSq() < 1e-6) f.set(0, 1, 0);
  f.normalize();
  return { fwd: [f.x, f.y], right: [f.y, -f.x] };
}
const ray = new THREE.Raycaster();
export function planeHit(cx: number, cy: number, z: number): [number, number] | null {
  const r = renderer.domElement.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1), camera);
  const o = ray.ray.origin, d = ray.ray.direction;
  if (Math.abs(d.z) < 1e-4) return null;
  const s = (z - o.z) / d.z; if (s <= 0) return null;
  return [o.x + s * d.x, o.y + s * d.y];
}
export function render() {
  const c = Math.floor(performance.now() / 500) % 2 ? COLORS.left : COLORS.right;
  shared.visibleEdgeColor.set(c); shared.hiddenEdgeColor.set(c);
  controls.update(); composer.render();
}
