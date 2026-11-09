// What's drawn: the world, the robot and the task's things, each a layer fetched once. Lights, sky, the shadow under the robot. Simulator axes: x forward, y left, z up.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const b64 = (s, T) => { const b = atob(s); const u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };

function meshGeometry(m) {
  const g = new THREE.BufferGeometry();
  if (m.n) {      // 16-bit positions and the server's normals, which keep sharp edges
    const q = b64(m.v, Uint16Array), p = new Float32Array(q.length), s = m.q[3];
    for (let i = 0; i < q.length; i++) p[i] = m.q[i % 3] + q[i] * s;
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(b64(m.n, Int8Array), 3, true));
    g.setIndex(new THREE.BufferAttribute(b64(m.f, m.fw === 4 ? Uint32Array : Uint16Array), 1));
    if (m.t) {     // into a world's lightmap. The file's v runs down the picture, and a loaded picture's runs up
      const t = b64(m.t, Uint16Array), uv = new Float32Array(t.length), [u0, v0, su, sv] = m.tq;
      for (let i = 0; i < t.length; i += 2) { uv[i] = u0 + (t[i] / 65535) * su; uv[i + 1] = 1 - (v0 + (t[i + 1] / 65535) * sv); }
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
    }
  } else {
    g.setAttribute("position", new THREE.BufferAttribute(b64(m.v, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(b64(m.f, Uint32Array), 1));
    g.computeVertexNormals();
  }
  return g;
}

// A baked world's material (FORMAT.md): all its diffuse light is in the texture, so nothing here depends on the lights, and those can be for the robot alone.
// Until its texture has arrived it shows its plain colour: on a slow line you can already walk around.
function bakedMaterial(e) {
  const [r, g, b, a] = e.rgba;
  const color = new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
  const side = e.culling === "back" ? THREE.FrontSide : THREE.DoubleSide;
  if (e.unlit || e.kind === "sky") return new THREE.MeshBasicMaterial({ color, side, toneMapped: false, fog: false });
  if (e.metal > 0.5) return new THREE.MeshStandardMaterial({ color, side, roughness: e.rough, metalness: 1, toneMapped: false });
  return new THREE.MeshStandardMaterial({ color: 0x000000, emissive: color, emissiveIntensity: 1, side, roughness: e.rough, metalness: 0, toneMapped: false, envMapIntensity: e.specular ?? 0.5 });
}

function giveTexture(mat, tex, e) {
  if (e.unlit || e.kind === "sky" || e.metal > 0.5) { mat.map = tex; mat.color.set(0xffffff); }
  else { mat.emissiveMap = tex; mat.emissive.set(0xffffff); }
  mat.needsUpdate = true;
}

function material(e) {
  if (e.texture !== undefined) return bakedMaterial(e);
  const [r, g, b, a] = e.rgba;
  // MuJoCo draws rgba as it stands, and the world's files mean sRGB: read as linear light, 0.2 "black" comes out mid-grey and 0.7 nearly white.
  const color = new THREE.Color().setRGB(r, g, b, e.srgb === false ? THREE.LinearSRGBColorSpace : THREE.SRGBColorSpace);
  return new THREE.MeshStandardMaterial({ color, roughness: e.rough ?? (e.mesh != null ? 0.42 : 0.75), metalness: e.metal ?? (e.body !== -1 && e.mesh != null ? 0.25 : 0.0), transparent: a < 1, opacity: a, depthWrite: a >= 1 });
}

function primitive(e) {
  const [a, b, c] = e.size;
  if (e.type === "plane") return [new THREE.PlaneGeometry(2 * Math.min(a || 30, 30), 2 * Math.min(b || 30, 30)), false];
  if (e.type === "box") return [new THREE.BoxGeometry(2 * a, 2 * b, 2 * c), false];
  if (e.type === "sphere") return [new THREE.SphereGeometry(a, 20, 14), false];
  if (e.type === "ellipsoid") { const g = new THREE.SphereGeometry(1, 20, 14); g.scale(a, b, c); return [g, false]; }
  if (e.type === "capsule") return [new THREE.CapsuleGeometry(a, 2 * b, 6, 14), true];
  if (e.type === "cylinder") return [new THREE.CylinderGeometry(a, a, 2 * b, 20), true];
  return [null, false];
}

const PROBE_GAIN = 0.5, PROBE_MAX = 0.6;     // the room's probe on the robot, judged by eye against the walls round it. One probe for a whole home: a windowless room gets a brighter robot than it should

// A baked room has almost no live light, and what isn't baked (cloth, a task's things) would look like concrete beside it. This much of their own colour they show regardless. By eye.
const LIVE_THINGS_LIFT = 0.55;

export class Stage {
  constructor(scene3, renderer) {
    this.scene3 = scene3;
    this.renderer = renderer;
    this.world = new THREE.Group();
    this.world.matrixAutoUpdate = false;
    scene3.add(this.world);
    this.layers = new Map();      // key -> {doc, geometry: {meshId: BufferGeometry}}
    this.bodies = [];
    this.byName = {};
    this.cloths = {};
    this.epoch = -1;
    this.objects = [];
    this.prev = this.next = null;
    this.interval = 50;
    this.rate = { frames: 0, count: 0, from: 0, rate: 0, last: 0 };
    this.lights();
  }

  lights() {
    const { scene3, renderer } = this;
    renderer.toneMapping = THREE.NeutralToneMapping;
    renderer.toneMappingExposure = 1.0;
    // A soft room all round: the shading that makes furniture look solid, for what a single texture lookup costs. If the headset can't, the lights below still show everything.
    try {
      const pm = new THREE.PMREMGenerator(renderer);
      this.roomEnvironment = scene3.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture;
      scene3.environmentIntensity = 0.42;
      pm.dispose();
    } catch (e) { console.warn("no environment light", e); }
    this.fill = new THREE.HemisphereLight(0xfff4e6, 0x6b5f52, 0.55);
    scene3.add(this.fill);
    this.sun = new THREE.DirectionalLight(0xfff1dc, 0.9);
    this.sun.position.set(1.5, 3, 1);
    scene3.add(this.sun);
    this.lamps = [new THREE.PointLight(0xffe2bd, 0, 7, 1.6), new THREE.PointLight(0xffe2bd, 0, 7, 1.6)];
    this.lamps.forEach((l) => scene3.add(l));
    // A sky, for the windows and for a world with no ceiling.
    const sky = new THREE.SphereGeometry(45, 24, 16);
    const col = new Float32Array(sky.attributes.position.count * 3), top = new THREE.Color(0x7fb2e5), low = new THREE.Color(0xe9eff2), ground = new THREE.Color(0x8a8378), c = new THREE.Color();
    for (let i = 0; i < sky.attributes.position.count; i++) {
      const h = sky.attributes.position.getY(i) / 45;
      c.copy(h >= 0 ? low : ground); if (h >= 0) c.lerp(top, Math.pow(h, 0.55));
      col.set([c.r, c.g, c.b], i * 3);
    }
    sky.setAttribute("color", new THREE.BufferAttribute(col, 3));
    this.sky = new THREE.Mesh(sky, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide, toneMapped: false, fog: false }));
    this.sky.frustumCulled = false;
    scene3.add(this.sky);
    scene3.background = new THREE.Color(0xdfe4e6);
    // The robot's shadow: a soft dark patch on the floor under its pelvis. It stands on something, for what one quad costs; a real shadow map is a whole extra pass in each eye.
    const can = document.createElement("canvas"); can.width = can.height = 128;
    const x = can.getContext("2d"), grad = x.createRadialGradient(64, 64, 4, 64, 64, 64);
    grad.addColorStop(0, "rgba(0,0,0,0.55)"); grad.addColorStop(0.5, "rgba(0,0,0,0.26)"); grad.addColorStop(1, "rgba(0,0,0,0)");
    x.fillStyle = grad; x.fillRect(0, 0, 128, 128);
    this.blob = new THREE.Mesh(new THREE.PlaneGeometry(0.95, 0.95), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(can), transparent: true, depthWrite: false, toneMapped: false }));
    this.blob.position.z = 0.006;
    this.blob.renderOrder = 1;
  }

  async fetchLayer(l, onProgress) {
    if (this.layers.has(l.key)) return this.layers.get(l.key);
    onProgress?.(l);
    const t0 = performance.now();
    const r = await fetch(`layer/${l.key}`);
    if (!r.ok) throw new Error(`${l.key}: ${r.status}`);
    const doc = await r.json();
    const entry = { doc, kind: l.kind, geometry: {} };
    for (const [id, m] of Object.entries(doc.meshes || {})) entry.geometry[id] = meshGeometry(m);
    doc.meshes = null;     // the numbers are in the geometry now
    entry.textures = new Array((doc.textures || []).length).fill(null);
    entry.key = l.key;
    entry.fetchSeconds = (performance.now() - t0) / 1000;
    entry.fetchBytes = l.bytes;
    for (const [k, v] of this.layers) if (v.kind === l.kind && l.kind === "world") { for (const g of Object.values(v.geometry)) g.dispose(); for (const t of v.textures || []) t?.dispose(); this.layers.delete(k); }     // one world in memory: a headset's isn't large
    this.layers.set(l.key, entry);
    return entry;
  }

  // A world's textures, biggest first (the walls and floors are in those), once its shapes are up. Half size if the shapes came slowly: they were this connection's speed test.
  async fetchTextures(entry, onProgress) {
    const list = (entry.doc.textures || []).map((t, i) => ({ ...t, i })).sort((a, b) => b.bytes - a.bytes);
    if (!list.length) return;
    const speed = entry.fetchBytes / Math.max(0.05, entry.fetchSeconds);       // bytes a second
    const half = speed < 400e3 ? 3 : speed < 1500e3 ? 2 : 1;      // 3: a quarter of each side
    entry.textureHalf = half;
    const loader = new THREE.TextureLoader();
    let done = 0;
    for (const t of list) {
      if (entry.textures[t.i] || this.world.userData.layerKey !== entry.key) { if (entry.textures[t.i]) done++; continue; }
      const tex = await loader.loadAsync(`layer/${entry.key}/texture/${t.i}?half=${half}`).catch(() => null);
      if (!tex || this.world.userData.layerKey !== entry.key) continue;
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
      entry.textures[t.i] = tex;
      this.applyTexture(t.i, tex);
      if (t.i === entry.doc.probe) this.useProbe(tex, entry.doc.probeExponent);
      onProgress?.(++done, list.length);
    }
    this.texturesDone = true;
  }

  applyTexture(i, tex) {
    for (const o of this.objects) if (o.userData.texture === i) giveTexture(o.material, tex, o.userData.geom);
  }

  // The room's own light for what isn't baked into it: the robot looks as if it's standing here.
  useProbe(tex, exponent) {
    try {
      tex.mapping = THREE.EquirectangularReflectionMapping;
      const pm = new THREE.PMREMGenerator(this.renderer);
      this.scene3.environment = pm.fromEquirectangular(tex).texture;
      this.scene3.environmentIntensity = Math.min(PROBE_MAX, Math.pow(2, exponent || 0) * PROBE_GAIN);
      pm.dispose();
    } catch (e) { console.warn("no probe", e); }
  }

  // Everything in a manifest: fetch what isn't here, then swap the scene in one go. A slow connection shows the old one meanwhile.
  async load(m, onProgress, onTextures) {
    this.loadingEpoch = m.epoch;
    const entries = [];
    for (const l of m.layers) entries.push(await this.fetchLayer(l, onProgress));
    if (this.loadingEpoch !== m.epoch) return false;      // something else was chosen in the meantime
    for (const o of this.objects) { o.parent?.remove(o); if (o.userData.own) o.geometry.dispose(); }
    this.objects = [];
    this.world.clear();
    this.world.add(this.blob);
    this.scene3.environment = this.roomEnvironment;
    this.scene3.environmentIntensity = 0.42;
    this.byName = {};
    this.bodies = m.bodies.map((name) => { const g = new THREE.Group(); g.name = name; this.world.add(g); this.byName[name] = g; return g; });
    this.pelvis = this.byName.pelvis || null;
    this.prev = this.next = null;
    this.epoch = m.epoch;
    let tris = 0, hasSky = false;
    for (const entry of entries) {
      for (const e of entry.doc.geoms) {
        let geo, axisZ = false, own = false;
        if (e.type === "mesh") { geo = entry.geometry[e.mesh]; tris += geo ? geo.index.count / 3 : 0; } else { [geo, axisZ] = primitive(e); own = true; }
        if (!geo) continue;
        if (axisZ) geo.rotateX(Math.PI / 2);      // three's capsule and cylinder run along y, MuJoCo's along z
        const mesh = new THREE.Mesh(geo, material(e));
        mesh.position.set(...e.pos);
        mesh.quaternion.set(e.quat[1], e.quat[2], e.quat[3], e.quat[0]);
        mesh.userData.own = own;
        mesh.userData.layerKind = entry.kind;
        if (e.texture !== undefined) {
          mesh.userData.texture = e.texture;
          mesh.userData.geom = e;
          const have = entry.textures?.[e.texture];
          if (have) giveTexture(mesh.material, have, e);
        }
        if (e.kind === "sky") hasSky = true;
        (e.body === -1 ? this.world : this.byName[e.body] || this.world).add(mesh);
        this.objects.push(mesh);
      }
    }
    this.triangles = tris;
    this.sky.visible = !hasSky;
    const worldEntry = entries.find((x) => x.kind === "world");
    this.baked = !!worldEntry?.doc.baked;
    // A baked room has no lights of its own to fight, and only the robot and the task's things answer to these. The little that's left keeps a black robot's shape in a dark corner.
    this.fill.intensity = this.baked ? 0.12 : 0.55;
    this.sun.intensity = this.baked ? 0.25 : 0.9;
    this.world.userData.layerKey = worldEntry?.key;
    this.texturesDone = !(worldEntry?.doc.textures || []).length;
    if (!this.texturesDone) this.fetchTextures(worldEntry, onTextures);
    const probe = worldEntry?.textures?.[worldEntry.doc.probe];
    if (probe) this.useProbe(probe, worldEntry.doc.probeExponent);
    this.lampPlaces = entries.find((x) => x.kind === "world")?.doc.lamps || [];
    this.height = entries.find((x) => x.kind === "world")?.doc.height || 2.4;
    this.cloths = {};
    const lift = (mat) => { if (this.baked && mat.emissive) { mat.emissive.copy(mat.color).multiplyScalar(LIVE_THINGS_LIFT); } };
    for (const o of this.objects) if (o.userData.layerKind === "props") lift(o.material);
    for (const f of m.flex || []) {
      const tri = b64(f.tri, Uint32Array);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * (Math.max(...tri) + 1)), 3));
      g.setIndex(new THREE.BufferAttribute(tri, 1));
      const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: new THREE.Color(...f.rgba.slice(0, 3)), side: THREE.DoubleSide, roughness: 0.9 }));
      lift(mesh.material);
      mesh.frustumCulled = false;
      mesh.userData.own = true;
      this.world.add(mesh);
      this.objects.push(mesh);
      this.cloths[f.name] = mesh;
    }
    for (const goal of m.task?.goals || []) {
      const box = new THREE.BoxGeometry(2 * goal.half[0], 2 * goal.half[1], 2 * goal.half[2]);
      const fill = new THREE.Mesh(box, new THREE.MeshBasicMaterial({ color: 0x5fd08a, transparent: true, opacity: 0.14, depthWrite: false, toneMapped: false }));
      fill.position.set(...goal.center);
      fill.add(new THREE.LineSegments(new THREE.EdgesGeometry(box), new THREE.LineBasicMaterial({ color: 0x2fae66, toneMapped: false })));
      fill.userData.own = true;
      this.world.add(fill);
      this.objects.push(fill);
    }
    return true;
  }

  place(o) {
    const { world } = this;
    const basis = new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 0, -1), new THREE.Vector3(-1, 0, 0), new THREE.Vector3(0, 1, 0));
    basis.setPosition(0, 0, -1.1);
    const turn = new THREE.Matrix4().makeRotationZ(-(o?.yaw ?? 0));
    const move = new THREE.Matrix4().makeTranslation(-(o?.x ?? 0), -(o?.y ?? 0), 0);
    world.matrix.copy(basis).multiply(turn).multiply(move);
    world.matrixWorldNeedsUpdate = true;
  }

  frame(fr) {
    if (fr.e !== this.epoch || !this.bodies.length) return false;
    const now = performance.now(), r = this.rate;
    r.frames++; r.count++; r.last = now;
    if (now - r.from > 1000) { r.rate = Math.round(r.count * 1000 / (now - r.from)); r.count = 0; r.from = now; }
    const p = b64(fr.p, Int16Array), q = b64(fr.q, Int16Array);
    if (this.next) { this.interval += 0.2 * (now - this.next.at - this.interval); this.prev = this.next; }
    this.next = { p, q, at: now };
    for (const [name, pts] of Object.entries(fr.f || {})) {
      const m = this.cloths[name];
      if (!m) continue;
      const v = b64(pts, Int16Array), a = m.geometry.attributes.position.array;
      for (let i = 0; i < v.length; i++) a[i] = v[i] / 1000;
      m.geometry.attributes.position.needsUpdate = true;
      m.geometry.computeVertexNormals();
    }
    return true;
  }

  // Each drawn frame, however few have come: between the last two, a picture interval late. At 2 a second the robot still moves rather than jumps, and is honestly half a second behind.
  animate() {
    const { next, prev, bodies } = this;
    if (!next) return;
    let a = 1;
    if (prev) a = Math.min(1, (performance.now() - next.at) / Math.max(1, Math.min(this.interval, 600)));
    const P = next.p, Q = next.q, P0 = prev ? prev.p : next.p, Q0 = prev ? prev.q : next.q;
    for (let i = 0; i < bodies.length; i++) {
      const j = 3 * i, k = 4 * i;
      bodies[i].position.set((P0[j] + (P[j] - P0[j]) * a) / 1000, (P0[j + 1] + (P[j + 1] - P0[j + 1]) * a) / 1000, (P0[j + 2] + (P[j + 2] - P0[j + 2]) * a) / 1000);
      const dot = Q0[k] * Q[k] + Q0[k + 1] * Q[k + 1] + Q0[k + 2] * Q[k + 2] + Q0[k + 3] * Q[k + 3], s = dot < 0 ? -1 : 1;
      const w = Q0[k] + (s * Q[k] - Q0[k]) * a, x = Q0[k + 1] + (s * Q[k + 1] - Q0[k + 1]) * a, y = Q0[k + 2] + (s * Q[k + 2] - Q0[k + 2]) * a, z = Q0[k + 3] + (s * Q[k + 3] - Q0[k + 3]) * a;
      const n = Math.hypot(w, x, y, z) || 1;
      bodies[i].quaternion.set(x / n, y / n, z / n, w / n);
    }
    if (this.pelvis) { this.blob.position.x = this.pelvis.position.x; this.blob.position.y = this.pelvis.position.y; }
    this.updateLamps();
  }

  // The two lamps nearest the robot: every extra light is paid for on every pixel of both eyes.
  updateLamps() {
    if (!this.pelvis || !this.lampPlaces?.length || this.baked) { this.lamps.forEach((l) => { l.intensity = 0; }); return; }     // baked: the lamps' light is in the textures, and the room's probe lights the robot
    const px = this.pelvis.position.x, py = this.pelvis.position.y;
    const near = [...this.lampPlaces].sort((a, b) => Math.hypot(a.x - px, a.y - py) - Math.hypot(b.x - px, b.y - py)).slice(0, 2);
    this.world.updateMatrixWorld();
    this.lamps.forEach((l, i) => {
      if (!near[i]) { l.intensity = 0; return; }
      l.position.set(near[i].x, near[i].y, (this.height || 2.4) - 0.25).applyMatrix4(this.world.matrix);
      l.intensity = 1.3;
    });
  }
}
