// The menu and the task, inside VR, where there's no web page: a panel floating to one side. A finger pushing on it presses a button, and so does a look and a pinch where Safari reports one.
import * as THREE from "three";

const W = 1024, H = 720, WIDTH_M = 0.6;
const PX = WIDTH_M / W, HEIGHT_M = H * PX;

export class Panel3D {
  constructor(scene3, onPress) {
    this.onPress = onPress;
    this.canvas = document.createElement("canvas");
    this.canvas.width = W; this.canvas.height = H;
    this.ctx = this.canvas.getContext("2d");
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(WIDTH_M, HEIGHT_M), new THREE.MeshBasicMaterial({ map: this.texture, transparent: true, toneMapped: false, side: THREE.DoubleSide }));
    this.mesh.visible = false;
    this.mesh.renderOrder = 10;
    scene3.add(this.mesh);
    this.buttons = [];
    this.menu = null; this.task = null; this.line = "";
    this.nextDraw = 0;
    this.pressAt = 0;
    this.wasIn = false;
    this.placed = false;
    this.raycaster = new THREE.Raycaster();
    this.pressCount = 0;
    this.taskPage = this.worldPage = 0;
  }

  set(menu, task, line) { this.menu = menu; this.task = task; this.line = line; }

  button(x, y, w, h, label, action, on, muted) {
    const c = this.ctx;
    c.fillStyle = on ? "#d9794a" : muted ? "#333" : "#4d4d4d";
    c.beginPath(); c.roundRect(x, y, w, h, 10); c.fill();
    c.fillStyle = "#fff"; c.font = "600 24px -apple-system, system-ui, sans-serif"; c.textBaseline = "middle";
    let t = label;
    while (c.measureText(t).width > w - 22 && t.length > 2) t = t.slice(0, -2);
    c.fillText(t === label ? t : t + "…", x + 12, y + h / 2 + 1);
    this.buttons.push({ x, y, w, h, action });
  }

  draw() {
    const c = this.ctx, { menu, task } = this;
    this.buttons = [];
    c.clearRect(0, 0, W, H);
    // During an attempt only the timer and the score, and the way out: the rest of the panel would stand between you and the robot.
    const busy = task && !task.result && (task.phase === "running" || task.phase === "countdown");
    c.fillStyle = "rgba(20,20,20,0.86)";
    c.beginPath(); c.roundRect(0, 0, W, busy ? 190 : H, 24); c.fill();
    c.textBaseline = "alphabetic";
    let y = 44;
    if (task) {
      c.fillStyle = "#fff"; c.font = "700 32px -apple-system, system-ui, sans-serif"; c.fillText(task.title, 24, y);
      y += 44;
      if (task.result) {
        const r = task.result;
        c.fillStyle = r.success ? "#5fd08a" : "#e8a33d"; c.font = "700 40px -apple-system, system-ui, sans-serif";
        c.fillText(r.success ? `Done in ${r.seconds.toFixed(0)} s` : ({ time: "Out of time", fell: "The robot fell", left: "Stopped" }[r.reason] || r.reason), 24, y + 8);
        c.fillStyle = "#ccc"; c.font = "26px -apple-system, system-ui, sans-serif"; c.fillText(`${r.counted} of ${r.needed} needed${r.saved ? " · saved" : ""}`, 500, y + 6);
      } else if (task.phase === "countdown") {
        c.fillStyle = "#e8a33d"; c.font = "700 40px -apple-system, system-ui, sans-serif"; c.fillText(`Starting in ${Math.ceil(task.left)}`, 24, y + 8);
      } else if (task.phase === "waiting") {
        c.fillStyle = "#ccc"; c.font = "30px -apple-system, system-ui, sans-serif"; c.fillText("Waiting for your hands…", 24, y + 8);
      } else {
        c.fillStyle = "#fff"; c.font = "700 44px -apple-system, system-ui, sans-serif"; c.fillText(`${Math.floor(task.left / 60)}:${String(Math.floor(task.left % 60)).padStart(2, "0")}`, 24, y + 8);
        c.fillStyle = "#444"; c.fillRect(170, y - 18, 600, 26);
        c.fillStyle = "#5fd08a"; c.fillRect(170, y - 18, 600 * Math.min(1, task.counted / Math.max(1, task.needed)), 26);
        c.fillStyle = "#fff"; c.font = "600 26px -apple-system, system-ui, sans-serif"; c.fillText(`${task.counted} of ${task.needed}`, 790, y + 4);
      }
      y += 26;
      this.button(24, y, 200, 54, "Again", { again: true }, false);
      this.button(240, y, 240, 54, "Stop the task", { task: null }, false);
      y += 74;
    }
    if (menu && !busy) {
      const robots = menu.robots.length > 1 ? 62 : 0;
      if (robots) menu.robots.forEach((r, i) => this.button(24 + i * 250, H - 68, 240, 46, r.id === "r1" ? "Robot: R1" : "Robot: G1", { robot: r.id }, r.id === menu.robot));
      const top = y, rows = Math.max(1, Math.floor((H - 24 - robots - (top + 34)) / 54));
      const column = (x, w, title, items, page, turn, draw) => {
        c.fillStyle = "#aaa"; c.font = "24px -apple-system, system-ui, sans-serif";
        const pages = Math.max(1, Math.ceil(items.length / Math.max(1, rows - (items.length > rows ? 1 : 0))));
        c.fillText(pages > 1 ? `${title} (${page % pages + 1} of ${pages})` : title, x, top + 20);
        const per = items.length > rows ? rows - 1 : rows;
        let by = top + 34;
        for (const it of items.slice((page % pages) * per, (page % pages) * per + per)) { draw(it, by); by += 54; }
        if (pages > 1) this.button(x, by, w, 46, "More…", { turn }, false, true);
      };
      column(24, 470, "Tasks", menu.tasks, this.taskPage, "tasks", (t, by) => this.button(24, by, 470, 46, t.title, { task: t.id }, t.id === menu.task));
      column(524, 476, "World", menu.worlds, this.worldPage, "worlds", (w, by) => this.button(524, by, 476, 46, w.name, { world: w.id, task: null }, w.id === menu.world));
    }
    if (!task && menu && !menu.tasks.length) { c.fillStyle = "#ccc"; c.font = "24px -apple-system, system-ui, sans-serif"; c.fillText("No tasks here", 24, y + 60); }
    this.texture.needsUpdate = true;
  }

  // Each drawn frame in VR: head and fingertips in the XR space.
  update(now, head, fingertips, shown) {
    this.mesh.visible = shown;
    if (!shown) { this.placed = false; return; }
    if (now >= this.nextDraw) { this.nextDraw = now + 150; this.draw(); }
    // Off to the left, within reach of a finger: an arm is about 0.6 m from the shoulder. It stays put while you reach, and comes along when you've walked or turned away.
    const yaw = head.yaw + 0.7;
    const want = new THREE.Vector3(head.x - Math.sin(yaw) * 0.52, head.y - 0.14, head.z - Math.cos(yaw) * 0.52);
    if (!this.placed || this.mesh.position.distanceTo(want) > 0.8) {
      this.mesh.position.copy(want);
      this.mesh.lookAt(head.x, head.y, head.z);
      this.placed = true;
      this.wasIn = true;      // not a press, a hand that happens to be where it has just arrived
    }
    let inside = false;
    for (const tip of fingertips) {
      const local = this.mesh.worldToLocal(new THREE.Vector3(tip[0], tip[1], tip[2]));
      if (Math.abs(local.z) < 0.018 && Math.abs(local.x) < WIDTH_M / 2 && Math.abs(local.y) < HEIGHT_M / 2) {
        inside = true;
        if (!this.wasIn) this.pressAtLocal(local.x, local.y, now);
      }
    }
    this.wasIn = inside;
  }

  // Is the head turned to the panel?
  looked(p, o) {
    if (!this.mesh.visible) return false;
    const toPanel = this.mesh.position.clone().sub(new THREE.Vector3(p.x, p.y, p.z)).normalize();
    const ahead = new THREE.Vector3(0, 0, -1).applyQuaternion(new THREE.Quaternion(o.x, o.y, o.z, o.w));
    return ahead.dot(toPanel) > Math.cos(0.65);
  }

  pressAtLocal(lx, ly, now) {
    if (now - this.pressAt < 500) return;
    const x = (lx + WIDTH_M / 2) / PX, y = (HEIGHT_M / 2 - ly) / PX;
    for (const b of this.buttons) {
      if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) {
        this.pressAt = now;
        this.pressCount++;
        if (b.action.turn) { if (b.action.turn === "tasks") this.taskPage++; else this.worldPage++; this.nextDraw = 0; }
        else this.onPress(b.action);
        return;
      }
    }
  }

  // A ray from a look and a pinch, if this browser reports one.
  ray(origin, direction, now) {
    if (!this.mesh.visible) return false;
    this.raycaster.set(origin, direction);
    const hit = this.raycaster.intersectObject(this.mesh)[0];
    if (!hit) return false;
    const local = this.mesh.worldToLocal(hit.point.clone());
    this.pressAtLocal(local.x, local.y, now);
    return true;
  }
}
