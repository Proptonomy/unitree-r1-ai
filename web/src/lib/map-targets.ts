import type { Json } from "./api";

export type MapView = "memory" | "sim";
export interface MapTargetRef { source: MapView; kind: string; key: string; map_id: string; label: string }
export interface MapObject extends MapTargetRef {
  x: number; y: number;
  radius?: number;
  box?: { width: number; depth: number; yaw: number };
  segment?: [number, number, number, number];
}
export const objectKey = (o: MapTargetRef) => `${o.kind}:${o.key}`;
export const targetRef = ({ source, kind, key, map_id, label }: MapTargetRef): MapTargetRef => ({ source, kind, key, map_id, label });

export function mapObjects(view: MapView, data: Json): MapObject[] {
  if (!data) return [];
  const source = view, map_id = view === "memory" ? data.map_id : String(data.name || "sim");
  if (!map_id) return [];
  if (view === "memory") return (data.landmarks || []).map((p: Json) => ({
    source, map_id, kind: "landmark", key: String(p.id), label: p.label, x: p.x, y: p.y, radius: 0,
  }));
  const result: MapObject[] = [];
  for (const [group, kind] of [["boxes", "box"], ["pillars", "pillar"], ["people", "person"], ["animals", "animal"]]) {
    (data[group] || []).forEach((p: Json, index: number) => {
      const label = kind === "person" ? `Person ${p.id}` : kind === "animal"
        ? `${String(p.kind || "Animal").replace(/^./, (s) => s.toUpperCase())} ${p.id}` : p.name || kind[0].toUpperCase() + kind.slice(1);
      result.push({ source, map_id, kind, key: String(kind === "person" || kind === "animal" ? p.id : index),
        label, x: p.pos[0], y: p.pos[1], radius: p.r || p.radius || 0.22,
        ...(kind === "box" ? { box: { width: p.size[0], depth: p.size[1], yaw: (p.yaw_deg || 0) * Math.PI / 180 } } : {}),
      });
    });
  }
  if (data.door) {
    const d = data.door, a = d.a || [d.x, d.y0], b = d.b || [d.x, d.y1];
    result.push({ source, map_id, kind: "door", key: "door", label: d.name || "Door",
      x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, segment: [a[0], a[1], b[0], b[1]] });
  }
  return result.filter((o) => Number.isFinite(o.x) && Number.isFinite(o.y));
}

/** Distance to the visible footprint, so rotated boxes and narrow doors remain selectable. */
export function pickObject(objects: MapObject[], x: number, y: number, tolerance: number): MapObject | null {
  let best: MapObject | null = null, score = Infinity;
  for (const o of objects) {
    const dx = x - o.x, dy = y - o.y;
    let edge = Math.max(0, Math.hypot(dx, dy) - (o.radius || 0));
    if (o.box) {
      const c = Math.cos(o.box.yaw), s = Math.sin(o.box.yaw);
      edge = Math.hypot(Math.max(0, Math.abs(c * dx + s * dy) - o.box.width / 2),
        Math.max(0, Math.abs(-s * dx + c * dy) - o.box.depth / 2));
    } else if (o.segment) {
      const [ax, ay, bx, by] = o.segment, vx = bx - ax, vy = by - ay;
      const t = Math.max(0, Math.min(1, ((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy || 1)));
      edge = Math.hypot(x - ax - t * vx, y - ay - t * vy);
    }
    const rank = edge + Math.hypot(dx, dy) * 0.001;
    if (edge <= tolerance && rank < score) { best = o; score = rank; }
  }
  return best;
}

export function canvasToWorld(view: MapView, x: number, y: number, xf: { s: number; cx: number; cy: number; W: number; H: number }): [number, number] {
  const horizontal = (x - xf.W / 2) / xf.s + xf.cx, vertical = (xf.H / 2 - y) / xf.s + xf.cy;
  return view === "sim" ? [horizontal, vertical] : [vertical, -horizontal];
}
