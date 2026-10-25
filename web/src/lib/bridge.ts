// The bridge's state, polled as the earlier plain-HTML viewer does: /api/state again 150 ms after each answer.
import { getJson, q } from "./api";
import { createStore } from "./store";
import type { Json } from "./api";

export interface Activity { what: string; model?: string; since: number }
export const bridgeStore = createStore({
  state: null as Json,
  /** round trip of the last poll, ms; null while the bridge is not answering */
  ms: null as number | null,
  lost: false,
  activity: [] as Activity[],
  /** server clock minus ours, seconds: elapsed times use the server's clock so skew doesn't matter */
  skew: 0,
  /** the last battery seen, kept while the link is down (drawn as stale) */
  battery: null as Json,
  /** the bridge said it has no camera */
  noCamera: false,
});
export const serverNow = () => Date.now() / 1000 + bridgeStore.get().skew;

type Listener = (s: Json) => void;
const listeners = new Set<Listener>();
/** Called with every fresh state (~7 times a second), outside React: canvases draw from here. */
export function onState(fn: Listener) { listeners.add(fn); return () => listeners.delete(fn); }

async function tick() {
  const t0 = performance.now();
  try {
    const r = await fetch(q("/api/state"), { signal: AbortSignal.timeout(1500) });
    if (r.ok) {
      const s = await r.json();
      const ms = Math.round(performance.now() - t0);
      bridgeStore.set((b) => ({
        state: s, ms, lost: false,
        activity: Array.isArray(s.activity) ? s.activity : [],
        skew: typeof s.now === "number" ? s.now - Date.now() / 1000 : b.skew,
        battery: s.robot.battery || null,
        noCamera: b.noCamera || !s.camera,
      }));
      for (const fn of listeners) fn(s);
    }
  } catch {
    bridgeStore.set({ ms: null, lost: true, activity: [] });
  }
  const s = bridgeStore.get().state;
  const active = s && (s.robot?.moving || s.robot?.performing || s.robot?.taught_playing || s.arms?.active || s.robot?.backend === "sim");
  setTimeout(tick, active ? 45 : 120);
}
let started = false;
export function startPolling() { if (!started) { started = true; tick(); } }
export { getJson };
