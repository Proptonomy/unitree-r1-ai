// Talking to the bridge: the same token handling and error line as the earlier plain-HTML viewer.
import { createStore } from "./store";

const params = new URLSearchParams(location.search);
export const token = params.get("token");
/** A bridge path with the token, for GETs, <img> sources and links. */
export const q = (p: string) => (token ? p + (p.includes("?") ? "&" : "?") + "token=" + encodeURIComponent(token) : p);
export const headers: Record<string, string> = { "Content-Type": "application/json" };
if (token) headers["X-R1-Token"] = token;

/** The last refusal or network error from a POST, shown over STOP. */
export const errorStore = createStore({ text: "" });

// biome-ignore lint: the bridge's replies are loosely typed JSON
export type Json = any;

/** POST with a 3 s timeout; a refusal or failure goes to the error line (as the earlier plain-HTML viewer's post()). */
export async function post(path: string, body?: unknown, timeoutMs = 3000): Promise<Json | undefined> {
  try {
    const r = await fetch(path, { method: "POST", headers, body: JSON.stringify(body || {}), signal: AbortSignal.timeout(timeoutMs) });
    const j = await r.json().catch(() => ({}));
    errorStore.set({ text: r.ok ? "" : j.detail || r.statusText });
    return j;
  } catch (e) {
    errorStore.set({ text: String(e) });
  }
}

/** GET JSON, or null when the bridge answers with an error (a feature this bridge doesn't have). */
export async function getJson(path: string, timeoutMs = 3000): Promise<Json | null> {
  const r = await fetch(q(path), { signal: AbortSignal.timeout(timeoutMs) });
  return r.ok ? r.json() : null;
}

export const css = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
export const $ = (id: string) => document.getElementById(id);
