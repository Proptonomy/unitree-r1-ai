import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { join, relative, resolve, sep } from "node:path";
import type { IncomingMessage, ServerResponse } from "node:http";
import { zipSync } from "fflate";
import { defineConfig, type Plugin } from "vite";

// COOP/COEP so the mujoco wasm's SharedArrayBuffer/threads are usable.
// A production host must send these too (see README).
const crossOriginIsolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

// r1ai: the bridge whose controls the sim follows (the user's simulator bridge by default, never the robot's 8765
// unless asked), proxied so the page's requests stay same-origin under COEP.
const BRIDGE = process.env.R1AI_BRIDGE_URL || "http://127.0.0.1:8766";
// r1ai: Unitree's policy packs, never in git: a bundle (r1-all.zip), pack .zips, or extracted pack folders.
const PACKS = resolve(process.env.R1AI_POLICY_PACKS || join(homedir(), ".cache", "r1ai", "policy-packs"));

/** r1ai: serve the policy-pack folder read-only, so the app imports it on first load instead of a file picker.
 *   GET /r1ai/packs/index.json   {dir, items: [{path, size, kind: "zip" | "folder"}]}
 *   GET /r1ai/packs/zip/<path>   a .zip as-is, or an extracted pack folder (one with pack.json) zipped on the fly */
function policyPacks(): Plugin {
  const list = () => {
    const items: { path: string; size: number; kind: "zip" | "folder" }[] = [];
    const walk = (dir: string, depth: number) => {
      for (const name of readdirSync(dir).sort()) {
        if (name.startsWith(".")) continue;
        const p = join(dir, name), st = statSync(p);
        const rel = relative(PACKS, p).split(sep).join("/");
        if (st.isFile() && name.endsWith(".zip")) items.push({ path: rel, size: st.size, kind: "zip" });
        else if (st.isDirectory() && existsSync(join(p, "pack.json"))) items.push({ path: rel, size: 0, kind: "folder" });
        else if (st.isDirectory() && depth < 3) walk(p, depth + 1);
      }
    };
    if (existsSync(PACKS)) walk(PACKS, 0);
    return items;
  };
  const folderZip = (dir: string) => {
    const files: Record<string, Uint8Array> = {};
    const walk = (d: string) => {
      for (const name of readdirSync(d)) {
        const p = join(d, name);
        if (statSync(p).isDirectory()) walk(p);
        else files[relative(dir, p).split(sep).join("/")] = new Uint8Array(readFileSync(p));
      }
    };
    walk(dir);
    return zipSync(files, { level: 0 });
  };
  const handle = (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const url = decodeURIComponent((req.url ?? "").split("?")[0]);
    if (!url.startsWith("/r1ai/packs/")) return next();
    if (req.method !== "GET" && req.method !== "HEAD") { res.statusCode = 405; return res.end(); }
    try {
      if (url === "/r1ai/packs/index.json") {
        res.setHeader("Content-Type", "application/json");
        res.setHeader("Cache-Control", "no-store");
        return res.end(JSON.stringify({ dir: PACKS.replace(homedir(), "~"), items: list() }));
      }
      if (url.startsWith("/r1ai/packs/zip/")) {
        const p = resolve(PACKS, url.slice("/r1ai/packs/zip/".length));
        if (p !== PACKS && !p.startsWith(PACKS + sep)) { res.statusCode = 403; return res.end(); }
        const st = existsSync(p) ? statSync(p) : null;
        const body = st?.isFile() && p.endsWith(".zip") ? readFileSync(p)
          : st?.isDirectory() && existsSync(join(p, "pack.json")) ? folderZip(p) : null;
        if (!body) { res.statusCode = 404; return res.end(); }
        res.setHeader("Content-Type", "application/zip");
        res.setHeader("Content-Length", String(body.length));
        return res.end(body);
      }
      res.statusCode = 404;
      res.end();
    } catch (e) {
      res.statusCode = 500;
      res.end(String(e));
    }
  };
  return {
    name: "r1ai-policy-packs",
    configureServer: (s) => { s.middlewares.use(handle); },
    configurePreviewServer: (s) => { s.middlewares.use(handle); },
  };
}

export default defineConfig({
  plugins: [policyPacks()],
  // mujoco's emscripten glue does dynamic wasm fetches; don't prebundle it
  optimizeDeps: { exclude: ["mujoco", "onnxruntime-web"] },
  server: {
    host: "127.0.0.1",  // r1ai: this machine only, like the bridge and the viewer (it proxies the bridge's controls)
    port: 5196,
    strictPort: true,
    headers: crossOriginIsolation,
    proxy: { "/api": BRIDGE },
    watch: {
      ignored: [
        "**/workbench_configs/**",
        "**/decrypted/**",
        "**/policy-packs/**",
        "**/docs/**",
        "**/.git/**",
      ],
    },
  },
  preview: { headers: crossOriginIsolation, port: 5196, strictPort: true, proxy: { "/api": BRIDGE } },
  build: {
    target: "es2022",
    rollupOptions: {
      input: { main: "index.html" },
    },
  },
  worker: { format: "es" },
});
