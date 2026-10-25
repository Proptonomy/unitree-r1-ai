import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The bridge serves the built viewer at /next (src/r1ai/bridge/app.py). The bundle is committed, so
// `r1ai bridge` needs no Node; `npm run build` rewrites it. `npm run dev` proxies the bridge's API and
// the shared vision scripts (/static, the MediaPipe cache at /vendor) to a running bridge.
const BRIDGE = process.env.R1AI_BRIDGE_URL || "http://127.0.0.1:8765";

export default defineConfig({
  base: "/next/",
  plugins: [react(), tailwindcss()],
  build: {
    outDir: "../src/r1ai/bridge/static/next",
    emptyOutDir: true,
    assetsDir: "assets",
    // fonts and icons are bundled (the viewer runs at events with bad internet); keep them as files
    assetsInlineLimit: 0,
    sourcemap: false,
  },
  server: {
    proxy: { "/api": BRIDGE, "/static": BRIDGE, "/vendor": BRIDGE, "/map3d": BRIDGE },
  },
});
