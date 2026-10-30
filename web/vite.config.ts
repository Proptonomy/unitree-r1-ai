import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The viewer is a plain Vite app: `npm run dev` serves it with hot reload on :5190 and proxies the bridge's API
// and the shared vision scripts (/static, the MediaPipe cache at /vendor) to a running bridge, so a UI change
// never restarts the bridge. `npm run build` writes web/dist (not committed), which the bridge also serves at /
// when it is there: a viewer without Node, e.g. for a phone on the bridge's port.
const BRIDGE = process.env.R1AI_BRIDGE_URL || "http://127.0.0.1:8765";

export default defineConfig({
  base: "/",
  plugins: [react(), tailwindcss()],
  build: {
    // fonts and icons are bundled (the viewer runs at events with bad internet); keep them as files
    assetsInlineLimit: 0,
    sourcemap: false,
  },
  server: {
    host: "127.0.0.1",  // like the bridge: this machine only (it proxies the robot's controls); --host 0.0.0.0 for a phone
    proxy: { "/api": BRIDGE, "/static": BRIDGE, "/vendor": BRIDGE, "/map3d": BRIDGE },
  },
});
