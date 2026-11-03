import { defineConfig } from "vite";

// The physics runs in sim/teleop/server.py (:8797); this dev server only serves the page, with hot reload, and
// forwards the game's WebSocket to it, so a UI edit never restarts the simulation.
const SIM = process.env.TELEOP_SIM ?? "127.0.0.1:8797";

export default defineConfig({
  server: {
    proxy: {
      "/ws": { target: `ws://${SIM}`, ws: true },
      "/api": { target: `http://${SIM}` },
    },
  },
  build: { outDir: "dist", emptyOutDir: true },
});
