import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  // Serve at /console (mounted by api/threat_detection_api.py) AND at the
  // vite dev server root — relative base keeps both modes working.
  base: "/console/",
  server: {
    host: "0.0.0.0",
    port: 5173,
    proxy: {
      "/api/v1": { target: "http://localhost:8000", changeOrigin: true },
      "/sensor": { target: "http://localhost:8000", changeOrigin: true },
      "/ws": { target: "ws://localhost:8000", ws: true },
    },
  },
  build: { outDir: "dist", sourcemap: false },
});
