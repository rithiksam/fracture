import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  base: "./",
  build: {
    outDir: "../src/fracture/server/static",
    emptyOutDir: true,
    chunkSizeWarningLimit: 4000,
  },
  server: { proxy: { "/data": "http://127.0.0.1:8321" } },
});
