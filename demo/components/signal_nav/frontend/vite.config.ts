import { defineConfig } from "vite";

// base "./" keeps every asset reference relative so the committed dist/
// works when Streamlit serves it from /component/<name>/ without a CDN.
export default defineConfig({
  base: "./",
  build: {
    outDir: "../dist",
    emptyOutDir: true,
    target: "es2020",
    assetsDir: "assets",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ["three"],
        },
      },
    },
  },
});
