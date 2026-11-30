import { defineConfig } from "vite";

// The site is published on GitHub Pages under /<repo>/, so every asset
// URL is kept relative ("./") and the app works at any base path (and
// from file:// or any static host).  No frontend framework: the UI is
// plain TypeScript + canvas (see src/).
export default defineConfig({
  base: "./",
  worker: {
    format: "es",
  },
  build: {
    target: "es2022",
    // The worker and the canvas UI need no polyfills; keep the bundle
    // small since the real weight is the Pyodide runtime (from CDN).
    sourcemap: true,
  },
});
