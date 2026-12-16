import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { cspPlugin } from "./csp";
import { preloadChunksPlugin } from "./preload-chunks";
import { devExamplesPlugin } from "./dev-examples";
import { galleryFilterPlugin } from "./gallery-filter";
import { devFixturesPlugin } from "./dev-fixtures";

export default defineConfig({
  base: "./",
  plugins: [
    react(),
    cspPlugin(),
    preloadChunksPlugin(),
    devFixturesPlugin(),
    devExamplesPlugin(),
    galleryFilterPlugin(),
  ],
  build: {
    target: "es2022",
    // The CSP has no font-src, so fonts must stay separate files (no data: URIs).
    assetsInlineLimit: (file) => (/\.woff2?$/.test(file) ? false : undefined),
  },
});
