import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { cspPlugin } from "./csp";

export default defineConfig({
  base: "./",
  plugins: [react(), cspPlugin()],
  build: {
    target: "es2022",
    // The CSP has no font-src, so fonts must stay separate files (no data: URIs).
    assetsInlineLimit: (file) => (/\.woff2?$/.test(file) ? false : undefined),
  },
});
