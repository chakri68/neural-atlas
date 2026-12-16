import type { Plugin } from "vite";

export const CSP =
  "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; connect-src 'self'";

/** Injects the CSP meta at build time only (dev needs the React Refresh inline preamble). */
export function cspPlugin(): Plugin {
  return {
    name: "natlas-csp",
    apply: "build",
    transformIndexHtml() {
      return [
        {
          tag: "meta",
          attrs: { "http-equiv": "Content-Security-Policy", content: CSP },
          injectTo: "head-prepend",
        },
      ];
    },
  };
}
