import type { Plugin } from "vite";

/**
 * Preloads every non-entry JS chunk (lazy and shared) (PixiJS loads its renderer chunks on demand). Without this, a
 * page loaded online and then taken offline could not start the canvas: the static host sends
 * `no-cache`, so the chunks would be refetched at first use. `modulepreload` puts them in the
 * page's module map at load time.
 */
export function preloadChunksPlugin(): Plugin {
  return {
    name: "natlas-preload-chunks",
    apply: "build",
    transformIndexHtml: {
      order: "post",
      handler(_html, ctx) {
        const bundle = ctx.bundle;
        if (!bundle) return [];
        return Object.values(bundle)
          .filter((f) => f.type === "chunk" && !f.isEntry)
          .map((f) => ({
            tag: "link",
            attrs: { rel: "modulepreload", href: `./${f.fileName}` },
            injectTo: "head" as const,
          }));
      },
    },
  };
}
