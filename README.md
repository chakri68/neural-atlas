# Neural Atlas

An interactive, zoomable atlas of language-model activations: open a recorded inference run (`.natlas`) in the browser, or capture your own with a local PyTorch runtime.

Status: specification stage — no implementation yet. Start with [docs/](docs/README.md).

## Web viewer

The viewer is a static site in `apps/web` (Vite + React + TypeScript). It shares the JSON Schemas and generated types in `packages/trace-schema`.

```
pnpm install
pnpm --filter web dev      # dev server
pnpm -r typecheck && pnpm -r test && pnpm format:check
pnpm --filter web build    # static build in apps/web/dist
pnpm --filter @neural-atlas/trace-schema gen-types   # regenerate src/types.ts after a schema change
```
