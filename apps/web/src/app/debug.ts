/**
 * Test hook for e2e: `window.__naDebug`. Installed outside production builds, or with `?debug=1`.
 * Parts of the app register sources here.
 */

export interface DebugPoint {
  x: number;
  y: number;
}

export interface DebugLayout {
  view: "units" | "overview";
  /** Screen = world * scale + offset, in CSS pixels relative to the canvas. */
  scale: number;
  offsetX: number;
  offsetY: number;
  /** The canvas's client rectangle. */
  canvas: { left: number; top: number; width: number; height: number };
  layers: number;
  /** Units in layer 0 (units view) or token positions (overview). */
  width: number;
  /** Units view: units per layer and each layer's top row (world cells). */
  widths: number[];
  tops: number[];
  cols: number;
  rows: number;
  gutter: number;
  gap: number;
  level: number;
  /** True while the render loop runs; false when idle (render on demand). */
  ticking: boolean;
  /**
   * Per main sprite (one per layer; one for the overview): the token position its visible
   * front texture shows, or null. A cross-fade's backing sprite never counts. The overview
   * sprite shows every token, so it reports null.
   */
  shownPositions: (number | null)[];
  /**
   * Per main sprite: the token position its backing (cross-fade) sprite shows while that
   * sprite is visible, else null. All null once fades have ended.
   */
  backPositions: (number | null)[];
}

export interface DebugCell {
  layer: number;
  unit?: number;
  position?: number;
}

export interface CanvasDebugSource {
  layout(): DebugLayout | null;
  /** Client (page) coordinates of a cell's centre, or null if it is not in the current view. */
  cellToClient(cell: DebugCell): DebugPoint | null;
  lastHover(): unknown;
}

export interface NaDebug {
  textures(): number;
  /** Live archive workers: created minus terminated. */
  workers(): number;
  layout(): DebugLayout | null;
  cellToClient(cell: DebugCell): DebugPoint | null;
  lastHover(): unknown;
}

declare global {
  interface Window {
    __naDebug?: NaDebug;
  }
}

export function debugEnabled(): boolean {
  if (import.meta.env.MODE !== "production") return true;
  try {
    return new URLSearchParams(window.location.search).get("debug") === "1";
  } catch {
    return false;
  }
}

const canvases = new Set<CanvasDebugSource>();
let liveTextures = 0;

/**
 * Count GPU textures as they are created (+1) and destroyed (-1). The count is global, so
 * textures leaked by an unmounted canvas still show up in `__naDebug.textures()`.
 */
export function countTexture(delta: 1 | -1): void {
  liveTextures += delta;
}

let liveWorkers = 0;

/** Count archive workers as they are created (+1) and terminated (-1). */
export function countWorker(delta: 1 | -1): void {
  liveWorkers += delta;
}

export const liveWorkerCount = (): number => liveWorkers;

export const liveTextureCount = (): number => liveTextures;

const first = (): CanvasDebugSource | undefined =>
  canvases.values().next().value;

function install(): void {
  if (typeof window === "undefined" || window.__naDebug) return;
  window.__naDebug = {
    textures: () => liveTextures,
    workers: () => liveWorkers,
    layout: () => first()?.layout() ?? null,
    cellToClient: (cell) => first()?.cellToClient(cell) ?? null,
    lastHover: () => first()?.lastHover() ?? null,
  };
}

export function installDebug(): void {
  if (debugEnabled()) install();
}

/** Register a canvas; returns the unregister function. No-op unless debugging is enabled. */
export function registerCanvasDebug(src: CanvasDebugSource): () => void {
  if (!debugEnabled()) return () => {};
  install();
  canvases.add(src);
  return () => {
    canvases.delete(src);
  };
}
