/** Pixi overlays: hatch, non-finite markers, hover/selection outlines, layer labels, minimap. */
import {
  BufferImageSource,
  Container,
  Graphics,
  Rectangle,
  Sprite,
  Text,
  Texture,
  TilingSprite,
  type FederatedPointerEvent,
} from "pixi.js";
import { countTexture } from "../app/debug";
import { fadeAlpha, lerpRect, SELECTION_MS } from "./fade";
import type { Rect } from "./layout";

/** Theme tokens (docs/ui-theme.md). */
export const THEME = {
  bg: 0x000000,
  panel: 0x0b0b0a,
  border: 0x2b2925,
  text: 0xece7da,
  muted: 0x8b8574,
  accent: 0xffb000,
  accentDim: 0xcc8a00,
  warn: 0xff6a2b,
} as const;

const HATCH_SIZE = 8;

/** RGBA for the "Not recorded" hatch: `#2b2925` diagonal stripes on `#0b0b0a`. */
export function hatchPixels(size = HATCH_SIZE): Uint8Array {
  const px = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const stripe = (x + y) % size < 2;
      const c = stripe ? THEME.border : THEME.panel;
      px.set(
        [(c >> 16) & 255, (c >> 8) & 255, c & 255, 255],
        (y * size + x) * 4,
      );
    }
  }
  return px;
}

/** Texture from worker RGBA, sampled nearest. Counted for `__naDebug.textures()`. */
export function rgbaTexture(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  addressMode: "clamp-to-edge" | "repeat" = "clamp-to-edge",
  frame?: { w: number; h: number },
): Texture {
  const source = new BufferImageSource({
    resource: new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength),
    width,
    height,
    scaleMode: "nearest",
    addressMode,
    autoGenerateMipmaps: false,
    alphaMode: "premultiply-alpha-on-upload",
  });
  countTexture(1);
  return new Texture({
    source,
    ...(frame && { frame: new Rectangle(0, 0, frame.w, frame.h) }),
  });
}

export function destroyCountedTexture(t: Texture): void {
  t.destroy(true);
  countTexture(-1);
}

/** Hatched "Not recorded" regions in world space. Stripes keep a constant screen size. */
export class HatchLayer {
  readonly container = new Container({ label: "hatch" });
  private readonly texture: Texture;
  private groups = new Map<number, TilingSprite[]>();

  constructor() {
    this.texture = rgbaTexture(hatchPixels(), HATCH_SIZE, HATCH_SIZE, "repeat");
  }

  /** Replace all regions. `groups` maps a group id (layer or column run) to its rects. */
  setRegions(groups: Map<number, Rect[]>): void {
    this.container.removeChildren().forEach((c) => c.destroy());
    this.groups.clear();
    for (const [id, rects] of groups) {
      const sprites = rects.map((r) => {
        const s = new TilingSprite({
          texture: this.texture,
          width: r.w,
          height: r.h,
        });
        s.position.set(r.x, r.y);
        s.visible = false;
        this.container.addChild(s);
        return s;
      });
      this.groups.set(id, sprites);
    }
  }

  show(id: number, on: boolean): void {
    for (const s of this.groups.get(id) ?? []) s.visible = on;
  }

  showAll(on: boolean): void {
    for (const id of this.groups.keys()) this.show(id, on);
  }

  /** Keep one texel per CSS pixel at any zoom. */
  setScale(worldScale: number): void {
    const k = 1 / worldScale;
    for (const c of this.container.children)
      (c as TilingSprite).tileScale.set(k, k);
  }

  destroy(): void {
    this.container.destroy({ children: true });
    destroyCountedTexture(this.texture);
  }
}

/** Hover, selection and cursor outlines plus non-finite crosses, all in world space. */
export class Outlines {
  readonly container = new Container({ label: "outlines" });
  private readonly markers = new Graphics();
  private readonly cursor = new Graphics();
  private readonly selection = new Graphics();
  private readonly hover = new Graphics();
  /** Selection tween: target rect, start rect and time, and the rect drawn last. */
  private selTo: Rect | null = null;
  private selFrom: Rect | null = null;
  private selStart: number | null = null;
  private selDrawn: Rect | null = null;

  constructor() {
    this.container.addChild(
      this.markers,
      this.cursor,
      this.selection,
      this.hover,
    );
  }

  private static box(g: Graphics, r: Rect | null, color: number): void {
    g.clear();
    if (!r) return;
    g.rect(r.x, r.y, r.w, r.h).stroke({ width: 1, color, pixelLine: true });
  }

  setHover(r: Rect | null): void {
    Outlines.box(this.hover, r, THEME.text);
  }

  /**
   * Set the selection rect at time `now` (ms). With `animate`, a move between two rects tweens
   * over SELECTION_MS from wherever the outline is drawn now; otherwise it snaps. Calling again
   * with the same rect continues the running tween. Returns true while a tween is running.
   */
  setSelection(r: Rect | null, now = 0, animate = false): boolean {
    if (!sameRect(r, this.selTo)) {
      const from = this.selDrawn;
      if (animate && from && r) {
        this.selFrom = from;
        this.selStart = now;
      } else {
        this.selStart = null;
      }
      this.selTo = r;
    }
    let draw = this.selTo;
    if (this.selStart !== null && this.selFrom && this.selTo) {
      const t = fadeAlpha(now - this.selStart, SELECTION_MS);
      if (t >= 1) this.selStart = null;
      else draw = lerpRect(this.selFrom, this.selTo, t);
    }
    if (!sameRect(draw, this.selDrawn)) {
      Outlines.box(this.selection, draw, THEME.accent);
      this.selDrawn = draw;
    }
    return this.selStart !== null;
  }

  /** The current-token column in the overview. */
  setCursor(r: Rect | null): void {
    Outlines.box(this.cursor, r, THEME.accentDim);
  }

  /** Draw a ✕ in each cell rect (non-finite values at L3). */
  setMarkers(cells: Rect[]): void {
    const g = this.markers;
    g.clear();
    if (cells.length === 0) return;
    for (const r of cells) {
      const i = r.w * 0.2;
      g.moveTo(r.x + i, r.y + i).lineTo(r.x + r.w - i, r.y + r.h - i);
      g.moveTo(r.x + r.w - i, r.y + i).lineTo(r.x + i, r.y + r.h - i);
    }
    g.stroke({ width: 1, color: THEME.bg, pixelLine: true });
  }

  destroy(): void {
    this.container.destroy({ children: true });
  }
}

function sameRect(a: Rect | null, b: Rect | null): boolean {
  if (a === null || b === null) return a === b;
  return a.x === b.x && a.y === b.y && a.w === b.w && a.h === b.h;
}

export const blockLabel = (layer: number): string =>
  `Block ${String(layer).padStart(2, "0")}`;

/** Screen-space "Block NN" labels, right-aligned at a given screen x. */
export class LayerLabels {
  readonly container = new Container({ label: "labels" });
  private texts: Text[] = [];

  setLayers(n: number): void {
    this.container.removeChildren().forEach((c) => c.destroy());
    this.texts = Array.from({ length: n }, (_, l) => {
      const t = new Text({
        text: blockLabel(l),
        style: {
          fontFamily: "JetBrains Mono, monospace",
          fontSize: 11,
          fill: THEME.muted,
        },
        resolution: Math.min(window.devicePixelRatio || 1, 2),
      });
      t.anchor.set(1, 0.5);
      this.container.addChild(t);
      return t;
    });
  }

  /**
   * Position labels. `centreY(l)` is a layer's screen centre; `right` the screen x to align to.
   * When layers are closer than 14 px only every k-th label is shown.
   */
  layout(
    right: number,
    centreY: (layer: number) => number,
    spacing: number,
    screenH: number,
  ): void {
    const every = Math.max(1, Math.ceil(14 / Math.max(spacing, 1e-6)));
    this.texts.forEach((t, l) => {
      const y = centreY(l);
      t.visible = l % every === 0 && y > -10 && y < screenH + 10 && right > 8;
      t.position.set(right, y);
    });
  }

  destroy(): void {
    this.container.destroy({ children: true });
  }
}

const MINIMAP_W = 120;
const MINIMAP_H = 120;
const MINIMAP_PAD = 6;

/** Low-resolution picture of the whole world with the visible rectangle; click to navigate. */
export class Minimap {
  readonly container = new Container({ label: "minimap" });
  private readonly bg = new Graphics();
  private readonly content = new Container();
  private readonly frame = new Graphics();
  private sprites: Sprite[] = [];
  private scale = 1;
  private world = { w: 1, h: 1 };

  constructor(onNavigate: (wx: number, wy: number) => void) {
    this.container.addChild(this.bg, this.content, this.frame);
    this.container.eventMode = "static";
    this.container.cursor = "pointer";
    const go = (e: FederatedPointerEvent) => {
      e.stopPropagation();
      const p = this.content.toLocal(e.global);
      onNavigate(p.x, p.y);
    };
    this.container.on("pointerdown", go);
  }

  /** World size and the world rect of each sprite slot (one per layer, or one for the overview). */
  setWorld(world: { w: number; h: number }, slots: Rect[]): void {
    this.world = world;
    this.scale = Math.min(
      (MINIMAP_W - 2 * MINIMAP_PAD) / world.w,
      (MINIMAP_H - 2 * MINIMAP_PAD) / world.h,
    );
    const w = world.w * this.scale + 2 * MINIMAP_PAD;
    const h = world.h * this.scale + 2 * MINIMAP_PAD;
    this.bg
      .clear()
      .rect(0, 0, w, h)
      .fill({ color: THEME.panel, alpha: 0.92 })
      .stroke({ width: 1, color: THEME.border, pixelLine: true });
    this.content.position.set(MINIMAP_PAD, MINIMAP_PAD);
    this.content.scale.set(this.scale);
    this.content.removeChildren().forEach((c) => c.destroy());
    this.sprites = slots.map(() => {
      const s = new Sprite();
      s.visible = false;
      this.content.addChild(s);
      return s;
    });
  }

  get size(): { w: number; h: number } {
    return {
      w: this.world.w * this.scale + 2 * MINIMAP_PAD,
      h: this.world.h * this.scale + 2 * MINIMAP_PAD,
    };
  }

  /** Projected size of one world cell in the minimap, for choosing a pooling level. */
  get cellPx(): number {
    return this.scale;
  }

  setTexture(slot: number, tex: Texture | null, r: Rect): void {
    const s = this.sprites[slot];
    if (!s) return;
    if (!tex) {
      s.visible = false;
      return;
    }
    s.texture = tex;
    s.position.set(r.x, r.y);
    s.width = r.w;
    s.height = r.h;
    s.visible = true;
  }

  setView(r: Rect): void {
    const x0 = Math.max(0, r.x);
    const y0 = Math.max(0, r.y);
    const x1 = Math.min(this.world.w, r.x + r.w);
    const y1 = Math.min(this.world.h, r.y + r.h);
    this.frame.clear();
    if (x1 <= x0 || y1 <= y0) return;
    this.frame
      .rect(
        MINIMAP_PAD + x0 * this.scale,
        MINIMAP_PAD + y0 * this.scale,
        (x1 - x0) * this.scale,
        (y1 - y0) * this.scale,
      )
      .stroke({ width: 1, color: THEME.accent, pixelLine: true });
  }

  destroy(): void {
    this.container.destroy({ children: true });
  }
}
