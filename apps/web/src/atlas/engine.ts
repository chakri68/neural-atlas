/**
 * The atlas scene: one Pixi Application, one pixi-viewport camera, one sprite per layer tile.
 * Renders on demand: the ticker runs only while something moves, then stops.
 */
// The site CSP has no 'unsafe-eval'; this swaps Pixi's generated code for static paths.
import "pixi.js/unsafe-eval";
import { Viewport } from "pixi-viewport";
import {
  Application,
  Container,
  Sprite,
  type PointData,
  type Texture,
} from "pixi.js";
import {
  registerCanvasDebug,
  type DebugCell,
  type DebugLayout,
} from "../app/debug";
import type { TraceProvider, TraceSummary, UnitTile } from "../trace/provider";
import type { Palette, Transform } from "./colour";
import {
  componentWidths,
  fitCamera,
  insetMargins,
  hoverPosition,
  cameraUnmoved,
  hoverUnit,
  layerDataRects,
  layerRect,
  layerTop,
  nonFiniteCells,
  overviewLayout,
  positionRect,
  tileGeometry,
  unitRect,
  unitsLayout,
  type AtlasLayout,
  type HoverCell,
  type Margins,
  type OverviewLayout,
  type PositionCell,
  type Rect,
  type UnitCell,
  type UnitsLayout,
} from "./layout";
import { prefersReducedMotion } from "../app/reducedMotion";
import {
  fadeAlpha,
  shouldCrossfade,
  TEXTURE_FADE_MS,
  VIEW_FADE_MS,
} from "./fade";
import { chooseLevel, idealLevel } from "./lod";
import {
  destroyCountedTexture,
  HatchLayer,
  LayerLabels,
  Minimap,
  Outlines,
  rgbaTexture,
  THEME,
} from "./overlays";
import { TextureCache } from "./textures";

export type AtlasView = "overview" | "units";
export type Cell = UnitCell | PositionCell;
export type { HoverCell };

/** A worker tile plus the part of it that lies over the layer grid (see tileGeometry). */
type FramedTile = UnitTile & { frame?: { w: number; h: number } };

export interface CameraCommand {
  type: "fit" | "zoomIn" | "zoomOut" | "focus";
  target?: Cell;
  nonce: number;
}

export interface AtlasState {
  provider: TraceProvider;
  summary: TraceSummary;
  /** Tensor kind; defaults to the first recorded kind. */
  kind?: string;
  view: AtlasView;
  position: number;
  transform: Transform;
  palette: Palette;
  scaleMode: "layer" | "shared";
  /** Overview: dim template and special columns to 35%. */
  dimTemplates: boolean;
  /** Screen px kept clear of content by Fit (overlays such as the notice, legend, minimap). */
  insets?: Partial<Margins>;
  selection: Cell | null;
}

export interface AtlasCallbacks {
  onHover(cell: HoverCell | null): void;
  onSelect(cell: Cell | null): void;
  onError(err: unknown): void;
  onContextLost(): void;
}

export const CAMERA_MS = 250;
const ZOOM_STEP = 1.5;
/** Focusing a cell zooms in to at least this many CSS px per cell. */
const FOCUS_PX = 16;
/** Most px per cell the camera allows. */
const MAX_CELL_PX = 96;
/** ✕ markers for non-finite values are drawn at L3 from this cell size up. */
const MARKER_PX = 6;
const MARKER_CAP = 4096;
/** Labels end this many px left of the grid. */
const LABEL_GAP_PX = 8;
const MARGINS: Record<AtlasView, Margins> = {
  units: { left: 8, right: 16, top: 16, bottom: 16 },
  overview: { left: 80, right: 16, top: 16, bottom: 16 },
};

class TileTexture {
  readonly texture: Texture;
  readonly recorded: boolean;
  readonly nonFinite: number[];
  readonly width: number;
  readonly height: number;

  constructor(img: FramedTile) {
    this.texture = rgbaTexture(
      img.rgba,
      img.width,
      img.height,
      "clamp-to-edge",
      img.frame,
    );
    this.recorded = img.recorded;
    this.width = img.width;
    this.height = img.height;
    this.nonFinite = img.recorded ? nonFiniteCells(img.rgba) : [];
  }

  destroy(): void {
    destroyCountedTexture(this.texture);
  }
}

/**
 * Cross-fade bookkeeping for one main sprite. When the sprite's content changes, the old
 * texture moves to a backing sprite underneath and the new one fades in over it. The backing
 * sprite only borrows the texture: its cache key stays pinned (see `sync`) until the fade
 * ends and the backing sprite is hidden, and fade code never destroys a texture.
 */
class Crossfade {
  readonly back = new Sprite();
  /** Cache key of the texture the backing sprite shows, or null when it is hidden. */
  backKey: string | null = null;
  /** Token position the backing sprite shows (units view), or null. Debug only. */
  backPos: number | null = null;
  private start: number | null = null;
  private lastChange = -Infinity;

  constructor(readonly front: Sprite) {
    this.back.visible = false;
  }

  get active(): boolean {
    return this.start !== null;
  }

  /**
   * The front sprite is about to show new content. If the previous change was long enough ago,
   * keep its current texture (`key`) on the backing sprite and start a fade; otherwise swap
   * instantly. A running fade is always cut short first, so fades never queue.
   */
  change(
    now: number,
    key: string | null,
    reduced: boolean,
    pos: number | null = null,
  ): void {
    this.snap();
    const since = now - this.lastChange;
    this.lastChange = now;
    const f = this.front;
    if (!key || !f.visible || !shouldCrossfade(since, TEXTURE_FADE_MS, reduced))
      return;
    const b = this.back;
    b.texture = f.texture;
    b.position.copyFrom(f.position);
    b.width = f.width;
    b.height = f.height;
    b.visible = true;
    this.backKey = key;
    this.backPos = pos;
    this.start = now;
  }

  /** The front sprite's alpha at `now`. */
  alpha(now: number): number {
    return this.start === null
      ? 1
      : fadeAlpha(now - this.start, TEXTURE_FADE_MS);
  }

  /** Advance the fade; the backing sprite is hidden once it ends (whether or not the new
   * texture arrived in time, so another token's data never lingers past the fade). */
  step(now: number): void {
    if (this.start === null) return;
    if (now - this.start >= TEXTURE_FADE_MS) this.snap();
    else this.front.alpha = this.alpha(now);
  }

  /** End any fade at once: backing hidden, front fully opaque. */
  snap(): void {
    this.start = null;
    this.back.visible = false;
    this.backKey = null;
    this.backPos = null;
    this.front.alpha = 1;
  }

  destroy(): void {
    // Sprites never own their textures here; the cache does.
    this.back.destroy();
    this.front.destroy();
  }
}

interface SavedCamera {
  scale: number;
  cx: number;
  cy: number;
}

export class AtlasEngine {
  private readonly viewport: Viewport;
  private readonly tiles = new Container({ label: "tiles" });
  private readonly hatch = new HatchLayer();
  private readonly outlines = new Outlines();
  private readonly labels = new LayerLabels();
  private readonly minimap: Minimap;
  private readonly cache = new TextureCache<TileTexture, FramedTile>(
    (img) => new TileTexture(img),
  );
  private layerSprites: Sprite[] = [];
  private readonly overviewSprite = new Sprite();
  /** Cross-fades for the layer sprites (units view) and the overview sprite. */
  private fades: Crossfade[] = [];
  private readonly overviewFade = new Crossfade(this.overviewSprite);
  /** When the tiles container started fading in after a view switch, or null. */
  private viewFadeStart: number | null = null;
  private selectionTween = false;
  /** Layout key the selection was last drawn in; a selection in another layout snaps. */
  private selectionLayout = "";
  /** Key of the texture each main sprite shows (index = layer; overview uses 0). */
  private shown: (string | null)[] = [];
  private miniShown: (string | null)[] = [];
  /** Token position of the texture each main / minimap sprite shows. */
  private shownPos: (number | null)[] = [];
  private miniPos: (number | null)[] = [];
  /** Width per layer for the current kind (null: no component in model.json). */
  private widths: (number | null)[] = [];
  /** Layers whose tile came back `recorded: false` at a recorded position (no chunk). */
  private missingLayers = new Set<number>();
  private readonly pending = new Set<string>();
  private requests = new AbortController();
  private paramsKey = "";
  private layout!: AtlasLayout;
  private layoutKey = "";
  private level = 0;
  /** Where the last fit put the camera; null once any other camera move happened. */
  private fitted: SavedCamera | null = null;
  private readonly cameras: Partial<Record<AtlasView, SavedCamera>> = {};
  private lastPointer: PointData | null = null;
  private hover: HoverCell | null = null;
  private needsRender = true;
  private idleFrames = 0;
  private dead = false;
  private active = true;
  private readonly resizeObserver: ResizeObserver;
  private readonly unregisterDebug: () => void;
  private readonly removeDomListeners: () => void;

  static async create(
    host: HTMLElement,
    state: AtlasState,
    cb: AtlasCallbacks,
    active = true,
  ): Promise<AtlasEngine> {
    const app = new Application();
    await app.init({
      width: Math.max(1, host.clientWidth),
      height: Math.max(1, host.clientHeight),
      background: THEME.bg,
      antialias: false,
      autoDensity: true,
      resolution: Math.min(window.devicePixelRatio || 1, 2),
      autoStart: false,
      sharedTicker: false,
      preference: "webgl",
    });
    return new AtlasEngine(host, app, state, cb, active);
  }

  private constructor(
    private readonly host: HTMLElement,
    private readonly app: Application,
    private state: AtlasState,
    private readonly cb: AtlasCallbacks,
    active: boolean,
  ) {
    this.active = active;
    app.ticker.stop();
    const canvas = app.canvas;
    canvas.style.display = "block";
    canvas.setAttribute("aria-label", "Activation atlas");
    host.appendChild(canvas);

    this.viewport = new Viewport({
      screenWidth: app.screen.width,
      screenHeight: app.screen.height,
      worldWidth: 1,
      worldHeight: 1,
      events: app.renderer.events,
      ticker: app.ticker,
      disableOnContextMenu: true,
    });
    this.viewport.drag().pinch().wheel().decelerate();
    this.viewport.addChild(
      this.tiles,
      this.hatch.container,
      this.outlines.container,
    );
    this.tiles.addChild(this.overviewFade.back, this.overviewSprite);
    this.minimap = new Minimap((wx, wy) => {
      this.moveCamera({ scale: this.viewport.scale.x, cx: wx, cy: wy }, true);
    });
    app.stage.addChild(
      this.viewport,
      this.labels.container,
      this.minimap.container,
    );

    this.viewport.on("pointermove", (e) => {
      this.lastPointer = { x: e.global.x, y: e.global.y };
      this.updateHover();
    });
    this.viewport.on("pointerleave", () => {
      this.lastPointer = null;
      this.updateHover();
    });
    this.viewport.on("clicked", (e) => {
      const cell = this.pick(e.world.x, e.world.y);
      this.cb.onSelect(cell ? stripFlags(cell) : null);
    });

    app.ticker.add(this.tick);

    const wake = () => this.wake();
    const lost = (e: Event) => {
      e.preventDefault();
      this.cb.onContextLost();
    };
    for (const t of ["pointerdown", "pointermove", "pointerup", "wheel"])
      canvas.addEventListener(t, wake, { passive: true });
    canvas.addEventListener("webglcontextlost", lost);
    this.removeDomListeners = () => {
      for (const t of ["pointerdown", "pointermove", "pointerup", "wheel"])
        canvas.removeEventListener(t, wake);
      canvas.removeEventListener("webglcontextlost", lost);
    };

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);

    this.unregisterDebug = registerCanvasDebug({
      layout: () => this.debugLayout(),
      cellToClient: (c) => this.cellToClient(c),
      lastHover: () => this.hover,
    });

    this.setState(state, true);
  }

  // ---- state ---------------------------------------------------------------

  private get kind(): string {
    return (
      this.state.kind ??
      this.state.summary.coverage.kinds[0] ??
      "mlp.intermediate"
    );
  }

  setState(next: AtlasState, initial = false): void {
    const prev = this.state;
    this.state = next;
    const layoutKey = `${next.view}|${this.kind}|${next.summary.manifest.trace_id}`;
    if (initial || layoutKey !== this.layoutKey) {
      if (!initial) this.saveCamera(prev.view);
      this.buildLayout();
      this.layoutKey = layoutKey;
      this.restoreCamera();
      // Rebuilt at once; the new tiles then fade in (nothing waits on the fade).
      const fade = !initial && !prefersReducedMotion();
      this.viewFadeStart = fade ? performance.now() : null;
      this.tiles.alpha = fade ? 0 : 1;
    }
    // Dismissing the notice changes the insets: re-fit, unless the user has moved the camera.
    if (
      !initial &&
      JSON.stringify(prev.insets) !== JSON.stringify(next.insets) &&
      cameraUnmoved(
        {
          scale: this.viewport.scale.x,
          cx: this.viewport.center.x,
          cy: this.viewport.center.y,
        },
        this.fitted,
      )
    )
      this.fitNow(true);
    const paramsKey = [
      next.view,
      this.kind,
      next.position,
      next.transform,
      next.palette,
      next.scaleMode,
      next.dimTemplates,
    ].join("|");
    if (paramsKey !== this.paramsKey) {
      this.paramsKey = paramsKey;
      this.requests.abort();
      this.requests = new AbortController();
      this.pending.clear();
    }
    // Hover depends only on state (token, layer), so report it now, not on the next frame.
    if (!initial) this.updateHover();
    this.wake();
  }

  command(cmd: CameraCommand): void {
    // A hidden camera nobody can see must not move.
    if (this.dead || !this.active) return;
    const vp = this.viewport;
    const cur: SavedCamera = {
      scale: vp.scale.x,
      cx: vp.center.x,
      cy: vp.center.y,
    };
    switch (cmd.type) {
      case "fit":
        this.fitNow(true);
        break;
      case "zoomIn":
        this.moveCamera({ ...cur, scale: cur.scale * ZOOM_STEP }, true);
        break;
      case "zoomOut":
        this.moveCamera({ ...cur, scale: cur.scale / ZOOM_STEP }, true);
        break;
      case "focus": {
        const r = cmd.target ? this.cellRect(cmd.target) : null;
        if (!r) return;
        this.moveCamera(
          {
            scale: Math.max(cur.scale, FOCUS_PX),
            cx: r.x + r.w / 2,
            cy: r.y + r.h / 2,
          },
          true,
        );
        break;
      }
    }
  }

  destroy(): void {
    if (this.dead) return;
    this.dead = true;
    this.requests.abort();
    this.resizeObserver.disconnect();
    this.removeDomListeners();
    this.unregisterDebug();
    this.app.ticker.stop();
    this.cache.destroyAll();
    this.hatch.destroy();
    // The viewport unhooks itself from app.ticker, which Application.destroy tears down first.
    this.viewport.destroy({ children: true });
    this.app.destroy({ removeView: true }, { children: true });
  }

  // ---- layout and camera ---------------------------------------------------

  private buildLayout(): void {
    const { summary, view } = this.state;
    const tokens = summary.tokens.length;
    if (view === "units") {
      this.widths = componentWidths(
        summary.model.components,
        this.kind,
        summary.manifest.model.num_layers,
      );
      this.missingLayers = new Set();
      // A layer with no component still gets a (hatched) slot of the most common size.
      const known = this.widths.filter((w): w is number => w !== null);
      const fallback = known.length
        ? Math.max(...known)
        : summary.manifest.model.intermediate_size;
      const L = unitsLayout(this.widths.map((w) => w ?? fallback));
      this.layout = L;
      this.fades.forEach((f) => f.destroy());
      this.layerSprites = Array.from({ length: L.layers }, (_, l) => {
        const s = new Sprite();
        const r = layerRect(L, l);
        s.position.set(r.x, r.y);
        s.visible = false;
        return s;
      });
      this.fades = this.layerSprites.map((s) => {
        const f = new Crossfade(s);
        this.tiles.addChild(f.back, s);
        return f;
      });
      this.shown = Array.from({ length: L.layers }, () => null);
      this.shownPos = Array.from({ length: L.layers }, () => null);
      this.miniPos = Array.from({ length: L.layers }, () => null);
      const groups = new Map<number, Rect[]>();
      for (let l = 0; l < L.layers; l++) groups.set(l, layerDataRects(L, l));
      this.hatch.setRegions(groups);
      this.minimap.setWorld(
        { w: L.worldWidth, h: L.worldHeight },
        Array.from({ length: L.layers }, (_, l) => layerRect(L, l)),
      );
      this.miniShown = Array.from({ length: L.layers }, () => null);
      this.labels.setLayers(L.layers);
    } else {
      const layers = this.overviewLayers().length;
      const L = overviewLayout(layers, tokens);
      this.layout = L;
      this.fades.forEach((f) => f.destroy());
      this.fades = [];
      this.layerSprites = [];
      this.shown = [null];
      this.shownPos = [null];
      // One hatch group per run of unrecorded positions (normally just the last token).
      const groups = new Map<number, Rect[]>();
      let p = 0;
      while (p < tokens) {
        if (summary.tokens[p]?.recorded) {
          p++;
          continue;
        }
        const start = p;
        while (p < tokens && !summary.tokens[p]?.recorded) p++;
        groups.set(start, [{ x: start, y: 0, w: p - start, h: layers }]);
      }
      this.hatch.setRegions(groups);
      this.hatch.showAll(true);
      this.minimap.setWorld({ w: L.worldWidth, h: L.worldHeight }, [
        { x: 0, y: 0, w: L.worldWidth, h: L.worldHeight },
      ]);
      this.miniShown = [null];
      this.labels.setLayers(layers);
    }
    this.overviewFade.snap();
    this.overviewSprite.visible = false;
    this.viewport.resize(
      this.app.screen.width,
      this.app.screen.height,
      this.layout.worldWidth,
      this.layout.worldHeight,
    );
    this.layoutMinimap();
  }

  private overviewLayers(): number[] {
    const k = this.state.summary.stats.kinds[this.kind];
    return k ? k.layers.map((l) => l.layer).sort((a, b) => a - b) : [];
  }

  /** Whether `layer` has data for the current kind (independent of the token). */
  private layerAvailable(layer: number): boolean {
    const k = this.state.summary.stats.kinds[this.kind];
    return (
      this.widths[layer] != null &&
      !this.missingLayers.has(layer) &&
      !!k?.layers.some((l) => l.layer === layer)
    );
  }

  private fitCamera(): SavedCamera {
    const L = this.layout;
    const screen = { w: this.app.screen.width, h: this.app.screen.height };
    const cam = fitCamera(
      { w: L.worldWidth, h: L.worldHeight },
      screen,
      insetMargins(MARGINS[L.view], this.state.insets),
    );
    return {
      scale: cam.scale,
      cx: (screen.w / 2 - cam.x) / cam.scale,
      cy: (screen.h / 2 - cam.y) / cam.scale,
    };
  }

  private scaleBounds(): { min: number; max: number } {
    const fit = this.fitCamera().scale;
    return { min: fit / 4, max: Math.max(MAX_CELL_PX, fit * 2) };
  }

  private saveCamera(view: AtlasView): void {
    const vp = this.viewport;
    this.cameras[view] = {
      scale: vp.scale.x,
      cx: vp.center.x,
      cy: vp.center.y,
    };
  }

  private restoreCamera(): void {
    const bounds = this.scaleBounds();
    this.viewport.clampZoom({ minScale: bounds.min, maxScale: bounds.max });
    const saved = this.cameras[this.state.view];
    if (saved) this.moveCamera(saved, false);
    else this.fitNow(false);
  }

  private fitNow(animate: boolean): void {
    const cam = this.fitCamera();
    this.moveCamera(cam, animate);
    this.fitted = cam;
  }

  private moveCamera(cam: SavedCamera, animate: boolean): void {
    this.fitted = null;
    const { min, max } = this.scaleBounds();
    const scale = Math.min(Math.max(cam.scale, min), max);
    const vp = this.viewport;
    vp.plugins.remove("animate");
    if (!animate || prefersReducedMotion()) {
      vp.setZoom(scale, false);
      vp.moveCenter(cam.cx, cam.cy);
    } else {
      vp.animate({
        time: CAMERA_MS,
        position: { x: cam.cx, y: cam.cy },
        scale,
        ease: "easeInOutSine",
        removeOnInterrupt: true,
      });
    }
    this.wake();
  }

  /**
   * Pause or resume. While inactive nothing renders and no requests are issued; all state is
   * kept. Activating re-measures the host (it may have been resized while hidden) and wakes.
   */
  setActive(active: boolean): void {
    if (this.dead || active === this.active) return;
    this.active = active;
    if (active) {
      // The host may have been resized (or measured at 0x0) while hidden: a camera still at
      // its fitted pose must follow the new size, so refit it after measuring.
      const unmoved = cameraUnmoved(
        {
          scale: this.viewport.scale.x,
          cx: this.viewport.center.x,
          cy: this.viewport.center.y,
        },
        this.fitted,
      );
      this.resize();
      if (unmoved) this.fitNow(false);
      this.wake();
    } else {
      this.app.ticker.stop();
    }
  }

  private resize(): void {
    if (this.dead || !this.active) return;
    const w = Math.max(1, this.host.clientWidth);
    const h = Math.max(1, this.host.clientHeight);
    if (w === this.app.screen.width && h === this.app.screen.height) return;
    const centre = this.viewport.center;
    this.app.renderer.resize(w, h);
    this.viewport.resize(w, h, this.layout.worldWidth, this.layout.worldHeight);
    const bounds = this.scaleBounds();
    this.viewport.clampZoom({ minScale: bounds.min, maxScale: bounds.max });
    this.viewport.moveCenter(centre);
    this.layoutMinimap();
    // The cells moved under a pointer that did not: re-pick what it is over.
    if (this.lastPointer) this.updateHover();
    this.wake();
  }

  private layoutMinimap(): void {
    const { w, h } = this.minimap.size;
    this.minimap.container.position.set(
      this.app.screen.width - w - 8,
      this.app.screen.height - h - 8,
    );
  }

  // ---- render loop ---------------------------------------------------------

  private wake(): void {
    if (this.dead) return;
    this.needsRender = true;
    this.idleFrames = 0;
    if (!this.active) return;
    if (!this.app.ticker.started) this.app.ticker.start();
  }

  /** Whether a fade or tween is running, so the loop must keep rendering. */
  private animating(): boolean {
    return (
      this.viewFadeStart !== null ||
      this.selectionTween ||
      this.overviewFade.active ||
      this.fades.some((f) => f.active)
    );
  }

  /** Runs after the viewport's own update and before the render each frame. */
  private readonly tick = (): void => {
    if (this.dead) return;
    if (this.viewport.dirty || this.needsRender || this.animating()) {
      this.viewport.dirty = false;
      this.needsRender = false;
      this.idleFrames = 0;
      this.sync();
    } else if (++this.idleFrames > 2 && !this.viewport.plugins.get("animate")) {
      this.app.ticker.stop();
    }
  };

  /** Bring the scene in line with the state and camera. Cheap; runs on every changed frame. */
  private sync(): void {
    const vp = this.viewport;
    const scale = vp.scale.x;
    const now = performance.now();
    const reduced = prefersReducedMotion();
    this.hatch.setScale(scale);
    if (this.viewFadeStart !== null) {
      const t = now - this.viewFadeStart;
      this.tiles.alpha = fadeAlpha(t, VIEW_FADE_MS);
      if (t >= VIEW_FADE_MS) this.viewFadeStart = null;
    }
    if (this.layout.view === "units")
      this.syncUnits(this.layout, scale, now, reduced);
    else this.syncOverview(this.layout, now, reduced);
    this.minimap.setView(this.visibleWorld());
    // Backing sprites borrow their textures, so those keys stay pinned while they show.
    this.cache.pin(
      [
        ...this.shown,
        ...this.miniShown,
        this.overviewFade.backKey,
        ...this.fades.map((f) => f.backKey),
      ].filter((k): k is string => !!k),
    );
    this.syncSelection(now, reduced);
    this.updateHover();
  }

  private visibleWorld(): Rect {
    const b = this.viewport.getVisibleBounds();
    return { x: b.x, y: b.y, w: b.width, h: b.height };
  }

  private unitKey(layer: number, level: number): string {
    const s = this.state;
    return [
      "u",
      this.kind,
      layer,
      s.position,
      level,
      s.transform,
      s.palette,
      s.scaleMode,
    ].join("|");
  }

  private positionRecorded(): boolean {
    return this.state.summary.tokens[this.state.position]?.recorded === true;
  }

  private syncUnits(
    L: UnitsLayout,
    scale: number,
    now: number,
    reduced: boolean,
  ): void {
    this.level = chooseLevel(scale, this.level);
    const vis = this.visibleWorld();
    const position = this.state.position;
    const recordedPos = this.positionRecorded();
    const miniLevel = idealLevel(this.minimap.cellPx);
    const markers: Rect[] = [];

    for (let l = 0; l < L.layers; l++) {
      const sprite = this.layerSprites[l]!;
      const fade = this.fades[l]!;
      fade.step(now);
      // The hatch follows the token and the layer at once, never a tile still in flight.
      const available = recordedPos && this.layerAvailable(l);
      this.hatch.show(l, !available);
      // Never show another token's data: hide it until this token's tile arrives. The old
      // texture may stay under it as a cross-fade, but only for the fade's 120 ms.
      if (!available || this.shownPos[l] !== position) {
        if (!available) fade.snap();
        else if (sprite.visible)
          fade.change(
            now,
            this.shown[l] ?? null,
            reduced,
            this.shownPos[l] ?? null,
          );
        sprite.visible = false;
        this.shown[l] = null;
        this.shownPos[l] = null;
      }
      if (!available || this.miniPos[l] !== position) {
        this.minimap.setTexture(l, null, layerRect(L, l));
        this.miniShown[l] = null;
        this.miniPos[l] = null;
      }
      if (!available) continue;

      const top = layerTop(L, l);
      const inView = top + L.layerRows[l]! >= vis.y && top <= vis.y + vis.h;
      if (inView) {
        const tt = this.ensureUnitTile(l, this.level);
        if (tt && this.noteRecorded(l, tt)) {
          const key = this.unitKey(l, this.level);
          // Same token, new texture (LOD level, transform or palette): cross-fade it too.
          if (sprite.visible && this.shown[l] !== key)
            fade.change(
              now,
              this.shown[l] ?? null,
              reduced,
              this.shownPos[l] ?? null,
            );
          const g = tileGeometry(L, l, this.level, tt.width, tt.height);
          sprite.texture = tt.texture;
          sprite.position.set(g.rect.x, g.rect.y);
          sprite.width = g.rect.w;
          sprite.height = g.rect.h;
          sprite.visible = true;
          sprite.alpha = fade.alpha(now);
          this.shown[l] = key;
          this.shownPos[l] = position;
          if (this.level === 0 && scale >= MARKER_PX)
            this.collectMarkers(L, l, tt, vis, markers);
        }
      }
      const mini = this.ensureUnitTile(l, miniLevel);
      if (mini && this.noteRecorded(l, mini)) {
        this.minimap.setTexture(l, mini.texture, layerRect(L, l));
        this.miniShown[l] = this.unitKey(l, miniLevel);
        this.miniPos[l] = position;
      }
    }
    this.outlines.setMarkers(markers);
    this.outlines.setCursor(null);
    const minRows = Math.min(...L.layerRows);
    this.labels.layout(
      this.viewport.toScreen(L.gutter, 0).x - LABEL_GAP_PX,
      (l) =>
        this.viewport.toScreen(0, layerTop(L, l) + (L.layerRows[l] ?? 1) / 2).y,
      (minRows + L.gap) * scale,
      this.app.screen.height,
    );
  }

  /**
   * A tile with `recorded: false` at a recorded token means the layer has no chunk: remember
   * that (so hatch and hover say "Not recorded" from now on) and report false.
   */
  private noteRecorded(layer: number, tt: TileTexture): boolean {
    if (tt.recorded) return true;
    if (!this.missingLayers.has(layer)) {
      this.missingLayers.add(layer);
      this.needsRender = true;
    }
    return false;
  }

  private collectMarkers(
    L: UnitsLayout,
    layer: number,
    tt: TileTexture,
    vis: Rect,
    out: Rect[],
  ): void {
    for (const unit of tt.nonFinite) {
      if (out.length >= MARKER_CAP) return;
      const r = unitRect(L, layer, unit);
      if (
        r.x + 1 >= vis.x &&
        r.x <= vis.x + vis.w &&
        r.y + 1 >= vis.y &&
        r.y <= vis.y + vis.h
      )
        out.push(r);
    }
  }

  private syncOverview(L: OverviewLayout, now: number, reduced: boolean): void {
    const fade = this.overviewFade;
    fade.step(now);
    const key = `ov|${this.kind}|${this.state.dimTemplates}`;
    const tt = this.ensureTile(key, (signal) =>
      this.state.provider
        .getOverviewTile(
          { kind: this.kind, dim: this.state.dimTemplates },
          signal,
        )
        .then((t) => ({ ...t, recorded: true })),
    );
    if (tt) {
      const s = this.overviewSprite;
      if (s.visible && this.shown[0] !== key)
        fade.change(now, this.shown[0] ?? null, reduced);
      s.texture = tt.texture;
      s.position.set(0, 0);
      s.width = L.worldWidth;
      s.height = L.worldHeight;
      s.visible = true;
      s.alpha = fade.alpha(now);
      this.shown[0] = key;
      this.minimap.setTexture(0, tt.texture, {
        x: 0,
        y: 0,
        w: L.worldWidth,
        h: L.worldHeight,
      });
      this.miniShown[0] = key;
    }
    this.outlines.setMarkers([]);
    const p = this.state.position;
    this.outlines.setCursor(
      p >= 0 && p < L.positions ? { x: p, y: 0, w: 1, h: L.layers } : null,
    );
    const scale = this.viewport.scale.x;
    this.labels.layout(
      this.viewport.toScreen(0, 0).x - LABEL_GAP_PX,
      (row) => this.viewport.toScreen(0, row + 0.5).y,
      scale,
      this.app.screen.height,
    );
  }

  private ensureUnitTile(layer: number, level: number): TileTexture | null {
    const s = this.state;
    const L = this.layout;
    return this.ensureTile(this.unitKey(layer, level), async (signal) => {
      const tile = await s.provider.getUnitTile(
        {
          kind: this.kind,
          layer,
          position: s.position,
          level,
          transform: s.transform,
          palette: s.palette,
          scaleMode: s.scaleMode,
        },
        signal,
      );
      if (L.view !== "units") return tile;
      const { frame } = tileGeometry(L, layer, level, tile.width, tile.height);
      return { ...tile, frame };
    });
  }

  /** The cached texture for `key`, or null after starting a request for it. */
  private ensureTile(
    key: string,
    fetch: (signal: AbortSignal) => Promise<FramedTile>,
  ): TileTexture | null {
    const hit = this.cache.get(key);
    if (hit) return hit;
    if (this.pending.has(key)) return null;
    this.pending.add(key);
    const ctrl = this.requests;
    fetch(ctrl.signal).then(
      (tile) => {
        if (ctrl.signal.aborted || this.dead) return;
        this.pending.delete(key);
        if (!this.cache.has(key)) this.cache.put(key, tile);
        this.wake();
      },
      (err: unknown) => {
        if (ctrl.signal.aborted || this.dead) return;
        this.pending.delete(key);
        if (err instanceof DOMException && err.name === "AbortError") return;
        this.cb.onError(err);
      },
    );
    return null;
  }

  // ---- picking, hover and selection ----------------------------------------

  private pick(wx: number, wy: number): HoverCell | null {
    const L = this.layout;
    if (L.view === "units")
      return hoverUnit(
        L,
        wx,
        wy,
        this.positionRecorded(),
        (l) => this.layerAvailable(l),
        this.level,
      );
    const tokens = this.state.summary.tokens;
    return hoverPosition(
      L,
      wx,
      wy,
      this.overviewLayers(),
      (p) => tokens[p]?.recorded === true,
    );
  }

  private cellRect(cell: Cell): Rect | null {
    const L = this.layout;
    if (L.view === "units") {
      if (!("unit" in cell)) return null;
      if (cell.layer < 0 || cell.layer >= L.layers) return null;
      if (cell.unit < 0 || cell.unit >= (L.widths[cell.layer] ?? 0))
        return null;
      return unitRect(L, cell.layer, cell.unit);
    }
    if (!("position" in cell)) return null;
    const row = this.overviewLayers().indexOf(cell.layer);
    if (row < 0 || cell.position < 0 || cell.position >= L.positions)
      return null;
    return positionRect(L, row, cell.position);
  }

  private updateHover(): void {
    let cell: HoverCell | null = null;
    if (this.lastPointer) {
      const w = this.viewport.toWorld(this.lastPointer);
      cell = this.pick(w.x, w.y);
    }
    this.outlines.setHover(cell ? this.cellRect(cell) : null);
    if (!sameCell(cell, this.hover)) {
      this.hover = cell;
      this.cb.onHover(cell);
      this.needsRender = true;
    }
  }

  private syncSelection(now: number, reduced: boolean): void {
    const sel = this.state.selection;
    // The outline lives in world space, so the tween runs there; a new layout snaps it.
    const sameLayout = this.selectionLayout === this.layoutKey;
    this.selectionLayout = this.layoutKey;
    this.selectionTween = this.outlines.setSelection(
      sel ? this.cellRect(sel) : null,
      now,
      sameLayout && !reduced,
    );
  }

  // ---- debug hook ----------------------------------------------------------

  private debugLayout(): DebugLayout {
    // A host resize may still be waiting for its ResizeObserver callback;
    // apply it now so the reported geometry matches what the next frame draws.
    this.resize();
    const L = this.layout;
    const vp = this.viewport;
    const r = this.app.canvas.getBoundingClientRect();
    const o = vp.toScreen(0, 0);
    return {
      view: L.view,
      scale: vp.scale.x,
      offsetX: o.x,
      offsetY: o.y,
      canvas: { left: r.left, top: r.top, width: r.width, height: r.height },
      layers: L.layers,
      width: L.view === "units" ? (L.widths[0] ?? 0) : L.positions,
      widths: L.view === "units" ? L.widths : [],
      tops: L.view === "units" ? L.tops : [],
      cols: L.view === "units" ? L.cols : L.positions,
      rows: L.view === "units" ? (L.layerRows[0] ?? 0) : L.layers,
      gutter: L.view === "units" ? L.gutter : 0,
      gap: L.view === "units" ? L.gap : 0,
      level: L.view === "units" ? this.level : 0,
      ticking: this.app.ticker.started,
      shownPositions: this.layerSprites.length
        ? this.layerSprites.map((s, l) =>
            s.visible ? (this.shownPos[l] ?? null) : null,
          )
        : [null],
      backPositions: this.layerSprites.length
        ? this.fades.map((f) => (f.back.visible ? f.backPos : null))
        : [null],
    };
  }

  private cellToClient(c: DebugCell): { x: number; y: number } | null {
    const cell: Cell | null =
      c.unit !== undefined
        ? { layer: c.layer, unit: c.unit }
        : c.position !== undefined
          ? { layer: c.layer, position: c.position }
          : null;
    const rect = cell ? this.cellRect(cell) : null;
    if (!rect) return null;
    // As in debugLayout: never answer for a canvas size that is about to change.
    this.resize();
    const p = this.viewport.toScreen(rect.x + rect.w / 2, rect.y + rect.h / 2);
    const r = this.app.canvas.getBoundingClientRect();
    return { x: r.left + p.x, y: r.top + p.y };
  }
}

function stripFlags(c: HoverCell): Cell {
  return "unit" in c
    ? { layer: c.layer, unit: c.unit }
    : { layer: c.layer, position: c.position };
}

function sameCell(a: HoverCell | null, b: HoverCell | null): boolean {
  if (a === null || b === null) return a === b;
  return (
    a.layer === b.layer &&
    ("unit" in a ? a.unit : -1) === ("unit" in b ? b.unit : -1) &&
    ("position" in a ? a.position : -1) ===
      ("position" in b ? b.position : -1) &&
    !!a.notRecorded === !!b.notRecorded &&
    a.pooled === b.pooled
  );
}
