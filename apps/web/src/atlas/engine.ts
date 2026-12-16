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

interface SavedCamera {
  scale: number;
  cx: number;
  cy: number;
}

const reducedMotion = (): boolean =>
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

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
  private readonly resizeObserver: ResizeObserver;
  private readonly unregisterDebug: () => void;
  private readonly removeDomListeners: () => void;

  static async create(
    host: HTMLElement,
    state: AtlasState,
    cb: AtlasCallbacks,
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
    return new AtlasEngine(host, app, state, cb);
  }

  private constructor(
    private readonly host: HTMLElement,
    private readonly app: Application,
    private state: AtlasState,
    private readonly cb: AtlasCallbacks,
  ) {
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
    this.tiles.addChild(this.overviewSprite);
    this.minimap = new Minimap((wx, wy) => {
      this.viewport.moveCenter(wx, wy);
      this.wake();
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
      this.layerSprites.forEach((s) => s.destroy());
      this.layerSprites = Array.from({ length: L.layers }, (_, l) => {
        const s = new Sprite();
        const r = layerRect(L, l);
        s.position.set(r.x, r.y);
        s.visible = false;
        this.tiles.addChild(s);
        return s;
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
      this.layerSprites.forEach((s) => s.destroy());
      this.layerSprites = [];
      this.shown = [null];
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
    if (!animate || reducedMotion()) {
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

  private resize(): void {
    if (this.dead) return;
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
    if (!this.app.ticker.started) this.app.ticker.start();
  }

  /** Runs after the viewport's own update and before the render each frame. */
  private readonly tick = (): void => {
    if (this.dead) return;
    if (this.viewport.dirty || this.needsRender) {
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
    this.hatch.setScale(scale);
    if (this.layout.view === "units") this.syncUnits(this.layout, scale);
    else this.syncOverview(this.layout);
    this.minimap.setView(this.visibleWorld());
    this.cache.pin(
      [...this.shown, ...this.miniShown].filter((k): k is string => !!k),
    );
    this.syncSelection();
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

  private syncUnits(L: UnitsLayout, scale: number): void {
    this.level = chooseLevel(scale, this.level);
    const vis = this.visibleWorld();
    const position = this.state.position;
    const recordedPos = this.positionRecorded();
    const miniLevel = idealLevel(this.minimap.cellPx);
    const markers: Rect[] = [];

    for (let l = 0; l < L.layers; l++) {
      const sprite = this.layerSprites[l]!;
      // The hatch follows the token and the layer at once, never a tile still in flight.
      const available = recordedPos && this.layerAvailable(l);
      this.hatch.show(l, !available);
      // Never show another token's data: hide it until this token's tile arrives.
      if (!available || this.shownPos[l] !== position) {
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
          const g = tileGeometry(L, l, this.level, tt.width, tt.height);
          sprite.texture = tt.texture;
          sprite.position.set(g.rect.x, g.rect.y);
          sprite.width = g.rect.w;
          sprite.height = g.rect.h;
          sprite.visible = true;
          this.shown[l] = this.unitKey(l, this.level);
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

  private syncOverview(L: OverviewLayout): void {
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
      s.texture = tt.texture;
      s.position.set(0, 0);
      s.width = L.worldWidth;
      s.height = L.worldHeight;
      s.visible = true;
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

  private syncSelection(): void {
    const sel = this.state.selection;
    this.outlines.setSelection(sel ? this.cellRect(sel) : null);
  }

  // ---- debug hook ----------------------------------------------------------

  private debugLayout(): DebugLayout {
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
