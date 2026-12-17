import { createStore, type StoreApi } from "zustand/vanilla";
import { withViewTransition } from "../app/motion";
import type { CameraCommand, Cell, HoverCell } from "../atlas/AtlasCanvas";
import type { Transform } from "../atlas/colour";
import type { TraceSummary } from "../trace/provider";
import {
  MAP_MISMATCH_STATUS,
  matchMap,
  type NatlasMap,
} from "../brain/mapFile";
import { hasFastWebGL2 } from "./webgl";

export const NOTICE_KEY = "na.notice.v1";
export const SPEEDS = [1, 2, 4, 8] as const;
export type Metric = "abs" | "signed";
export type View = "brain" | "overview" | "units";
/** The views the Pixi atlas engine understands. */
export type AtlasViewName = "overview" | "units";

export interface WorkspaceState {
  tokenCount: number;
  view: View;
  /** Last non-brain view: what the Pixi engine shows while Brain is active. */
  atlasView: AtlasViewName;
  position: number;
  selection: Cell | null;
  hover: HoverCell | null;
  transform: Transform;
  metric: Metric;
  scaleMode: "layer" | "shared";
  dimTemplates: boolean;
  playing: boolean;
  speed: number;
  noticeDismissed: boolean;
  leftOpen: boolean;
  rightOpen: boolean;
  camera: CameraCommand | null;
  /** The map that applies to this recording, or null (blocks are shown). */
  map: NatlasMap | null;
  /** What to tell the user about the last map: loaded, refused, or unreadable. */
  mapStatus: string | null;

  setPosition(p: number): void;
  step(delta: 1 | -1): void;
  /** Playback tick: advances one token, or stops at the last one. */
  tick(): void;
  togglePlay(): void;
  setSpeed(s: number): void;
  select(c: Cell | null): void;
  clearSelection(): void;
  setHover(c: HoverCell | null): void;
  setTransform(t: Transform): void;
  setMetric(m: Metric): void;
  toggleCompareLayers(): void;
  toggleDimTemplates(): void;
  setView(v: View): void;
  toggleView(): void;
  dismissNotice(): void;
  toggleLeft(): void;
  toggleRight(): void;
  /** Applies a map if it matches this recording; otherwise keeps no map and says why. */
  setMap(map: NatlasMap | null): void;
  setMapStatus(status: string | null): void;
  camCommand(type: CameraCommand["type"], target?: Cell): void;
}

export type WorkspaceStore = StoreApi<WorkspaceState>;

function noticeSeen(): boolean {
  try {
    return window.localStorage.getItem(NOTICE_KEY) !== null;
  } catch {
    return false;
  }
}

export function createWorkspaceStore(summary: TraceSummary): WorkspaceStore {
  const n = summary.tokens.length;
  const clamp = (p: number) => Math.max(0, Math.min(n - 1, Math.round(p)));
  const firstGenerated = summary.tokens.findIndex(
    (t) => t.phase === "generated",
  );
  return createStore<WorkspaceState>()((set, get) => {
    let requested: View = hasFastWebGL2() ? "brain" : "overview";
    const postCamera = (type: CameraCommand["type"], target?: Cell) =>
      set({
        camera: {
          type,
          ...(target && { target }),
          nonce: (get().camera?.nonce ?? 0) + 1,
        },
      });
    const applyView = (v: View) =>
      set({
        view: v,
        atlasView: v === "brain" ? get().atlasView : v,
        hover: null,
      });
    return {
      tokenCount: n,
      // First open: the brain with hardware WebGL2, else the layer x token overview.
      view: requested,
      atlasView: "overview",
      position: clamp(firstGenerated < 0 ? 0 : firstGenerated),
      selection: {
        layer: 0,
        position: clamp(firstGenerated < 0 ? 0 : firstGenerated),
      },
      hover: null,
      transform: "symlog",
      metric: "abs",
      scaleMode: "layer",
      dimTemplates: true,
      playing: false,
      speed: 4,
      noticeDismissed: noticeSeen(),
      leftOpen: true,
      rightOpen: true,
      camera: null,
      map: null,
      mapStatus: null,

      setPosition: (p) => set({ position: clamp(p) }),
      step: (d) => {
        const next = clamp(get().position + d);
        set({ position: next, ...(next >= n - 1 && { playing: false }) });
      },
      tick: () => {
        const { position } = get();
        if (position >= n - 1) set({ playing: false });
        else {
          const next = position + 1;
          set({ position: next, ...(next >= n - 1 && { playing: false }) });
        }
      },
      togglePlay: () => {
        const { playing, position } = get();
        if (playing) set({ playing: false });
        else if (position < n - 1) set({ playing: true });
        else if (n > 1) set({ position: 0, playing: true });
      },
      setSpeed: (s) => set({ speed: s }),
      select: (c) => set({ selection: c }),
      clearSelection: () => set({ selection: null }),
      setHover: (c) => set({ hover: c }),
      setTransform: (t) => set({ transform: t }),
      setMetric: (m) => set({ metric: m }),
      toggleCompareLayers: () =>
        set({ scaleMode: get().scaleMode === "layer" ? "shared" : "layer" }),
      toggleDimTemplates: () => set({ dimTemplates: !get().dimTemplates }),
      // Requests are recorded at once and applied by the (possibly deferred) transition callback,
      // which always applies the latest request, so the last key pressed wins.
      setView: (v) => {
        requested = v;
        withViewTransition(() => {
          const from = get().view;
          applyView(requested);
          // Brain to Neurons: bring the selected neuron into view, in the same transition.
          const sel = get().selection;
          if (from === "brain" && requested === "units" && sel && "unit" in sel)
            postCamera("focus", sel);
        });
      },
      toggleView: () => {
        requested = requested === "overview" ? "units" : "overview";
        withViewTransition(() => applyView(requested));
      },
      dismissNotice: () => {
        try {
          window.localStorage.setItem(NOTICE_KEY, "1");
        } catch {
          /* storage unavailable: the notice just reappears next visit */
        }
        withViewTransition(() => set({ noticeDismissed: true }));
      },
      toggleLeft: () =>
        withViewTransition(() => set({ leftOpen: !get().leftOpen })),
      toggleRight: () =>
        withViewTransition(() => set({ rightOpen: !get().rightOpen })),
      setMap: (map) => {
        if (!map) {
          set({ map: null, mapStatus: null });
          return;
        }
        const kind = summary.coverage.kinds.includes("mlp.intermediate")
          ? "mlp.intermediate"
          : (summary.coverage.kinds[0] ?? "mlp.intermediate");
        if (matchMap(map, summary, kind).ok)
          set({ map, mapStatus: `Map loaded: ${map.parts.length} parts.` });
        else set({ map: null, mapStatus: MAP_MISMATCH_STATUS });
      },
      setMapStatus: (mapStatus) => set({ mapStatus }),
      camCommand: (type, target) => {
        const post = () => postCamera(type, target);
        if (type === "focus" && get().view === "brain") {
          // Block focus lives in the grids: switch there, then focus once the engine is active.
          requested = "units";
          withViewTransition(() => {
            applyView(requested);
            post();
          });
        } else post();
      },
    };
  });
}
