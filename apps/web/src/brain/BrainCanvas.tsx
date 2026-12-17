/**
 * The brain view: a rotatable point cloud of every neuron of one tensor kind.
 *
 * Owns the canvas, the WebGL2 renderer, the orbit camera and the
 * BrainController. Nothing is built until the view is first shown. The
 * render loop runs only while the view is active and something moves (a
 * camera or layout ease, idle auto-rotation, input); otherwise it idles and
 * draws once per change.
 */
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { CameraCommand, Cell, HoverCell } from "../atlas/AtlasCanvas";
import type { Palette, Transform } from "../atlas/colour";
import { registerBrainDebug } from "../app/debug";
import { prefersReducedMotion } from "../app/reducedMotion";
import type { TraceProvider, TraceSummary } from "../trace/provider";
import { blockName } from "../workspace/format";
import {
  defaultCamera,
  fit,
  focusOn,
  NEAR,
  orbit,
  viewProj,
  zoom,
  type OrbitCamera,
} from "./camera";
import { BrainController, type LayoutProgress } from "./controller";
import {
  LABEL_BOX,
  PART_LABEL_BOX,
  placeLabels,
  tipCorner,
  type LabelBoxSize,
  type ScreenRect,
  type TipCorner,
} from "./labels";
import type { NatlasMap } from "./mapFile";
import { partLabel, partTooltipLines, topMembers } from "./parts";
import { PartsActive } from "./PartsActive";
import { nearest, projectAll } from "./pick";
import { BrainRenderer } from "./renderer";
import "./brain.css";

export const WEBGL2_MESSAGE = "Brain view needs WebGL2.";
export const TOO_MANY_MESSAGE = "Too many neurons for the Brain view.";
export const CONTEXT_LOST_MESSAGE =
  "Brain view lost its graphics context. Click to reload.";

type Failure = "webgl2" | "tooMany" | "lost";

const ROTATE_RAD_PER_S = 0.05;
const ROTATE_IDLE_MS = 3000;
const CAMERA_EASE_MS = 180;
const ZOOM_STEP = 1.25;
const ORBIT_RAD_PER_PX = 0.006;
const DRAG_PX = 4;
const PICK_PX = 8;

export interface BrainCanvasProps {
  provider: TraceProvider;
  summary: TraceSummary;
  kind: string;
  /** False while hidden: nothing renders, and nothing is built until first shown. */
  active: boolean;
  position: number;
  transform: Transform;
  palette: Palette;
  scaleMode: "layer" | "shared";
  dimTemplates: boolean;
  selection: Cell | null;
  cameraCommand: CameraCommand | null;
  onHover(cell: HoverCell | null): void;
  onSelect(cell: Cell): void;
  /** Open the Neurons view focused on a neuron (double-click a point). */
  onOpenNeuron(cell: { layer: number; unit: number }): void;
  /** Open the Neurons view at a layer (click a block label). */
  onOpenLayer(layer: number): void;
  /** WebGL2 is missing or was lost: the caller switches to another view. */
  onUnavailable(): void;
  /** The neuron map that applies to this recording; parts replace blocks as regions. */
  map?: NatlasMap | null;
  /** "Show block" with a map: groups become blocks and this block is highlighted. */
  showBlock?: number | null;
  /** The part picked to highlight (from the Part select or the panel), or null. */
  pinnedPart?: number | null;
  /** Asks the owner to pin a part (null to unpin). */
  onPinPart?(part: number | null): void;
}

/** Most confident members listed for a clicked part label. */
const MEMBERS = 20;

interface CameraAnim {
  from: OrbitCamera;
  to: OrbitCamera;
  start: number | null;
}

interface Engine {
  renderer: BrainRenderer;
  controller: BrainController;
  cam: OrbitCamera;
  camAnim: CameraAnim | null;
  width: number;
  height: number;
  screen: Float32Array;
  /** Clip w per point, from the same projection as `screen`. */
  depth: Float32Array;
  /** What `screen` was projected from; reproject when any differs. */
  projected: {
    cam: OrbitCamera | null;
    positions: Float32Array | null;
    w: number;
    h: number;
  };
  hovered: number;
  selected: number;
  /** Block whose label is hovered or focused, or null. */
  labelBand: number | null;
  /** Which source set the band most recently; it wins while it has one. */
  bandFrom: "label" | "point";
  /** Highlighted group: the most recent of label and hovered neuron; null for none. */
  band: number | null;
  pointer: { x: number; y: number } | null;
  pickPending: boolean;
  drag: { id: number; x: number; y: number; moved: boolean } | null;
  lastInput: number;
  lastFrame: number | null;
  rotating: boolean;
  raf: number;
  idleTimer: number;
  frameTimes: number[];
  destroyed: boolean;
  /** Eases (or, under reduced motion, jumps) the camera to a target. */
  moveCamera(to: OrbitCamera): void;
  /** The kind handed to the controller. */
  kind: string;
  /** Re-arms the idle auto-rotation timer. */
  scheduleIdle(): void;
  /** Sets the label's block (null to clear) and updates the band highlight. */
  setLabelBand(layer: number | null): void;
  /** Highlight shown when nothing is hovered: the "Show block" block or a picked part. */
  baseBand: number | null;
  setBaseBand(group: number | null): void;
  /** A world point's position in CSS px on the canvas, or null. */
  screenOf(
    p: readonly [number, number, number],
  ): { x: number; y: number } | null;
}

const lerpAngle = (a: number, b: number, t: number): number => {
  let d = (b - a) % (Math.PI * 2);
  if (d > Math.PI) d -= Math.PI * 2;
  if (d < -Math.PI) d += Math.PI * 2;
  return a + d * t;
};

const median = (xs: number[]): number | null => {
  if (xs.length === 0) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[s.length >> 1]!;
};

/** Projects one world point to CSS px within a w×h canvas; null if behind the near plane. */
function project(
  m: Float32Array,
  p: readonly [number, number, number],
  w: number,
  h: number,
): { x: number; y: number } | null {
  const [x, y, z] = p;
  const cw = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!;
  if (!(cw > NEAR)) return null;
  return {
    x: ((m[0]! * x + m[4]! * y + m[8]! * z + m[12]!) / cw + 1) * (w / 2),
    y: (1 - (m[1]! * x + m[5]! * y + m[9]! * z + m[13]!) / cw) * (h / 2),
  };
}

export function BrainCanvas(props: BrainCanvasProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelRefs = useRef<(HTMLButtonElement | null)[]>([]);
  // Bumped when a label element mounts, so newly mounted labels get placed.
  const labelMounts = useRef(0);
  const engineRef = useRef<Engine | null>(null);
  const propsRef = useRef(props);
  const wakeRef = useRef<() => void>(() => {});
  const [started, setStarted] = useState(props.active);
  const [failure, setFailure] = useState<Failure | null>(null);
  const failureRef = useRef(failure);
  failureRef.current = failure;
  const [epoch, setEpoch] = useState(0);
  const [progress, setProgress] = useState<LayoutProgress | null>(null);
  const [layers, setLayers] = useState<number[]>([]);
  /** Part ids with a patch (labels), or null when no map applies. */
  const [partIds, setPartIds] = useState<number[] | null>(null);
  const partLabelRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [hoverPart, setHoverPart] = useState<number | null>(null);
  /** The tooltip goes to the stage corner farthest from the hovered part's patch. */
  const [tipAt, setTipAt] = useState<TipCorner>("top-left");
  const [openPart, setOpenPart] = useState<number | null>(null);
  /** The parts layout the label/list state belongs to; a new one clears that state. */
  const shownLayout = useRef<unknown>(null);

  useLayoutEffect(() => {
    propsRef.current = props;
  });

  if (props.active && !started) setStarted(true);

  // Build once first shown; rebuild per recording.
  useEffect(() => {
    if (!started) return;
    const canvas = canvasRef.current;
    const host = hostRef.current;
    if (!canvas || !host) return;
    const stage: HTMLDivElement = host;
    let renderer: BrainRenderer;
    try {
      renderer = new BrainRenderer(canvas);
    } catch (e) {
      if ((e as Error).message !== "webgl2") console.error(e);
      setFailure("webgl2");
      if (propsRef.current.active) propsRef.current.onUnavailable();
      return;
    }
    const now = () => performance.now();
    const e: Engine = {
      renderer,
      controller: null as unknown as BrainController,
      cam: defaultCamera(),
      camAnim: null,
      width: 0,
      height: 0,
      screen: new Float32Array(0),
      depth: new Float32Array(0),
      projected: { cam: null, positions: null, w: 0, h: 0 },
      hovered: -1,
      selected: -1,
      labelBand: null,
      bandFrom: "point",
      band: null,
      pointer: null,
      pickPending: false,
      drag: null,
      lastInput: now(),
      lastFrame: null,
      rotating: false,
      raf: 0,
      idleTimer: 0,
      frameTimes: [],
      destroyed: false,
      moveCamera: () => {},
      scheduleIdle: () => {},
      setLabelBand: () => {},
      baseBand: null,
      setBaseBand: () => {},
      screenOf: () => null,
      kind: propsRef.current.kind,
    };
    const reduced = () => prefersReducedMotion();
    const p0 = propsRef.current;
    e.controller = new BrainController(p0.provider, p0.summary, renderer, {
      now,
      maxPoints: renderer.maxPoints,
      reducedMotion: reduced,
      onChange: () => {
        const pr = e.controller.layoutProgress();
        setProgress((old) =>
          old &&
          old.done === pr.done &&
          old.total === pr.total &&
          old.tooFew.length === pr.tooFew.length
            ? old
            : pr,
        );
        wake();
      },
    });
    engineRef.current = e;

    // ---- loop ----------------------------------------------------------------

    const canRotate = (t: number): boolean =>
      !reduced() &&
      !document.hidden &&
      e.drag === null &&
      e.camAnim === null &&
      // Rotating under a hovered neuron would leave its hover card stale,
      // and under a hovered or focused label would move its band away.
      e.hovered < 0 &&
      e.labelBand === null &&
      t - e.lastInput >= ROTATE_IDLE_MS;

    const scheduleIdle = () => {
      window.clearTimeout(e.idleTimer);
      if (reduced()) return;
      const wait = Math.max(0, e.lastInput + ROTATE_IDLE_MS - now());
      e.idleTimer = window.setTimeout(wake, wait + 16);
    };

    function wake(): void {
      if (e.destroyed || !propsRef.current.active || e.raf) return;
      e.raf = requestAnimationFrame(frame);
    }
    wakeRef.current = wake;

    const input = () => {
      e.lastInput = now();
      e.rotating = false;
      scheduleIdle();
    };

    function ensureProjection(): void {
      const pos = e.controller.positions;
      const pr = e.projected;
      if (
        pr.cam === e.cam &&
        pr.positions === pos &&
        pr.w === e.width &&
        pr.h === e.height
      )
        return;
      if (e.screen.length !== (pos.length / 3) * 2) {
        e.screen = new Float32Array((pos.length / 3) * 2);
        e.depth = new Float32Array(pos.length / 3);
      }
      projectAll(
        pos,
        viewProj(e.cam, e.width / Math.max(1, e.height)),
        e.width,
        e.height,
        e.screen,
        e.depth,
      );
      e.projected = { cam: e.cam, positions: pos, w: e.width, h: e.height };
    }

    const pickAt = (x: number, y: number): number => {
      if (e.width === 0 || e.height === 0) return -1;
      ensureProjection();
      return nearest(e.screen, x, y, PICK_PX, e.depth);
    };

    const hoverCell = (i: number): HoverCell | null => {
      const cell = e.controller.pointToCell(i);
      if (!cell) return null;
      const { summary, kind, position } = propsRef.current;
      const tokRecorded = summary.tokens[position]?.recorded === true;
      const layerRecorded = !!summary.stats.kinds[kind]?.layers.some(
        (l) => l.layer === cell.layer,
      );
      return tokRecorded && layerRecorded
        ? cell
        : { ...cell, notRecorded: true };
    };

    const syncBand = () => {
      const g = e.hovered >= 0 ? e.controller.groupOf(e.hovered) : -1;
      const pointBand = g >= 0 ? g : null;
      const band =
        (e.bandFrom === "label"
          ? (e.labelBand ?? pointBand)
          : (pointBand ?? e.labelBand)) ?? e.baseBand;
      if (band === e.band) return;
      e.band = band;
      renderer.setBand(band);
      wake();
    };
    e.setLabelBand = (layer) => {
      e.labelBand = layer;
      if (layer !== null) e.bandFrom = "label";
      else e.scheduleIdle();
      syncBand();
    };
    e.setBaseBand = (group) => {
      e.baseBand = group;
      syncBand();
    };
    e.screenOf = (p) =>
      e.width === 0
        ? null
        : project(
            viewProj(e.cam, e.width / Math.max(1, e.height)),
            p,
            e.width,
            e.height,
          );

    const setHovered = (i: number) => {
      if (i === e.hovered) return;
      e.hovered = i;
      if (i >= 0) e.bandFrom = "point";
      renderer.setHighlight(e.selected, e.hovered);
      syncBand();
      host.style.cursor = i >= 0 ? "pointer" : "";
      propsRef.current.onHover(i >= 0 ? hoverCell(i) : null);
    };

    // Labels only move when the camera, the size or the set of shown blocks changes;
    // skip the hull projection on frames where none of those did.
    let labelKey = "";
    let partsKey = 0;
    let lastParts: unknown = null;
    function updateLabels(m: Float32Array): void {
      const parts = e.controller.partsLayout;
      if (parts !== lastParts) {
        lastParts = parts;
        partsKey++;
      }
      const L = parts ? parts.anchors.length : e.controller.layers;
      let shown = "";
      for (let l = 0; l < L; l++)
        shown += (
          parts
            ? parts.anchors[l] !== null
            : e.controller.layerRange(l) !== null
        )
          ? "1"
          : "0";
      // Labels keep clear of the "Parts active now" panel.
      const avoid: ScreenRect[] = [];
      const panel = parts
        ? stage.querySelector<HTMLElement>(".brain-parts-active")
        : null;
      if (panel) {
        const hr = stage.getBoundingClientRect();
        const pr = panel.getBoundingClientRect();
        const pad = 4;
        avoid.push({
          x0: pr.left - hr.left - pad,
          y0: pr.top - hr.top - pad,
          x1: pr.right - hr.left + pad,
          y1: pr.bottom - hr.top + pad,
        });
      }
      const key = `${Array.prototype.join.call(m, ",")}|${e.width}x${e.height}|${shown}|${partsKey}|${labelMounts.current}|${avoid.map((r) => `${Math.round(r.x0)},${Math.round(r.y0)},${Math.round(r.x1)},${Math.round(r.y1)}`).join(";")}`;
      if (key === labelKey) return;
      labelKey = key;
      const placed = parts
        ? placeLabels(m, L, e.width, e.height, (i) => !!parts.anchors[i], {
            samples: (i) => [parts.anchors[i]!],
            box: PART_LABEL_BOX,
            avoid,
          })
        : placeLabels(
            m,
            L,
            e.width,
            e.height,
            (l) => e.controller.layerRange(l) !== null,
          );
      const refs = parts ? partLabelRefs.current : labelRefs.current;
      const box: LabelBoxSize = parts ? PART_LABEL_BOX : LABEL_BOX;
      for (let l = 0; l < L; l++) {
        const el = refs[l];
        if (!el) continue;
        const p = placed[l];
        if (!p) {
          el.style.visibility = "hidden";
          continue;
        }
        const g = box.gap;
        const [dx, dy] =
          p.side === "left"
            ? [`calc(-100% - ${g}px)`, "-50%"]
            : p.side === "right"
              ? [`${g}px`, "-50%"]
              : p.side === "top"
                ? ["-50%", `calc(-100% - ${g}px)`]
                : ["-50%", `${g}px`];
        el.style.visibility = "";
        el.style.transform = `translate(${Math.round(p.x)}px, ${Math.round(p.y)}px) translate(${dx}, ${dy})`;
      }
    }

    function frame(t: number): void {
      e.raf = 0;
      if (e.destroyed || !propsRef.current.active) return;
      const t0 = performance.now();
      const dt = e.lastFrame === null ? 0 : Math.min(100, t - e.lastFrame);
      e.lastFrame = t;

      let animating = false;
      if (e.camAnim) {
        const a = e.camAnim;
        a.start ??= t;
        const f = Math.min(1, (t - a.start) / CAMERA_EASE_MS);
        const k = 1 - (1 - f) ** 3;
        e.cam = {
          yaw: lerpAngle(a.from.yaw, a.to.yaw, k),
          pitch: a.from.pitch + (a.to.pitch - a.from.pitch) * k,
          distance: a.from.distance + (a.to.distance - a.from.distance) * k,
        };
        if (f >= 1) {
          e.cam = a.to;
          e.camAnim = null;
        } else animating = true;
      }
      e.rotating = canRotate(t);
      if (e.rotating && dt > 0) {
        e.cam = orbit(e.cam, (ROTATE_RAD_PER_S * dt) / 1000, 0);
        animating = true;
      }

      // Picks against target positions and this frame's camera; during a
      // layout ease or auto-rotation that can be a frame or a few px off,
      // which is acceptable for hover.
      if (e.pickPending && e.pointer && e.drag === null) {
        e.pickPending = false;
        setHovered(pickAt(e.pointer.x, e.pointer.y));
      }

      const sel = propsRef.current.selection;
      const selected =
        sel && "unit" in sel
          ? e.controller.cellToPoint(sel.layer, sel.unit)
          : -1;
      if (selected !== e.selected) {
        e.selected = selected;
        renderer.setHighlight(e.selected, e.hovered);
      }

      if (renderer.render(e.cam, t)) animating = true;
      updateLabels(viewProj(e.cam, e.width / Math.max(1, e.height)));

      e.frameTimes.push(performance.now() - t0);
      if (e.frameTimes.length > 120) e.frameTimes.shift();
      if (animating) wake();
      else e.lastFrame = null;
    }

    const moveCamera = (to: OrbitCamera) => {
      input();
      if (reduced()) {
        e.cam = to;
        e.camAnim = null;
      } else e.camAnim = { from: e.cam, to, start: null };
      wake();
    };
    e.moveCamera = moveCamera;
    e.scheduleIdle = scheduleIdle;

    // ---- input -----------------------------------------------------------------

    const local = (ev: { clientX: number; clientY: number }) => {
      const r = canvas.getBoundingClientRect();
      return { x: ev.clientX - r.left, y: ev.clientY - r.top };
    };

    const onPointerDown = (ev: PointerEvent) => {
      if (ev.button !== 0) return;
      input();
      e.camAnim = null;
      const p = local(ev);
      e.drag = { id: ev.pointerId, x: p.x, y: p.y, moved: false };
      canvas.setPointerCapture?.(ev.pointerId);
    };
    const onPointerMove = (ev: PointerEvent) => {
      const p = local(ev);
      e.pointer = p;
      input();
      const d = e.drag;
      if (d && d.id === ev.pointerId) {
        const dx = p.x - d.x;
        const dy = p.y - d.y;
        if (!d.moved && Math.hypot(dx, dy) < DRAG_PX) return;
        if (!d.moved) {
          d.moved = true;
          setHovered(-1);
        }
        e.cam = orbit(e.cam, -dx * ORBIT_RAD_PER_PX, dy * ORBIT_RAD_PER_PX);
        d.x = p.x;
        d.y = p.y;
        wake();
        return;
      }
      e.pickPending = true;
      wake();
    };
    const onPointerUp = (ev: PointerEvent) => {
      const d = e.drag;
      if (!d || d.id !== ev.pointerId) return;
      e.drag = null;
      canvas.releasePointerCapture?.(ev.pointerId);
      input();
      if (!d.moved) {
        const p = local(ev);
        const cell = e.controller.pointToCell(pickAt(p.x, p.y));
        if (cell) propsRef.current.onSelect(cell);
      }
      e.pickPending = true;
      wake();
    };
    const onPointerLeave = () => {
      e.pointer = null;
      e.pickPending = false;
      setHovered(-1);
      wake();
    };
    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      input();
      e.camAnim = null;
      const dy = ev.deltaMode === 1 ? ev.deltaY * 16 : ev.deltaY;
      e.cam = zoom(e.cam, Math.exp(Math.max(-1, Math.min(1, dy * 0.002))));
      e.pickPending = e.pointer !== null;
      wake();
    };
    const onDblClick = (ev: MouseEvent) => {
      const p = local(ev);
      const cell = e.controller.pointToCell(pickAt(p.x, p.y));
      if (cell) propsRef.current.onOpenNeuron(cell);
      else moveCamera(fit());
    };
    const onLost = (ev: Event) => {
      ev.preventDefault();
      setFailure("lost");
      // Only a visible Brain hands over to another view; a hidden one waits for a click.
      if (propsRef.current.active) propsRef.current.onUnavailable();
    };
    const onVisibility = () => {
      if (!document.hidden) {
        e.lastFrame = null;
        wake();
      }
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerUp);
    canvas.addEventListener("pointerleave", onPointerLeave);
    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("dblclick", onDblClick);
    canvas.addEventListener("webglcontextlost", onLost);
    document.addEventListener("visibilitychange", onVisibility);

    const resize = () => {
      const r = host.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) return;
      e.width = r.width;
      e.height = r.height;
      renderer.resize(r.width, r.height, window.devicePixelRatio || 1);
      wake();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(host);
    resize();

    const unregister = registerBrainDebug(() => {
      const pr = e.controller.layoutProgress();
      return {
        points: e.controller.points,
        laidOut: pr.done,
        layers: pr.total,
        hovered: e.hovered,
        selected: e.selected,
        band: e.band,
        colouredPosition: e.controller.colouredPosition,
        rotating: e.rotating,
        greyLayers: e.controller.greyLayers,
        clientOf: (layer, unit) => {
          const i = e.controller.cellToPoint(layer, unit);
          if (i < 0 || e.width === 0) return null;
          const pos = e.controller.positions;
          const m = viewProj(e.cam, e.width / Math.max(1, e.height));
          const q = project(
            m,
            [pos[i * 3]!, pos[i * 3 + 1]!, pos[i * 3 + 2]!],
            e.width,
            e.height,
          );
          if (!q || q.x < 0 || q.y < 0 || q.x > e.width || q.y > e.height)
            return null;
          const r = canvas.getBoundingClientRect();
          return { x: r.left + q.x, y: r.top + q.y };
        },
        layoutMs: e.controller.layoutMs(),
        stepMs: e.controller.stepMs,
        frameMs: median(e.frameTimes),
      };
    });

    // The map goes first, so a matching one never starts the block layout.
    e.controller.setMap(p0.map ?? null);
    e.controller.setKind(p0.kind);
    setLayers(Array.from({ length: e.controller.layers }, (_, l) => l));
    syncParts(e);
    if (e.controller.tooMany) {
      setFailure("tooMany");
      if (p0.active) p0.onUnavailable();
    } else setFailure(null);
    // A hidden Brain fetches nothing; showing it applies the current params.
    if (p0.active)
      e.controller.setColourParams({
        position: p0.position,
        transform: p0.transform,
        palette: p0.palette,
        scaleMode: p0.scaleMode,
        dimTemplates: p0.dimTemplates,
      });
    scheduleIdle();
    wake();

    return () => {
      e.destroyed = true;
      cancelAnimationFrame(e.raf);
      window.clearTimeout(e.idleTimer);
      ro.disconnect();
      unregister();
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("dblclick", onDblClick);
      canvas.removeEventListener("webglcontextlost", onLost);
      document.removeEventListener("visibilitychange", onVisibility);
      e.controller.destroy();
      renderer.destroy();
      if (engineRef.current === e) engineRef.current = null;
      wakeRef.current = () => {};
    };
  }, [started, epoch, props.provider, props.summary]);

  // Kind.
  useEffect(() => {
    const e = engineRef.current;
    if (!e || e.kind === props.kind) return;
    e.kind = props.kind;
    e.controller.setKind(props.kind, {
      recolour: propsRef.current.active,
    });
    setLayers(Array.from({ length: e.controller.layers }, (_, l) => l));
    syncParts(e);
    if (e.controller.tooMany) {
      setFailure("tooMany");
      if (propsRef.current.active) propsRef.current.onUnavailable();
    } else setFailure((f) => (f === "tooMany" ? null : f));
  }, [props.kind]);

  // Map: parts replace blocks as regions while it applies.
  const map = props.map ?? null;
  useEffect(() => {
    const e = engineRef.current;
    if (!e) return;
    e.controller.setMap(map);
    syncParts(e);
    wakeRef.current();
  }, [map, epoch, started]);

  // "Show block" (with a map) or a picked part: the highlight when nothing is hovered.
  const showBlock = props.showBlock ?? null;
  const partsOn = partIds !== null;
  // Ids are only read once checked against the parts on screen (a map swap can shrink them).
  const hasPart = (id: number | null): id is number =>
    id !== null && !!map && !!map.parts[id] && !!partIds?.includes(id);
  const pinnedIn = props.pinnedPart ?? null;
  const pinned = hasPart(pinnedIn) ? pinnedIn : null;
  const members = useMemo(
    () =>
      map && openPart !== null && map.parts[openPart]
        ? topMembers(map, openPart, MEMBERS)
        : [],
    [map, openPart],
  );
  useEffect(() => {
    const e = engineRef.current;
    if (!e) return;
    const blocks = partsOn && showBlock !== null;
    e.controller.setGroupMode(blocks ? "blocks" : "parts");
    e.setBaseBand(blocks ? showBlock : pinned);
    wakeRef.current();
  }, [showBlock, partsOn, pinned, epoch]);

  // Colours follow the token and colour settings.
  const { active, position, transform, palette, scaleMode, dimTemplates } =
    props;
  useEffect(() => {
    // Hidden: no colour requests at all; on showing, the current params apply.
    if (!active) return;
    engineRef.current?.controller.setColourParams({
      position,
      transform,
      palette,
      scaleMode,
      dimTemplates,
    });
  }, [active, position, transform, palette, scaleMode, dimTemplates]);

  // Selection ring.
  const selKey = props.selection ? JSON.stringify(props.selection) : "";
  useEffect(() => {
    wakeRef.current();
  }, [selKey]);

  // Activation: resume drawing (and restart the idle clock) when shown.
  useEffect(() => {
    // A failure found while hidden (too many neurons, no WebGL2) falls back once shown.
    const f = failureRef.current;
    if (props.active && (f === "tooMany" || f === "webgl2")) {
      propsRef.current.onUnavailable();
      return;
    }
    const e = engineRef.current;
    if (!e) return;
    if (props.active) {
      e.lastInput = performance.now();
      e.lastFrame = null;
      e.pickPending = e.pointer !== null;
      e.scheduleIdle();
      wakeRef.current();
    } else {
      cancelAnimationFrame(e.raf);
      e.raf = 0;
      window.clearTimeout(e.idleTimer);
      e.rotating = false;
      if (e.hovered >= 0) propsRef.current.onHover(null);
      e.hovered = -1;
      e.renderer.setHighlight(e.selected, -1);
      e.labelBand = null;
      e.band = null;
      e.renderer.setBand(null);
    }
  }, [props.active]);

  // Camera commands, only while shown.
  const nonce = props.cameraCommand?.nonce;
  useEffect(() => {
    const cmd = propsRef.current.cameraCommand;
    const e = engineRef.current;
    if (!cmd || !e || !propsRef.current.active) return;
    switch (cmd.type) {
      case "fit":
        e.moveCamera(fit());
        break;
      case "zoomIn":
        e.moveCamera(zoom(e.camAnim?.to ?? e.cam, 1 / ZOOM_STEP));
        break;
      case "zoomOut":
        e.moveCamera(zoom(e.camAnim?.to ?? e.cam, ZOOM_STEP));
        break;
      case "focus": {
        const t = cmd.target;
        if (!t || !("unit" in t)) return;
        const i = e.controller.cellToPoint(t.layer, t.unit);
        if (i < 0) return;
        const p = e.controller.positions;
        e.moveCamera(focusOn(e.cam, [p[i * 3]!, p[i * 3 + 1]!, p[i * 3 + 2]!]));
        break;
      }
    }
  }, [nonce]);

  /** Mirrors the controller's parts into React state (labels, panel). */
  function syncParts(e: Engine): void {
    const pl = e.controller.partsLayout;
    const ids = pl
      ? pl.anchors.flatMap((a, id) => (a !== null ? [id] : []))
      : null;
    setPartIds((old) =>
      old === null || ids === null
        ? ids
        : old.length === ids.length && old.every((v, i) => v === ids[i])
          ? old
          : ids,
    );
    // Any new layout (no map, another map, another kind) drops label state.
    if (pl !== shownLayout.current) {
      shownLayout.current = pl;
      setHoverPart(null);
      setOpenPart(null);
      e.setLabelBand(null);
    }
  }

  const showTipFor = (id: number) => {
    const e = engineRef.current;
    const anchor = e?.controller.partsLayout?.anchors[id] ?? null;
    const at = e && anchor ? e.screenOf(anchor) : null;
    setTipAt(tipCorner(at, e?.width ?? 0, e?.height ?? 0));
    setHoverPart(id);
  };

  const pickPart = (id: number) =>
    propsRef.current.onPinPart?.(
      pinned === id && showBlock === null ? null : id,
    );

  const status: string[] = [];
  if (progress && progress.done < progress.total)
    status.push(`Arranging neurons… ${progress.done}/${progress.total} layers`);
  for (const l of progress?.tooFew ?? [])
    status.push(`Too few tokens to arrange block ${l}`);

  return (
    <div ref={hostRef} className="brain-canvas">
      {/* A fresh canvas per reload: a lost context cannot be reused. */}
      <canvas key={epoch} ref={canvasRef} aria-label="Brain view" />
      {failure === "lost" ? (
        <button
          type="button"
          className="brain-fallback brain-lost"
          onClick={() => {
            setFailure(null);
            setEpoch((n) => n + 1);
          }}
        >
          {CONTEXT_LOST_MESSAGE}
        </button>
      ) : failure !== null ? (
        <div className="brain-fallback" role="alert">
          {failure === "tooMany" ? TOO_MANY_MESSAGE : WEBGL2_MESSAGE}
        </div>
      ) : (
        <>
          <div className="brain-labels">
            {(partIds !== null && map ? partIds : []).map((id) => {
              // Ids lag a map swap by one render: skip any the new map lacks.
              const part = map?.parts[id];
              if (!part) return null;
              const label = partLabel(part);
              return (
                <button
                  key={`p${id}`}
                  type="button"
                  className="brain-label brain-part-label"
                  style={{ visibility: "hidden" }}
                  ref={(el) => {
                    if (el && partLabelRefs.current[id] !== el)
                      labelMounts.current++;
                    partLabelRefs.current[id] = el;
                  }}
                  aria-label={`Part: ${label}`}
                  aria-expanded={openPart === id}
                  onClick={() => setOpenPart((o) => (o === id ? null : id))}
                  onMouseEnter={() => {
                    showTipFor(id);
                    if (showBlock === null) engineRef.current?.setLabelBand(id);
                  }}
                  onMouseLeave={() => {
                    setHoverPart(null);
                    engineRef.current?.setLabelBand(null);
                  }}
                  onFocus={() => {
                    showTipFor(id);
                    if (showBlock === null) engineRef.current?.setLabelBand(id);
                  }}
                  onBlur={() => {
                    setHoverPart(null);
                    engineRef.current?.setLabelBand(null);
                  }}
                >
                  {label}
                </button>
              );
            })}
            {(partIds === null ? layers : []).map((l) => (
              <button
                key={l}
                type="button"
                className="brain-label"
                style={{ visibility: "hidden" }}
                ref={(el) => {
                  if (el && labelRefs.current[l] !== el) labelMounts.current++;
                  labelRefs.current[l] = el;
                }}
                aria-label={`Open ${blockName(l)} in Neurons`}
                title={`Open ${blockName(l)} in Neurons`}
                onClick={() => propsRef.current.onOpenLayer(l)}
                onMouseEnter={() => engineRef.current?.setLabelBand(l)}
                onMouseLeave={() => engineRef.current?.setLabelBand(null)}
                onFocus={() => engineRef.current?.setLabelBand(l)}
                onBlur={() => engineRef.current?.setLabelBand(null)}
              >
                {blockName(l)}
              </button>
            ))}
          </div>
          {map && hasPart(hoverPart) ? (
            <PartTip
              lines={partTooltipLines(map, hoverPart)}
              title={partLabel(map.parts[hoverPart]!)}
              corner={tipAt}
            />
          ) : null}
          {map && hasPart(openPart) ? (
            <div className="brain-part-list">
              <div className="brain-part-list-head">
                <span className="accent">
                  {partLabel(map.parts[openPart]!)}
                </span>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="Close list"
                  onClick={() => setOpenPart(null)}
                >
                  ×
                </button>
              </div>
              <div className="muted small">Most confident neurons</div>
              <ol aria-label="Most confident neurons">
                {members.map((m) => (
                  <li key={`${m.layer}:${m.unit}`}>
                    <button
                      type="button"
                      onClick={() =>
                        propsRef.current.onOpenNeuron({
                          layer: m.layer,
                          unit: m.unit,
                        })
                      }
                    >
                      {`${blockName(m.layer)} · neuron ${m.unit}`}
                      <span className="muted">{m.confidence.toFixed(2)}</span>
                    </button>
                  </li>
                ))}
              </ol>
            </div>
          ) : null}
          {map && partIds !== null && props.active ? (
            <PartsActive
              provider={props.provider}
              map={map}
              kind={props.kind}
              position={props.position}
              transform={props.transform}
              pinned={showBlock === null ? pinned : null}
              onPick={pickPart}
            />
          ) : null}
          {status.length > 0 ? (
            <div
              className="brain-status"
              role="status"
              data-testid="brain-status"
            >
              {status.map((s) => (
                <div key={s}>{s}</div>
              ))}
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}

/** A part label's tooltip, in the stage corner farthest from its patch. */
function PartTip({
  title,
  lines,
  corner,
}: {
  title: string;
  lines: string[];
  corner: TipCorner;
}) {
  return (
    <div className={`brain-part-tip ${corner}`} role="tooltip">
      <div className="accent">{title}</div>
      {lines.map((l, i) => (
        <div key={i} className={i === 0 ? "muted" : undefined}>
          {l}
        </div>
      ))}
    </div>
  );
}
