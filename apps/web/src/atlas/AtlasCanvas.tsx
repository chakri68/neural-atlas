/** React wrapper around AtlasEngine: owns the Pixi lifecycle, forwards props and callbacks. */
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { TraceProvider, TraceSummary } from "../trace/provider";
import type { Palette, Transform } from "./colour";
import {
  AtlasEngine,
  type AtlasState,
  type AtlasView,
  type CameraCommand,
  type Cell,
  type HoverCell,
} from "./engine";

import type { Margins } from "./layout";

export type { AtlasView, CameraCommand, Cell, HoverCell } from "./engine";

export interface AtlasCanvasProps {
  provider: TraceProvider;
  summary: TraceSummary;
  kind?: string;
  view: AtlasView;
  position: number;
  transform: Transform;
  palette: Palette;
  scaleMode: "layer" | "shared";
  dimTemplates: boolean;
  selection: Cell | null;
  onHover: (cell: HoverCell | null) => void;
  onSelect: (cell: Cell | null) => void;
  onError?: (err: unknown) => void;
  cameraCommand?: CameraCommand | null;
  /** False while the canvas is hidden: the engine pauses and issues no requests. Default true. */
  active?: boolean;
  /** Screen px that Fit keeps clear of overlays. */
  insets?: Partial<Margins>;
}

export const CONTEXT_LOST_MESSAGE =
  "Graphics context lost — click to reload the view";

export function AtlasCanvas(props: AtlasCanvasProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<AtlasEngine | null>(null);
  const propsRef = useRef(props);
  const [epoch, setEpoch] = useState(0);
  const [lost, setLost] = useState(false);

  useLayoutEffect(() => {
    propsRef.current = props;
  });

  const state = (p: AtlasCanvasProps): AtlasState => ({
    provider: p.provider,
    summary: p.summary,
    view: p.view,
    position: p.position,
    transform: p.transform,
    palette: p.palette,
    scaleMode: p.scaleMode,
    dimTemplates: p.dimTemplates,
    selection: p.selection,
    ...(p.insets !== undefined && { insets: p.insets }),
    ...(p.kind !== undefined && { kind: p.kind }),
  });

  // (Re)build the engine per provider/summary and after a context loss.
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let disposed = false;
    let engine: AtlasEngine | null = null;
    AtlasEngine.create(
      host,
      state(propsRef.current),
      {
        onHover: (c) => propsRef.current.onHover(c),
        onSelect: (c) => propsRef.current.onSelect(c),
        onError: (e) => propsRef.current.onError?.(e),
        onContextLost: () => setLost(true),
      },
      propsRef.current.active ?? true,
    ).then(
      (e) => {
        if (disposed) e.destroy();
        else {
          engineRef.current = engine = e;
          e.setActive(propsRef.current.active ?? true);
        }
      },
      (err: unknown) => {
        if (!disposed) propsRef.current.onError?.(err);
      },
    );
    return () => {
      disposed = true;
      engine?.destroy();
      if (engineRef.current === engine) engineRef.current = null;
    };
  }, [props.provider, props.summary, epoch]);

  // Layout effect: the scene and hover follow a prop change in the same commit.
  useLayoutEffect(() => {
    engineRef.current?.setState(state(props));
  });

  const active = props.active ?? true;
  useEffect(() => {
    engineRef.current?.setActive(active);
  });

  const nonce = props.cameraCommand?.nonce;
  useEffect(() => {
    const cmd = propsRef.current.cameraCommand;
    if (cmd) engineRef.current?.command(cmd);
  }, [nonce]);

  return (
    <div
      ref={hostRef}
      className="atlas-canvas"
      style={{
        position: "relative",
        width: "100%",
        height: "100%",
        overflow: "hidden",
        touchAction: "none",
      }}
    >
      {lost ? (
        <button
          type="button"
          className="atlas-lost"
          style={{
            position: "absolute",
            inset: 0,
            background: "var(--panel)",
            color: "var(--warn)",
            border: "1px solid var(--border)",
            font: "inherit",
            cursor: "pointer",
          }}
          onClick={() => {
            setLost(false);
            setEpoch((n) => n + 1);
          }}
        >
          {CONTEXT_LOST_MESSAGE}
        </button>
      ) : null}
    </div>
  );
}
