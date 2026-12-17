import type {
  NatlasEvents,
  NatlasManifest,
  NatlasModel,
  NatlasStats,
  NatlasTokens,
} from "@neural-atlas/trace-schema/types";
import type { Palette, Transform } from "../atlas/colour";

export interface TraceSummary {
  manifest: NatlasManifest;
  model: NatlasModel;
  tokens: NatlasTokens;
  events: NatlasEvents;
  stats: NatlasStats;
  coverage: {
    kinds: string[];
    recordedPositions: number;
    metrics: ("abs" | "signed")[];
  };
  /**
   * Content digest of the archive: a hash over checksums.json's entries, so
   * two files with the same trace_id but different contents differ.
   */
  digest?: string;
}

export interface UnitTileRequest {
  kind: string;
  layer: number;
  position: number;
  /** 0 is full resolution; level k is 2^k pooled (max-|x| 2x2, repeated k times). */
  level: number;
  transform: Transform;
  /** "sequential" colours |x|; "diverging" uses the sign. */
  palette: Palette;
  scaleMode: "layer" | "shared";
  /** Alpha multiplier (1 = none). */
  dim?: number;
}

export interface Tile {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
}

export interface UnitTile extends Tile {
  /** False when the position or layer was not recorded; the tile is then fully transparent. */
  recorded: boolean;
}

export interface OverviewOptions {
  kind: string;
  /** Dim template and special columns to 35% alpha. Default: no dimming. */
  dim?: boolean;
}

export type Activation =
  { value: number; rank: number; of: number } | { notRecorded: true };

export interface UnitRef {
  kind: string;
  layer: number;
  unit: number;
}

export interface ActivationRequest extends UnitRef {
  position: number;
}

export interface UnitHistory {
  /** One entry per token position; null where nothing was recorded. */
  values: (number | null)[];
}

/** What the worker actually sends for a unit history (both buffers transferred). */
export interface UnitHistoryWire {
  values: Float32Array;
  /** 1 where the position was recorded, 0 where it was not. */
  recorded: Uint8Array;
}

export interface BrainLayoutRequest {
  kind: string;
  layer: number;
}

export interface BrainLayout {
  layer: number;
  width: number;
  /** Interleaved x,y per neuron in the unit disc; null when no layout could be computed. */
  xy: Float32Array | null;
  reason?: "too-few-tokens" | "not-recorded";
}

export interface NeuronColoursRequest {
  kind: string;
  position: number;
  transform: Transform;
  palette: Palette;
  scaleMode: "layer" | "shared";
  /** Dim template-role positions to 35% alpha, as the Neurons view does. */
  dimTemplates?: boolean;
}

export interface NeuronColours {
  position: number;
  /** One entry per layer, ascending; rgba is neuron-index order, width * 4 bytes. */
  layers: { recorded: boolean; width: number; rgba: Uint8ClampedArray }[];
}

export interface PartActivityRequest {
  kind: string;
  position: number;
  transform: Transform;
  /** Part id per neuron in point order (layer, then index); one entry for every neuron of `kind`. */
  partOf: Uint8Array;
  /** Number of parts; the result has this many entries. */
  parts: number;
}
