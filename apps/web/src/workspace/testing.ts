/** Test fakes: a tiny-fixture-shaped summary and a scriptable TraceProvider. */
import { vi } from "vitest";
import type {
  Activation,
  TraceProvider,
  TraceSummary,
  UnitHistory,
} from "../trace/provider";

const PCT: [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
] = [0.001, 0.002, 0.003, 0.0024, 0.0056, 0.013, 0.019, 0.028, 0.0288];

export function fakeSummary(
  pieces: string[] = [
    "<bos>",
    "<start>",
    "<user>",
    " What",
    "\n",
    "<script>alert(1)</script>",
    "\u0007",
    " is",
    "?",
    "<end>",
    " India",
    "A",
    " Delhi",
    ".",
  ],
): TraceSummary {
  const n = pieces.length;
  const tokens = pieces.map((piece, position) => ({
    position,
    token_id: position,
    piece,
    phase: position < 10 ? ("prompt" as const) : ("generated" as const),
    recorded: position !== n - 1,
    role:
      position === 0
        ? ("special" as const)
        : position < 3
          ? ("template" as const)
          : position < 10
            ? ("content" as const)
            : ("generated" as const),
  }));
  return {
    manifest: {
      format: "natlas",
      schema_version: "1.0.0",
      trace_id: "t",
      status: "complete",
      provenance: "synthetic",
      created_at: "2026-01-01T00:00:00Z",
      model: {
        architecture: "x",
        family: "Llama-family 1B",
        checkpoint: "tiny",
        revision: null,
        num_layers: 2,
        hidden_size: 8,
        intermediate_size: 48,
        vocab_size: 100,
      },
      runtime: {
        name: "r",
        torch_version: "1",
        transformers_version: "1",
        python: "3",
        device: "cpu",
        compute_dtype: "float32",
        attention_backend: "eager",
      },
      capture: {
        tensor_kinds: ["mlp.intermediate"],
        storage_dtype: "float16",
        batch_size: 1,
        use_cache: true,
        decoding: "greedy",
        max_new_tokens: 4,
        chat_template: true,
        stop_reason: "max",
      },
      text: { prompt: "p", answer: "a" },
      layout_version: "1",
      files: {
        model: "model.json",
        tokens: "tokens.json",
        events: "events.json",
        tensors: "tensors/index.json",
        stats: "stats.json",
        checksums: "checksums.json",
      },
    },
    model: {
      components: [0, 1].map((layer) => ({
        kind: "mlp.intermediate",
        layer,
        width: 48,
        module_path: `model.layers.${layer}.mlp.down_proj`,
        hook: "forward_pre" as const,
        semantics: "s",
      })),
    },
    tokens,
    events: [],
    stats: {
      pct_levels: [1, 5, 25, 50, 75, 95, 99, 99.9, 100],
      kinds: {
        "mlp.intermediate": {
          layers: [0, 1].map((layer) => ({
            layer,
            percentiles_all: PCT,
            percentiles_content: PCT,
            count_all: 1,
            count_content: 1,
            nonfinite: 0,
            max: { value: 0.03, position: 3, unit: 1 },
            hist: { edges: [], counts: [], below: 0 },
            token_rms: tokens.map((t) => (t.recorded ? 0.01 : null)),
          })),
          shared_content_percentiles: PCT,
          excluded_positions: [],
        },
      },
    },
    coverage: {
      kinds: ["mlp.intermediate"],
      recordedPositions: n - 1,
      metrics: ["abs", "signed"],
    },
  } as TraceSummary;
}

export function fakeProvider(
  over: {
    activation?: (position: number) => Activation;
    history?: UnitHistory;
    verify?: () => Promise<void>;
  } = {},
): TraceProvider {
  return {
    open: vi.fn(),
    getUnitTile: vi.fn(),
    getOverviewTile: vi.fn(),
    getActivation: vi.fn(async (req) =>
      over.activation
        ? over.activation(req.position)
        : { value: 2.48, rank: 3, of: 48 },
    ),
    getUnitHistory: vi.fn(
      async () =>
        over.history ?? {
          values: [0.1, -0.5, 2.48, 0.3, null],
        },
    ),
    verifyAll: vi.fn(over.verify ?? (async () => undefined)),
    close: vi.fn(),
  } as unknown as TraceProvider;
}
