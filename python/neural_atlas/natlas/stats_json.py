"""Builds the `stats.json` payload one layer at a time from chunk files."""

from __future__ import annotations

import numpy as np

from neural_atlas.analysis.stats import PCT_LEVELS, layer_stats
from neural_atlas.capture.generate import TokenRecord
from neural_atlas.natlas.chunks import ChunkInfo, read_layer

CONTENT_ROLES = ("content", "generated")
# Cap on |x| values sampled per layer for the cross-layer pooled percentiles. Below the cap the
# pooled percentiles are exact; above it they are estimated from a seeded uniform sample, and
# the pooled max is always exact.
SHARED_SAMPLE_PER_LAYER = 1_000_000


def _json_pct_levels() -> list[float | int]:
    return [int(p) if float(p).is_integer() else float(p) for p in PCT_LEVELS]


def _finite_or_none(v: float) -> float | None:
    return float(v) if np.isfinite(v) else None


def build_stats(
    chunks: list[ChunkInfo], tokens: list[TokenRecord], kind: str = "mlp.intermediate"
) -> dict:
    recorded = [t for t in tokens if t.recorded]
    content_rows = np.array(
        [i for i, t in enumerate(recorded) if t.role in CONTENT_ROLES], dtype=np.int64
    )
    excluded = [t.position for t in recorded if t.role not in CONTENT_ROLES]
    layer_ids = sorted({c.layer for c in chunks if c.kind == kind})
    layers: list[dict] = []
    pooled: list[np.ndarray] = []
    pooled_max = -1.0
    rng = np.random.default_rng(0)
    for layer in layer_ids:
        x = read_layer([c for c in chunks if c.kind == kind], layer).float().numpy()
        if x.shape[0] != len(recorded):
            raise ValueError(
                f"layer {layer}: {x.shape[0]} chunk rows but {len(recorded)} recorded tokens"
            )
        absx = np.abs(x.astype(np.float64))
        stats_all = layer_stats(x)
        has_content = content_rows.size > 0
        x_content = x[content_rows] if has_content else None
        stats_content = layer_stats(x_content) if has_content else None
        if stats_content is not None and stats_content["count"] == 0:
            stats_content = None  # every content value is non-finite: no content scale
        finite = np.where(np.isfinite(absx), absx, -1.0)
        flat = int(np.argmax(finite))
        row, col = divmod(flat, absx.shape[1])
        max_value = float(finite[row, col])
        if max_value >= 0:
            # Location of the largest finite |x|: token position and unit (column) index.
            max_entry = {
                "value": max_value,
                "position": recorded[row].position,
                "unit": int(col),
            }
        else:
            max_entry = {"value": None, "position": None, "unit": None}
        with np.errstate(all="ignore"):
            rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1))
        layers.append(
            {
                "layer": layer,
                "percentiles_all": stats_all["percentiles"],
                "percentiles_content": stats_content["percentiles"] if stats_content else None,
                "count_all": stats_all["count"],
                "count_content": stats_content["count"] if stats_content else 0,
                "nonfinite": stats_all["nonfinite"],
                "max": max_entry,
                "hist": {
                    "edges": stats_all["hist_edges"],
                    "counts": stats_all["hist_counts"],
                    "below": stats_all["below"],
                },
                "token_rms": [_finite_or_none(v) for v in rms],
            }
        )
        if has_content:
            vals = np.abs(x_content.astype(np.float32)).ravel()
            vals = vals[np.isfinite(vals)]
            if vals.size:
                pooled_max = max(pooled_max, float(vals.max()))
            if vals.size > SHARED_SAMPLE_PER_LAYER:
                # A seeded uniform sample: a fixed stride over the row-major slice would only
                # ever see the columns it lands on whenever the stride divides the width.
                pick = rng.choice(vals.size, SHARED_SAMPLE_PER_LAYER, replace=False)
                vals = vals[np.sort(pick)]
            pooled.append(vals.copy())
    shared = None
    if pooled:
        allv = np.concatenate(pooled)
        if allv.size:
            shared = [float(v) for v in np.percentile(allv, PCT_LEVELS)]
            shared[-1] = pooled_max  # the max is exact even when the rest is estimated
    return {
        "pct_levels": _json_pct_levels(),
        "kinds": {
            kind: {
                "layers": layers,
                "shared_content_percentiles": shared,
                "excluded_positions": excluded,
            }
        },
    }
