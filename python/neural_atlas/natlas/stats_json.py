"""Builds the `stats.json` payload one layer at a time from chunk files."""

from __future__ import annotations

import numpy as np

from neural_atlas.analysis.stats import PCT_LEVELS, layer_stats, to_unit
from neural_atlas.capture.generate import TokenRecord
from neural_atlas.natlas.chunks import ChunkInfo, read_layer

CONTENT_ROLES = ("content", "generated")
# Cap on |x| values kept per layer for the cross-layer pooled percentiles.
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
        finite = np.where(np.isfinite(absx), absx, -1.0)
        flat = int(np.argmax(finite))
        row, col = divmod(flat, absx.shape[1])
        max_value = float(finite[row, col])
        ref = stats_content if stats_content is not None else stats_all
        if max_value >= 0:
            unit = float(to_unit(np.array([max_value]), "symlog", ref)[0])
            max_entry = {
                "value": max_value,
                "position": recorded[row].position,
                "unit": unit,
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
            if vals.size > SHARED_SAMPLE_PER_LAYER:
                step = int(np.ceil(vals.size / SHARED_SAMPLE_PER_LAYER))
                vals = vals[::step]
            pooled.append(vals.copy())
    shared = None
    if pooled:
        allv = np.concatenate(pooled)
        if allv.size:
            shared = [float(v) for v in np.percentile(allv, PCT_LEVELS)]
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
