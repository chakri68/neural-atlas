"""Pure NumPy activation statistics and colour transforms."""

from __future__ import annotations

import numpy as np

PCT_LEVELS: tuple[float, ...] = (1, 5, 25, 50, 75, 95, 99, 99.9, 100)
HIST_BINS = 64
HIST_MIN = 1e-6
_P50, _P99, _P999, _MAX = 3, 6, 7, 8


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def layer_stats(x: np.ndarray) -> dict:
    """Statistics of |x| for one layer `[T, W]`, finite values only."""
    a = _to_numpy(x).astype(np.float64).ravel()
    finite = np.isfinite(a)
    absx = np.abs(a[finite])
    nonfinite = int(a.size - absx.size)
    if absx.size:
        percentiles = [float(v) for v in np.percentile(absx, PCT_LEVELS)]
    else:
        percentiles = [0.0] * len(PCT_LEVELS)
    top = percentiles[-1]
    hi = top if top > HIST_MIN else HIST_MIN * 10
    edges = np.geomspace(HIST_MIN, hi, HIST_BINS + 1)
    kept = absx[absx >= HIST_MIN]
    counts, _ = np.histogram(kept, bins=edges)
    return {
        "percentiles": percentiles,
        "hist_edges": [float(e) for e in edges],
        "hist_counts": [int(c) for c in counts],
        "below": int(absx.size - kept.size),
        "nonfinite": nonfinite,
        "count": int(absx.size),
    }


def token_rms(acts: np.ndarray) -> np.ndarray:
    """RMS over width: `[L, T, W]` -> `[L, T]`."""
    a = _to_numpy(acts).astype(np.float64)
    return np.sqrt(np.mean(a**2, axis=-1))


def near_zero_fraction(x: np.ndarray, rel: float = 0.01) -> float:
    """Share of values with |x| < rel * that token's max |x|; `[T, W]`."""
    a = np.abs(_to_numpy(x).astype(np.float64))
    thresh = rel * a.max(axis=-1, keepdims=True)
    return float(np.mean(a < thresh))


def top_neurons(x: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest |x| per token, descending: `[T, W]` -> `[T, k]`."""
    a = np.abs(_to_numpy(x))
    return np.argsort(-a, axis=-1, kind="stable")[:, :k]


def jaccard(a: set[int], b: set[int]) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def to_unit(absx: np.ndarray, transform: str, stats: dict) -> np.ndarray:
    """Map |x| to [0, 1] using per-layer stats. Zero always maps to 0.

    - linear: v / p99, clipped.
    - symlog: log1p(v / c) / log1p(p99.9 / c) with c = p50, clipped. The ceiling is
      p99.9, not max, so one outlier does not flatten the scale (findings Decision 1).
    - percentile: piecewise-linear through the percentile table. A (0, 0) anchor is
      prepended so values between 0 and p1 interpolate towards zero; values at or above
      the maximum map to 1.
    """
    if transform not in ("linear", "symlog", "percentile"):
        raise ValueError(f"unknown transform: {transform!r}")
    v = np.abs(_to_numpy(absx).astype(np.float64))
    pct = stats["percentiles"]
    if transform == "linear":
        scale = pct[_P99]
        if scale <= 0:
            return np.zeros_like(v)
        return np.clip(v / scale, 0.0, 1.0)
    top = pct[_MAX]
    if top <= 0:
        return np.zeros_like(v)
    if transform == "symlog":
        ceiling = pct[_P999] if pct[_P999] > 0 else top
        c = pct[_P50] if pct[_P50] > 0 else HIST_MIN
        return np.clip(np.log1p(v / c) / np.log1p(ceiling / c), 0.0, 1.0)
    xp = np.concatenate([[0.0], pct])
    fp = np.concatenate([[0.0], np.asarray(PCT_LEVELS) / 100.0])
    out = np.interp(v, xp, fp, left=0.0, right=1.0)
    out = np.where(v >= top, 1.0, out)
    return np.where(v == 0, 0.0, out)
