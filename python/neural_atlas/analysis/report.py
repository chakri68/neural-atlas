"""Turn `.natlas` captures into PNG figures and a JSON summary.

Describes activation magnitudes only; it never assigns meaning to neurons.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from neural_atlas.analysis.stats import (
    HIST_BINS,
    HIST_MIN,
    layer_stats,
    near_zero_fraction,
    to_unit,
    token_rms,
    top_neurons,
)
from neural_atlas.natlas.reader import open_natlas

BG = "#000000"
FG = "#ece7da"
AMBER_STOPS = ["#000000", "#261404", "#603400", "#a66400", "#ffb000", "#ffe7aa"]
CMAP = LinearSegmentedColormap.from_list("amber", AMBER_STOPS)
DPI = 110
MAX_COLS = 1024
TOP_K = 20


@dataclass
class Capture:
    name: str
    acts: np.ndarray  # [L, T, W] float32
    pieces: list[str]  # recorded tokens only, length T
    manifest: dict


def load_capture(path: Path) -> Capture:
    path = Path(path)
    arc = open_natlas(path)
    layers = sorted({c["layer"] for c in arc.tensor_index["chunks"]})
    acts = np.stack([arc.layer(i).float().numpy() for i in layers]).astype(np.float32)
    pieces = [t["piece"] for t in arc.tokens if t["recorded"]]
    if len(pieces) != acts.shape[1]:
        raise ValueError(f"{path}: {len(pieces)} recorded tokens but T={acts.shape[1]}")
    return Capture(path.stem, acts, pieces, arc.manifest)


def find_capture_dirs(path: Path) -> list[Path]:
    """Capture files under ``path``: the file itself, or every ``*.natlas`` inside a folder."""
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix == ".natlas")


def display_piece(piece: str) -> str:
    return piece.replace("▁", "␣").replace("\n", "⏎")


# ---------------------------------------------------------------- summary


def _clean(obj):
    """Recursively convert numpy types and non-finite floats (to None) for strict JSON."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def dumps_strict(summary: dict) -> str:
    return json.dumps(_clean(summary), allow_nan=False, indent=1, ensure_ascii=False)


def _jaccard_per_layer(captures: list[Capture]) -> list[float]:
    n_layers = captures[0].acts.shape[0]
    out = []
    for layer in range(n_layers):
        unions = [set(top_neurons(c.acts[layer], TOP_K).ravel().tolist()) for c in captures]
        scores = [len(a & b) / len(a | b) for a, b in itertools.combinations(unions, 2) if a | b]
        out.append(float(np.mean(scores)) if scores else float("nan"))
    return out


def summarize(captures: list[Capture]) -> dict:
    per_capture = {}
    rms_all = []
    for c in captures:
        rms = token_rms(c.acts)  # [L, T]
        rms_all.append(rms)
        mean_rms = rms.mean(axis=0)
        top = np.argsort(-np.nan_to_num(mean_rms, nan=-np.inf), kind="stable")[:5]
        per_capture[c.name] = {
            "layer_percentiles": [
                layer_stats(c.acts[i])["percentiles"] for i in range(len(c.acts))
            ],
            "token_rms": np.round(rms, 4),
            "top_rms_tokens": [
                {"position": int(p), "piece": c.pieces[p], "mean_rms": round(float(mean_rms[p]), 4)}
                for p in top
            ],
            "near_zero_fraction": [near_zero_fraction(c.acts[i]) for i in range(len(c.acts))],
        }
    pooled = np.concatenate(rms_all, axis=1)
    return {
        "captures": per_capture,
        "layer_median_rms": np.median(pooled, axis=1),
        "top20_jaccard": _jaccard_per_layer(captures),
    }


# ---------------------------------------------------------------- figures


def _style(fig, *axes):
    fig.patch.set_facecolor(BG)
    for ax in axes:
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG)
        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)
        ax.title.set_color(FG)
        for s in ax.spines.values():
            s.set_color(FG)


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return path


def _overview(c: Capture, out: Path) -> Path:
    rms = token_rms(c.acts)
    t = rms.shape[1]
    unit = to_unit(rms, "percentile", layer_stats(rms))
    fig, ax = plt.subplots(figsize=(max(6.0, 0.16 * t + 2.0), 6.5))
    _style(fig, ax)
    im = ax.imshow(unit, aspect="auto", cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(t))
    ax.set_xticklabels([display_piece(p) for p in c.pieces], rotation=90, fontsize=6)
    ax.set_ylabel("layer")
    ax.set_title(f"{c.name}: per-token RMS (percentile transform of pooled RMS)")
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label("percentile rank", color=FG)
    cbar.ax.tick_params(colors=FG)
    fig.tight_layout()
    return _save(fig, out / f"overview-{c.name}.png")


def _depth(captures: list[Capture], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    _style(fig, ax)
    rms_all = [token_rms(c.acts) for c in captures]
    for c, rms in zip(captures, rms_all, strict=True):
        ax.plot(np.median(rms, axis=1), lw=1, alpha=0.6, label=c.name)
    ax.plot(np.median(np.concatenate(rms_all, axis=1), axis=1), lw=3, color=FG, label="median")
    ax.set_yscale("log")
    ax.set_xlabel("layer")
    ax.set_ylabel("median token RMS")
    ax.set_title("Token RMS by depth")
    ax.legend(fontsize=7, facecolor=BG, labelcolor=FG, ncol=2)
    fig.tight_layout()
    return _save(fig, out / "layer-rms-by-depth.png")


def _histograms(captures: list[Capture], out: Path) -> Path:
    n_layers = captures[0].acts.shape[0]
    layers = sorted({0, n_layers // 3, 2 * n_layers // 3, n_layers - 1})
    fig, axes = plt.subplots(1, len(layers), figsize=(3.6 * len(layers), 4), sharey=True)
    axes = np.atleast_1d(axes)
    _style(fig, *axes)
    for ax, layer in zip(axes, layers, strict=True):
        top = max(
            float(np.nanmax(np.abs(c.acts[layer][np.isfinite(c.acts[layer])]), initial=0))
            for c in captures
        )
        edges = np.geomspace(HIST_MIN, max(top, HIST_MIN * 10), HIST_BINS + 1)
        counts = np.zeros(HIST_BINS)
        for c in captures:
            a = np.abs(c.acts[layer]).ravel()
            counts += np.histogram(a[np.isfinite(a)], bins=edges)[0]
        ax.stairs(counts, edges, fill=True, color="#ffb000", alpha=0.85)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("|x|")
        ax.set_title(f"layer {layer}")
    axes[0].set_ylabel("count (pooled over prompts)")
    fig.tight_layout()
    return _save(fig, out / "histograms.png")


def _pool_columns(img: np.ndarray, max_cols: int = MAX_COLS) -> np.ndarray:
    t, w = img.shape
    if w <= max_cols:
        return img
    f = math.ceil(w / max_cols)
    pad = (-w) % f
    padded = np.pad(img, ((0, 0), (0, pad)))
    return padded.reshape(t, -1, f).max(axis=2)


def _focus_layer(c: Capture) -> int:
    ratios = []
    for i in range(c.acts.shape[0]):
        p = layer_stats(c.acts[i])["percentiles"]
        ratios.append(p[6] / p[3] if p[3] > 0 else np.inf)
    order = np.argsort(ratios, kind="stable")
    return int(order[len(order) // 2])


def _transforms(c: Capture, layer: int, out: Path) -> Path:
    x = c.acts[layer]
    stats = layer_stats(x)
    absx = np.abs(np.where(np.isfinite(x), x, 0.0))
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    _style(fig, *axes)
    for ax, tf in zip(axes, ("linear", "symlog", "percentile"), strict=True):
        img = _pool_columns(to_unit(absx, tf, stats))
        ax.imshow(img, aspect="auto", cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{c.name}, layer {layer}: {tf} transform (columns max-pooled)")
        ax.set_ylabel("token")
    axes[-1].set_xlabel("neuron index (pooled)")
    fig.tight_layout()
    return _save(fig, out / f"transforms-{c.name}.png")


def make_figures(
    captures: list[Capture], out_dir: Path, focus_layer: int | None = None
) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [_overview(c, out_dir) for c in captures]
    paths.append(_depth(captures, out_dir))
    paths.append(_histograms(captures, out_dir))
    first = captures[0]
    layer = _focus_layer(first) if focus_layer is None else focus_layer
    paths.append(_transforms(first, layer, out_dir))
    summary = summarize(captures)
    summary["focus_layer"] = layer
    spath = out_dir / "summary.json"
    spath.write_text(dumps_strict(summary))
    paths.append(spath)
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--focus-layer", type=int, default=None)
    args = ap.parse_args(argv)
    dirs = find_capture_dirs(args.capture_dir)
    if not dirs:
        raise SystemExit(f"no captures under {args.capture_dir}")
    captures = [load_capture(d) for d in dirs]
    for p in make_figures(captures, args.out, args.focus_layer):
        print(f"{p}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
