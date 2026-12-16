"""Write the cross-language colour golden from the Python `to_unit`.

Run from `python/`:  uv run python scripts/make_colour_golden.py
The TypeScript viewer (apps/web/src/atlas/colour.ts) must reproduce these values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neural_atlas.analysis.stats import PCT_LEVELS, to_unit
from neural_atlas.natlas.reader import open_natlas

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "examples" / "fixtures" / "tiny-valid.natlas"
DEFAULT_OUT = ROOT / "examples" / "fixtures" / "colour-golden.json"
TRANSFORMS = ("linear", "symlog", "percentile")
N_VALUES = 200
SEED = 20260101


def _pct_sets() -> dict[str, list[float]]:
    stats = open_natlas(FIXTURE).stats
    layer = stats["kinds"]["mlp.intermediate"]["layers"][0]
    real = [float(v) for v in layer["percentiles_content"]]
    p50_zero = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    # p99.9 = 0 with max > 0: exercises the symlog ceiling fallback to max.
    top_only = [0.0] * 8 + [5.0]
    return {
        "tiny_layer0": real,
        "p50_zero": p50_zero,
        "top_only": top_only,
        "all_zero": [0.0] * len(PCT_LEVELS),
    }


def _values(pct: list[float], rng: np.random.Generator) -> list[float]:
    top = max(pct[-1], 1.0)
    special = [0.0, *pct, top * 2.0, top * 10.0]
    rest = N_VALUES - len(special)
    log_uniform = np.exp(rng.uniform(np.log(top * 1e-7), np.log(top * 1.5), size=rest))
    return [*special, *(float(v) for v in log_uniform)]


def build_golden() -> dict:
    rng = np.random.default_rng(SEED)
    cases = []
    for name, pct in _pct_sets().items():
        values = _values(pct, rng)
        stats = {"percentiles": pct}
        expected = {
            t: [float(u) for u in to_unit(np.asarray(values), t, stats)] for t in TRANSFORMS
        }
        cases.append({"name": name, "pct": pct, "values": values, "expected": expected})
    return {"pct_levels": list(PCT_LEVELS), "cases": cases}


def render() -> str:
    return json.dumps(build_golden(), sort_keys=True, indent=1) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    main()
