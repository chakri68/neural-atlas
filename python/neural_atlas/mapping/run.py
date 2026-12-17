"""One mapping run, end to end: profile every probe, cluster, name, write the map.

Shared by the ``map`` CLI and the lab's map job. ``run_dir`` makes the profiling resumable;
the map file is written atomically, and only if the run was not cancelled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from .cluster import K_LIST, MappingCancelled
from .mapfile import MapData, build_map, write_map
from .probes import Probe
from .profiles import collect_profiles

MAP_OVERHEAD_BYTES = 64 * 1024 * 1024
# Assumed prefill cost: about this many seconds per probe for every byte of model weights
# (a ~40-token prompt on a laptop CPU), plus a flat cost for clustering. Deliberately rough:
# the estimate only has to tell "minutes" from "hours".
_SECONDS_PER_PROBE_PER_BYTE = 8e-10
_MIN_SECONDS_PER_PROBE = 0.05
_CLUSTER_SECONDS = 60.0


def estimate_map(widths: Sequence[int], n_probes: int, model_bytes: int) -> dict[str, float | int]:
    """``{"seconds", "bytes"}`` from the config alone: the profile memmap
    (``n_neurons * n_probes`` float32) plus fixed overhead, and an assumed time."""
    n_neurons = sum(widths)
    per_probe = max(_MIN_SECONDS_PER_PROBE, model_bytes * _SECONDS_PER_PROBE_PER_BYTE)
    return {
        "seconds": round(n_probes * per_probe + _CLUSTER_SECONDS, 1),
        "bytes": n_neurons * n_probes * 4 + MAP_OVERHEAD_BYTES,
    }


def run_map(
    model,
    tokenizer,
    probes: Sequence[Probe],
    *,
    model_id: str,
    revision: str | None,
    dtype: str,
    probe_set_id: str,
    probe_sha256: str,
    run_dir: str | Path,
    out: str | Path,
    k_list: Sequence[int] = K_LIST,
    seed: int = 0,
    on_progress: Callable[[int, int], None] | None = None,
    on_stage: Callable[[str, int | None], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> MapData | None:
    """Write ``out`` and return the map, or return ``None`` (writing nothing) if ``should_stop``
    fired. Finished profiles stay in ``run_dir``, so a rerun resumes."""
    profiles = collect_profiles(
        model,
        tokenizer,
        probes,
        run_dir,
        model_key=f"{model_id}@{revision}:{dtype}",
        on_progress=on_progress,
        should_stop=should_stop,
    )
    if not profiles.complete:
        return None
    try:
        data = build_map(
            profiles,
            probes,
            model_id=model_id,
            revision=revision,
            probe_set_id=probe_set_id,
            probe_sha256=probe_sha256,
            k_list=k_list,
            seed=seed,
            on_stage=on_stage,
            should_stop=should_stop,
        )
    except MappingCancelled:
        return None
    if should_stop is not None and should_stop():
        return None
    write_map(out, data)
    return data
