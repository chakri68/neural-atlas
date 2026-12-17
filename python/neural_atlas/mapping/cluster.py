"""Cluster neurons into parts by co-activation over the probe prompts (numpy only).

Pipeline (spec "Clustering"): ``normalise`` the profile matrix, reduce with a seeded randomised
``pca`` to 32 dimensions, run seeded k-means++ ``kmeans`` for each candidate k, and keep the
largest k whose clusters reproduce on two disjoint halves of the prompts (``choose_k``). Flat
neurons form one extra Quiet part with id ``k``. Every random step is seeded, so the same input
and seed give the same result.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

FLAT_STD = 1e-6
PCA_DIMS = 32
K_LIST = (12, 16, 20, 24)
MAX_K = 24
RESTARTS = 3
ARI_THRESHOLD = 0.6
ARI_SAMPLE = 20_000
_OVERSAMPLE = 10
_POWER_ITERS = 4
_MAX_ITER = 100
_CHUNK = 65_536


class MappingCancelled(Exception):
    """Raised when ``should_stop`` fires between clustering stages."""


@dataclass
class Clustering:
    part: np.ndarray  # uint8 [n]; Quiet is id k
    confidence: np.ndarray  # float32 [n] in (0, 1]; Quiet neurons are 1
    uv: np.ndarray  # float32 [n, 2] inside the unit disc
    k: int
    ari: float
    ari_by_k: dict[int, float]
    z: np.ndarray  # float32 [n, p] normalised profiles (input to naming)
    flat: np.ndarray  # bool [n]


# ---- normalise and reduce ----------------------------------------------------


def normalise(values: np.ndarray, widths: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """``log1p(P / p50_layer)`` then a z-score per neuron across prompts.

    ``p50_layer`` is the median of the layer's block of ``P``; a zero or non-finite median falls
    back to 1e-6 (an all-zero layer stays all zero). Non-finite inputs count as 0. Rows with a
    standard deviation below 1e-6 are flagged ``flat`` and returned as zeros.
    """
    n, p = values.shape
    if sum(widths) != n:
        raise ValueError(f"widths sum to {sum(widths)}, values have {n} rows")
    Z = np.empty((n, p), np.float32)
    flat = np.zeros(n, bool)
    off = 0
    for w in widths:
        block = np.asarray(values[off : off + w], dtype=np.float32)
        block = np.abs(np.where(np.isfinite(block), block, 0.0))
        p50 = float(np.median(block)) if block.size else 0.0
        scale = p50 if np.isfinite(p50) and p50 > 0 else 1e-6
        x = np.log1p(block / np.float32(scale)).astype(np.float64)
        mean = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        f = sd[:, 0] < FLAT_STD
        z = (x - mean) / np.where(f[:, None], 1.0, sd)
        z[f] = 0.0
        Z[off : off + w] = z
        flat[off : off + w] = f
        off += w
    return Z, flat


def pca(Z: np.ndarray, dims: int = PCA_DIMS, seed: int = 0) -> np.ndarray:
    """Scores on the top ``dims`` principal components by seeded randomised SVD.

    Columns are centred implicitly (no centred copy of ``Z``). Returns ``float32 [n, d]`` with
    ``d = min(dims, n, p)``; each component's sign is fixed so its largest loading is positive.
    """
    X = np.asarray(Z, dtype=np.float32)
    n, p = X.shape
    d = min(dims, n, p)
    if d == 0:
        return np.zeros((n, 0), np.float32)
    mean = X.mean(axis=0, dtype=np.float64)
    width = min(d + _OVERSAMPLE, p, n)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((p, width))

    def right(M):  # (X - 1 mean) @ M
        return (X @ M.astype(np.float32)).astype(np.float64) - mean @ M

    def left(Q):  # (X - 1 mean).T @ Q
        return (X.T @ Q.astype(np.float32)).astype(np.float64) - np.outer(mean, Q.sum(axis=0))

    Q, _ = np.linalg.qr(right(omega))
    for _ in range(_POWER_ITERS):
        W, _ = np.linalg.qr(left(Q))
        Q, _ = np.linalg.qr(right(W))
    B = left(Q).T  # [width, p]
    _, _, vt = np.linalg.svd(B, full_matrices=False)
    V = vt[:d]
    big = np.argmax(np.abs(V), axis=1)
    V *= np.sign(V[np.arange(d), big])[:, None]
    return right(V.T).astype(np.float32)


# ---- k-means -----------------------------------------------------------------


def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    xx = np.einsum("ij,ij->i", X, X)[:, None]
    cc = np.einsum("ij,ij->i", C, C)[None, :]
    out = np.empty((X.shape[0], C.shape[0]))
    for s in range(0, X.shape[0], _CHUNK):
        out[s : s + _CHUNK] = xx[s : s + _CHUNK] - 2.0 * (X[s : s + _CHUNK] @ C.T) + cc
    return np.maximum(out, 0.0)


def _kmeanspp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centres = [int(rng.integers(n))]
    d2 = _sq_dists(X, X[centres[0]][None])[:, 0]
    for _ in range(1, k):
        total = d2.sum()
        nxt = int(rng.integers(n)) if total <= 0 else int(rng.choice(n, p=d2 / total))
        centres.append(nxt)
        d2 = np.minimum(d2, _sq_dists(X, X[nxt][None])[:, 0])
    return X[centres].copy()


def _lloyd(X: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    k, dims = C.shape
    labels = np.full(X.shape[0], -1)
    for _ in range(_MAX_ITER):
        D = _sq_dists(X, C)
        new = np.argmin(D, axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        counts = np.bincount(labels, minlength=k)
        sums = np.stack([np.bincount(labels, X[:, j], minlength=k) for j in range(dims)], 1)
        empty = counts == 0
        C = sums / np.maximum(counts, 1)[:, None]
        if empty.any():  # refill each empty cluster with the farthest point from its centre
            far = np.argsort(-D[np.arange(len(labels)), labels], kind="stable")
            C[empty] = X[far[: int(empty.sum())]]
    D = _sq_dists(X, C)
    labels = np.argmin(D, axis=1)
    return labels, C, float(D[np.arange(len(labels)), labels].sum())


def _canonical(labels: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Relabel by size (largest first), ties by first member index."""
    k = C.shape[0]
    counts = np.bincount(labels, minlength=k)
    first = np.full(k, len(labels))
    np.minimum.at(first, labels, np.arange(len(labels)))
    order = np.lexsort((first, -counts))
    remap = np.empty(k, np.int64)
    remap[order] = np.arange(k)
    return remap[labels].astype(np.int32), C[order]


def kmeans(
    X: np.ndarray, k: int, seed: int, restarts: int = RESTARTS
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded k-means++ with ``restarts`` runs; the lowest inertia wins (first on ties).

    Returns ``(labels int32 [n], centroids float64 [k, d])``, ids ordered by cluster size.
    """
    X64 = np.asarray(X, dtype=np.float64)
    if not 1 <= k <= X64.shape[0]:
        raise ValueError(f"k={k} needs 1..{X64.shape[0]} points")
    best = None
    for r in range(restarts):
        rng = np.random.default_rng([seed, r])
        labels, C, inertia = _lloyd(X64, _kmeanspp(X64, k, rng))
        if best is None or inertia < best[2]:
            best = (labels, C, inertia)
    assert best is not None
    return _canonical(best[0], best[1])


# ---- stability -----------------------------------------------------------------


def _comb2(x: np.ndarray) -> float:
    x = x.astype(np.float64)
    return float((x * (x - 1) / 2).sum())


def adjusted_rand_index(a, b) -> float:
    """Adjusted Rand index of two labelings (Hubert and Arabie)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("labelings differ in length")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    nb = int(bi.max()) + 1 if bi.size else 1
    cont = np.bincount(ai * nb + bi)
    index = _comb2(cont)
    sa, sb = _comb2(np.bincount(ai)), _comb2(np.bincount(bi))
    total = _comb2(np.array([a.size]))
    expected = sa * sb / total if total else 0.0
    top = (sa + sb) / 2
    if top == expected:
        return 1.0
    return (index - expected) / (top - expected)


def prompt_halves(n_probes: int, seed: int) -> list[np.ndarray]:
    """Two disjoint boolean masks over the prompts from a seeded permutation."""
    perm = np.random.default_rng([seed, 1]).permutation(n_probes)
    first = np.zeros(n_probes, bool)
    first[perm[: (n_probes + 1) // 2]] = True
    return [first, ~first]


def select_k(ari_by_k: dict[int, float], threshold: float = ARI_THRESHOLD) -> int:
    """The largest k with ARI >= threshold, else the best ARI (smaller k on ties)."""
    ok = [k for k, v in ari_by_k.items() if v >= threshold]
    if ok:
        return max(ok)
    return max(ari_by_k, key=lambda k: (ari_by_k[k], -k))


def choose_k(
    Z: np.ndarray,
    probes_mask_halves: Sequence[np.ndarray],
    k_list: Sequence[int],
    seed: int,
    *,
    sample: int = ARI_SAMPLE,
    on_stage: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[int, dict[int, float]]:
    """Stability check: for a seeded sample of at most ``sample`` neurons (rows of ``Z``),
    cluster each half of the prompts separately (PCA then k-means). A k scores the mean ARI over
    every pair of halves (one pair for two halves). Returns ``(select_k(ari), ari_by_k)``.
    """
    n = Z.shape[0]
    rng = np.random.default_rng([seed, 2])
    rows = np.sort(rng.choice(n, size=sample, replace=False)) if n > sample else np.arange(n)
    S = np.asarray(Z[rows], dtype=np.float32)
    reduced = [pca(S[:, m], PCA_DIMS, seed) for m in probes_mask_halves]
    ari: dict[int, float] = {}
    for k in k_list:
        if should_stop is not None and should_stop():
            raise MappingCancelled
        if on_stage is not None:
            on_stage(k)
        kk = min(k, len(rows))
        labels = [kmeans(X, kk, seed)[0] for X in reduced]
        scores = [
            adjusted_rand_index(labels[i], labels[j])
            for i in range(len(labels))
            for j in range(i + 1, len(labels))
        ]
        ari[k] = float(np.mean(scores))
    return select_k(ari), ari


# ---- confidence and in-part coordinates --------------------------------------


def confidence(X: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """``1 / (1 + d_own / d_second)`` with Euclidean distances; 1 when both are 0."""
    D = np.sqrt(_sq_dists(np.asarray(X, np.float64), np.asarray(centroids, np.float64)))
    idx = np.arange(len(labels))
    own = D[idx, labels]
    if D.shape[1] < 2:
        return np.ones(len(labels), np.float32)
    D[idx, labels] = np.inf
    second = D.min(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(second > 0, own / second, 0.0)
    return (1.0 / (1.0 + ratio)).astype(np.float32)


def _rank_uniform(vals: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank) mapped to [-1, 1]; as layoutMath.rankUniform."""
    n = len(vals)
    order = np.argsort(vals, kind="stable")
    out = np.zeros(n)
    if n <= 1:
        return out
    s = vals[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    ends = np.r_[starts[1:], n] - 1
    r = (starts + ends) / 2
    ranks = np.repeat(r, ends - starts + 1)
    out[order] = 2 * ranks / (n - 1) - 1
    return out


def rank_to_disc(xy: np.ndarray) -> np.ndarray:
    """Port of ``layoutMath.rankToDisc``: interleaved float32 ``[x0, y0, x1, y1, ...]`` in and
    out; ranks to uniform, then the Shirley-Chiu concentric map to the unit disc."""
    xy = np.asarray(xy, dtype=np.float32).reshape(-1)
    a = _rank_uniform(xy[0::2])
    b = _rank_uniform(xy[1::2])
    out = np.zeros((len(a), 2))
    wide = a * a > b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(wide, a, b)
        phi = np.where(wide, (np.pi / 4) * (b / a), np.pi / 2 - (np.pi / 4) * (a / b))
    keep = (a != 0) | (b != 0)
    out[keep, 0] = r[keep] * np.cos(phi[keep])
    out[keep, 1] = r[keep] * np.sin(phi[keep])
    return out.astype(np.float32).reshape(-1)


def _top_two(X: np.ndarray) -> np.ndarray:
    """Scores ``[m, 2]`` on the members' top two principal components (exact, sign-fixed)."""
    m, d = X.shape
    out = np.zeros((m, 2))
    if m < 2 or d == 0:
        return out
    C = X - X.mean(axis=0)
    w, V = np.linalg.eigh(C.T @ C)
    V = V[:, np.argsort(-w, kind="stable")[:2]]
    big = np.argmax(np.abs(V), axis=0)
    V = V * np.sign(V[big, np.arange(V.shape[1])])
    out[:, : V.shape[1]] = C @ V
    return out


def part_uv(X: np.ndarray, labels: np.ndarray, n_parts: int) -> np.ndarray:
    """Per part: top two PCs of the members' reduced rows, rank-mapped to the unit disc."""
    X = np.asarray(X, np.float64)
    uv = np.zeros((len(labels), 2), np.float32)
    for c in range(n_parts):
        idx = np.flatnonzero(labels == c)
        if idx.size:
            pcs = _top_two(X[idx]).astype(np.float32)
            uv[idx] = rank_to_disc(pcs.reshape(-1)).reshape(-1, 2)
    return uv


def _sunflower(m: int) -> np.ndarray:
    """``m`` evenly spread points in the unit disc (golden-angle spiral), for the Quiet part."""
    i = np.arange(m) + 0.5
    r = np.sqrt(i / max(m, 1))
    t = i * (np.pi * (3 - np.sqrt(5)))
    return np.stack([r * np.cos(t), r * np.sin(t)], axis=1).astype(np.float32)


# ---- whole pipeline -------------------------------------------------------------


def cluster(
    profiles,
    k_list: Sequence[int] = K_LIST,
    seed: int = 0,
    *,
    on_stage: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Clustering:
    """Cluster complete ``Profiles`` into parts. ``on_stage(k)`` is called as each k is tried;
    ``should_stop`` is polled between stages and raises ``MappingCancelled``."""
    if not profiles.complete:
        raise ValueError("profiles are incomplete: finish collecting them first")
    if not k_list or any(not 2 <= k <= MAX_K for k in k_list):
        raise ValueError(f"every k must be in 2..{MAX_K}")
    n_probes = profiles.values.shape[1]
    if n_probes < 2:
        raise ValueError("need at least 2 probe prompts")
    Z, flat = normalise(profiles.values, profiles.widths)
    n = len(flat)
    live = np.flatnonzero(~flat)
    part = np.zeros(n, np.uint8)
    conf = np.ones(n, np.float32)
    uv = np.zeros((n, 2), np.float32)
    if live.size == 0:
        k, ari, ari_by_k = 0, 0.0, {}
    else:
        Zl = Z[live]
        k, ari_by_k = choose_k(
            Zl,
            prompt_halves(n_probes, seed),
            sorted(set(k_list)),
            seed,
            on_stage=on_stage,
            should_stop=should_stop,
        )
        ari = ari_by_k[k]
        if should_stop is not None and should_stop():
            raise MappingCancelled
        X = pca(Zl, PCA_DIMS, seed)
        k = min(k, live.size)  # fewer live neurons than k: one part each
        labels, cents = kmeans(X, k, seed)
        part[live] = labels
        conf[live] = confidence(X, cents, labels)
        uv[live] = part_uv(X, labels, k)
    quiet = np.flatnonzero(flat)
    part[quiet] = k
    uv[quiet] = _sunflower(quiet.size)
    return Clustering(part, conf, uv, k, float(ari), ari_by_k, Z, flat)
