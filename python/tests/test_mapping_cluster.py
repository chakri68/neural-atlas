import json
from pathlib import Path

import numpy as np
import pytest

from neural_atlas.mapping.cluster import (
    MappingCancelled,
    adjusted_rand_index,
    choose_k,
    cluster,
    confidence,
    kmeans,
    normalise,
    part_uv,
    pca,
    prompt_halves,
    rank_to_disc,
    select_k,
)
from neural_atlas.mapping.profiles import TOP_N, Profiles, TopPairs

GOLDEN = Path(__file__).resolve().parents[2] / "examples" / "fixtures" / "rank-to-disc-golden.json"


# ---- ARI -------------------------------------------------------------------


def test_ari_identical_is_one():
    a = np.array([0, 0, 1, 1, 2, 2, 2])
    assert adjusted_rand_index(a, a) == pytest.approx(1.0)


def test_ari_invariant_to_relabelling():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 5, 300)
    b = np.where(rng.random(300) < 0.8, a, rng.integers(0, 5, 300))
    perm = np.array([3, 0, 4, 1, 2])
    assert adjusted_rand_index(a, b) == pytest.approx(adjusted_rand_index(perm[a], b))
    assert adjusted_rand_index(a, b) == pytest.approx(adjusted_rand_index(b, a))
    assert adjusted_rand_index(a, perm[a]) == pytest.approx(1.0)


def test_ari_random_is_about_zero():
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 8, 20000), rng.integers(0, 8, 20000)
    assert abs(adjusted_rand_index(a, b)) < 0.01


def test_ari_hand_value():
    # contingency gives index 1, expected 1/3, max 3/2: (1 - 1/3) / (3/2 - 1/3) = 4/7
    assert adjusted_rand_index([0, 0, 1, 1], [0, 0, 1, 2]) == pytest.approx(4 / 7)


def test_ari_trivial_single_cluster():
    assert adjusted_rand_index([0, 0, 0], [5, 5, 5]) == 1.0


# ---- k-means ---------------------------------------------------------------


def blobs(centres, sizes, noise, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for i, (c, n) in enumerate(zip(centres, sizes, strict=True)):
        xs.append(c + noise * rng.standard_normal((n, len(c))))
        ys.append(np.full(n, i))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


def test_kmeans_recovers_three_blobs():
    X, truth = blobs(np.array([[0, 0, 0], [10, 0, 0], [0, 10, 5]]), [50, 80, 60], 0.5, 3)
    labels, cents = kmeans(X, 3, seed=0)
    assert labels.shape == (190,)
    assert cents.shape == (3, 3)
    assert adjusted_rand_index(labels, truth) == 1.0
    # canonical ids: largest cluster first
    assert np.bincount(labels).tolist() == [80, 60, 50]


def test_kmeans_deterministic():
    X, _ = blobs(np.random.default_rng(4).normal(0, 5, (6, 4)), [40] * 6, 1.0, 5)
    a = kmeans(X, 6, seed=7)
    b = kmeans(X, 6, seed=7)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_kmeans_more_clusters_than_distinct_points():
    X = np.zeros((10, 2), np.float32)
    X[5:] = 1
    labels, _ = kmeans(X, 4, seed=0)
    assert labels.shape == (10,) and labels.max() < 4


# ---- choosing k ------------------------------------------------------------


def sixteen_blobs(seed=0):
    """12 small far-apart blobs plus 4 big ones in 40 "prompt" columns.

    k=16 recovers the blobs in every half of the prompts. Past 16, k-means splits the big blobs
    along their noise, which differs between the halves, so those splits do not reproduce.
    """
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (16, 40))
    return blobs(centres, [600] * 4 + [40] * 12, 1.0, seed + 1)


def test_choose_k_picks_sixteen():
    Z, _ = sixteen_blobs()
    halves = prompt_halves(Z.shape[1], seed=0)
    k, ari = choose_k(Z, halves, (12, 16, 20, 24), seed=0)
    assert set(ari) == {12, 16, 20, 24}
    assert ari[16] >= 0.6 and ari[20] < 0.6 and ari[24] < 0.6
    assert k == 16


def test_choose_k_best_when_none_stable():
    Z = np.random.default_rng(9).standard_normal((600, 30)).astype(np.float32)
    k, ari = choose_k(Z, prompt_halves(30, seed=0), (12, 16, 20, 24), seed=0)
    assert max(ari.values()) < 0.6
    assert k == max(ari, key=lambda kk: (ari[kk], -kk))


def test_select_k():
    assert select_k({12: 0.9, 16: 0.7, 20: 0.5, 24: 0.65}) == 24
    assert select_k({12: 0.9, 16: 0.7, 20: 0.5, 24: 0.3}) == 16
    assert select_k({12: 0.2, 16: 0.4, 20: 0.4, 24: 0.1}) == 16  # best; ties go to smaller k


def test_prompt_halves_disjoint_and_seeded():
    h = prompt_halves(31, seed=0)
    assert len(h) == 2
    assert not (h[0] & h[1]).any() and (h[0] | h[1]).all()
    assert abs(int(h[0].sum()) - int(h[1].sum())) <= 1
    assert all(np.array_equal(a, b) for a, b in zip(h, prompt_halves(31, seed=0), strict=True))


# ---- normalise and PCA -----------------------------------------------------


def test_normalise_formula_and_flat():
    # layer 0: 3 neurons, layer 1: 2 neurons that are all zero
    P = np.array([[1, 2, 3, 4], [5, 5, 5, 5], [0, 8, 0, 8], [0, 0, 0, 0], [0, 0, 0, 0]], np.float32)
    Z, flat = normalise(P, [3, 2])
    assert Z.dtype == np.float32 and Z.shape == P.shape
    assert np.isfinite(Z).all()
    assert flat.tolist() == [False, True, False, True, True]
    assert not Z[flat].any()
    p50 = np.median(P[:3])
    x = np.log1p(P[0] / p50)
    np.testing.assert_allclose(Z[0], (x - x.mean()) / x.std(), rtol=1e-5)
    for r in (0, 2):
        assert Z[r].mean() == pytest.approx(0, abs=1e-6)
        assert Z[r].std() == pytest.approx(1, abs=1e-5)


def test_normalise_nonfinite_counts_as_zero():
    P = np.array([[1, np.nan, 3], [np.inf, 1, 1]], np.float32)
    Z, _ = normalise(P, [2])
    assert np.isfinite(Z).all()


def test_pca_shapes_and_determinism():
    rng = np.random.default_rng(0)
    Z = (rng.standard_normal((500, 3)) @ rng.standard_normal((3, 50))).astype(np.float32)
    Z += 0.01 * rng.standard_normal(Z.shape).astype(np.float32)
    X = pca(Z, dims=32, seed=0)
    assert X.shape == (500, 32) and X.dtype == np.float32
    assert np.array_equal(X, pca(Z, dims=32, seed=0))
    # rank-3 data: the first 3 components carry almost all the variance
    var = X.var(axis=0)
    assert var[:3].sum() / var.sum() > 0.99
    assert np.all(np.diff(var[:3]) <= 1e-3 * var[0])
    # matches exact PCA on the leading component
    C = Z - Z.mean(0)
    s = np.linalg.svd(C, compute_uv=False)
    assert X[:, 0].var() * 500 == pytest.approx(s[0] ** 2, rel=1e-3)


def test_pca_small_inputs():
    Z = np.random.default_rng(0).standard_normal((5, 4)).astype(np.float32)
    assert pca(Z, dims=32, seed=0).shape == (5, 4)


# ---- confidence and uv -----------------------------------------------------


def test_confidence_formula():
    X = np.array([[0, 0], [1, 0], [4, 0], [5, 0]], np.float32)
    C = np.array([[0, 0], [5, 0]], np.float64)
    labels = np.array([0, 0, 1, 1])
    c = confidence(X, C, labels)
    expected = [1.0, 1 / (1 + 1 / 4), 1 / (1 + 1 / 4), 1.0]
    np.testing.assert_allclose(c, expected, rtol=1e-6)
    assert ((c > 0) & (c <= 1)).all()


def test_rank_to_disc_matches_web_golden():
    golden = json.loads(GOLDEN.read_text())
    assert len(golden["cases"]) >= 5
    for case in golden["cases"]:
        got = rank_to_disc(np.array(case["xy"], np.float32))
        assert got.dtype == np.float32
        assert got.tolist() == np.array(case["disc"], np.float32).tolist(), case["name"]


def test_part_uv_in_disc_and_finite():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 8)).astype(np.float32)
    labels = rng.integers(0, 4, 200)
    labels[0] = 3  # a one-member part
    labels[1:] = np.where(labels[1:] == 3, 2, labels[1:])
    uv = part_uv(X, labels, 4)
    assert uv.shape == (200, 2) and uv.dtype == np.float32
    assert np.isfinite(uv).all()
    assert ((uv**2).sum(1) <= 1 + 1e-6).all()
    assert uv[0].tolist() == [0.0, 0.0]


# ---- cluster ---------------------------------------------------------------


def fake_profiles(values, widths):
    n, p = values.shape
    top = TopPairs(
        np.full((n, TOP_N), -1, np.int32),
        np.full((n, TOP_N), -1, np.int32),
        np.zeros((n, TOP_N), np.float32),
    )
    return Profiles(values, widths, np.ones(p, bool), top, [[] for _ in range(p)])


def structured_values(seed=0, n_layers=3, width=200, p=40, groups=6):
    rng = np.random.default_rng(seed)
    proto = rng.gamma(2.0, 1.0, (groups, p))
    g = rng.integers(0, groups, n_layers * width)
    vals = proto[g] * rng.uniform(0.5, 2.0, (n_layers * width, 1))
    vals += 0.05 * rng.random(vals.shape)
    return vals.astype(np.float32), g


def test_cluster_quiet_part_is_extra():
    vals, _ = structured_values()
    vals[5] = 0.0  # flat neurons
    vals[17] = 3.0
    vals[400:600] = 0.0  # an all-zero layer
    c = cluster(fake_profiles(vals, [200, 200, 200]), k_list=(12, 16, 20, 24), seed=0)
    assert c.k in (12, 16, 20, 24)
    assert c.part.dtype == np.uint8
    assert c.part.max() <= c.k <= 24
    quiet = c.part == c.k
    assert quiet[[5, 17]].all() and quiet[400:600].all()
    assert c.flat.sum() == quiet.sum()
    assert set(np.unique(c.part[~quiet]).tolist()) <= set(range(c.k))
    assert np.isfinite(c.uv).all() and np.isfinite(c.confidence).all() and np.isfinite(c.z).all()
    assert ((c.confidence > 0) & (c.confidence <= 1)).all()
    assert (c.confidence[quiet] == 1).all()
    assert ((c.uv**2).sum(1) <= 1 + 1e-6).all()
    assert set(c.ari_by_k) == {12, 16, 20, 24}
    assert c.ari == c.ari_by_k[c.k]


def test_cluster_deterministic():
    vals, _ = structured_values(seed=3)
    a = cluster(fake_profiles(vals, [200, 200, 200]), k_list=(12, 16), seed=0)
    b = cluster(fake_profiles(vals.copy(), [200, 200, 200]), k_list=(12, 16), seed=0)
    assert a.k == b.k
    for f in ("part", "confidence", "uv"):
        assert np.array_equal(getattr(a, f), getattr(b, f))


def test_cluster_all_flat():
    vals = np.zeros((30, 6), np.float32)
    c = cluster(fake_profiles(vals, [10, 20]), k_list=(12,), seed=0)
    assert c.k == 0
    assert (c.part == 0).all()
    assert np.isfinite(c.uv).all()


def test_cluster_requires_complete_profiles():
    vals, _ = structured_values()
    prof = fake_profiles(vals, [200, 200, 200])
    prof.done[3] = False
    with pytest.raises(ValueError, match="incomplete"):
        cluster(prof)


def test_cluster_stages_and_cancel():
    vals, _ = structured_values()
    prof = fake_profiles(vals, [200, 200, 200])
    seen = []
    cluster(prof, k_list=(12, 16), on_stage=seen.append)
    assert seen == [12, 16]
    with pytest.raises(MappingCancelled):
        cluster(prof, k_list=(12, 16), on_stage=seen.append, should_stop=lambda: True)
