import numpy as np
import pytest

from neural_atlas.analysis.stats import (
    jaccard,
    layer_stats,
    near_zero_fraction,
    to_unit,
    token_rms,
    top_neurons,
)

TRANSFORMS = ("linear", "symlog", "percentile")


def test_percentiles_known_values():
    x = np.arange(1, 101, dtype=np.float32).reshape(1, 100)
    s = layer_stats(x)
    assert s["percentiles"][3] == pytest.approx(50.5)
    assert s["percentiles"][-1] == 100.0
    assert s["count"] == 100


def test_nonfinite_ignored_and_counted():
    s = layer_stats(np.array([[1.0, np.nan, np.inf, -2.0]]))
    assert s["nonfinite"] == 2
    assert s["count"] == 2
    assert s["percentiles"][-1] == 2.0


def test_histogram_counts_sum_and_below():
    s = layer_stats(np.array([[0.0, 1e-7, 0.5, 1.0, 10.0]]))
    assert s["below"] == 2
    assert sum(s["hist_counts"]) == 3
    assert len(s["hist_edges"]) == 65
    assert len(s["hist_counts"]) == 64
    assert s["hist_edges"][0] == pytest.approx(1e-6)
    assert s["hist_edges"][-1] == pytest.approx(10.0)


def test_all_zero_layer_is_safe():
    s = layer_stats(np.zeros((3, 8)))
    assert len(s["hist_edges"]) == 65
    for t in TRANSFORMS:
        out = to_unit(np.zeros(4), t, s)
        assert np.all(out == 0)


def test_token_rms():
    acts = np.ones((2, 3, 4))
    acts[1] *= 2
    np.testing.assert_allclose(token_rms(acts), [[1, 1, 1], [2, 2, 2]])


def test_near_zero_fraction():
    assert near_zero_fraction(np.array([[100.0, 0.5, 2.0, 0.0]])) == 0.5


def test_top_neurons_by_abs():
    out = top_neurons(np.array([[0.1, -5.0, 3.0, 0.0]]), 2)
    np.testing.assert_array_equal(out, [[1, 2]])


def test_jaccard():
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5
    assert jaccard(set(), set()) == 0.0


def test_transforms_monotonic_and_bounded():
    rng = np.random.default_rng(0)
    x = np.sort(np.abs(rng.lognormal(size=(10, 500)).ravel()))
    s = layer_stats(x.reshape(10, 500))
    for t in TRANSFORMS:
        u = to_unit(x, t, s)
        assert np.all(np.diff(u) >= 0)
        assert u.min() >= 0 and u.max() <= 1
        if t != "linear":
            assert u[-1] == 1.0


def test_linear_saturates_at_p99():
    rng = np.random.default_rng(1)
    x = np.abs(rng.lognormal(size=(10, 500)))
    s = layer_stats(x)
    u = to_unit(x, "linear", s)
    assert np.all(u[x > s["percentiles"][6]] == 1.0)


def test_percentile_zero_maps_to_zero_with_ties():
    x = np.zeros((10, 10))
    x[0, 0] = 5.0
    s = layer_stats(x)
    u = to_unit(np.array([0.0, 5.0]), "percentile", s)
    assert u[0] == 0.0 and u[1] == 1.0


def test_unknown_transform_raises():
    s = layer_stats(np.ones((1, 4)))
    with pytest.raises(ValueError):
        to_unit(np.ones(2), "bogus", s)
