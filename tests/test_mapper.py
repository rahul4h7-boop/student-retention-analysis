"""Mapper must recover structure that a hard partition loses."""
import numpy as np
import pytest

from retention.mapper import connected_components, cover_intervals, mapper, spring_layout


def test_cover_intervals_overlap_and_order():
    v = np.linspace(0, 1, 500)
    iv = cover_intervals(v, 10, 0.4)
    assert len(iv) == 10
    assert all(iv[i][1] > iv[i + 1][0] for i in range(9))       # consecutive bins overlap
    assert all(lo < hi for lo, hi in iv)


def test_cover_is_equalized():
    v = np.concatenate([np.zeros(400), np.linspace(1, 2, 100)])  # heavily skewed
    iv = cover_intervals(v, 5, 0.0)
    counts = [((v >= lo) & (v <= hi)).sum() for lo, hi in iv]
    assert max(counts) / min(counts) < 6                         # far better than equal-width bins


def test_every_point_is_covered():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 4))
    g = mapper(X, X[:, 0], n_bins=8, overlap=0.4, min_cluster=1)
    assert g.coverage(len(X)) == pytest.approx(1.0)


def test_two_clusters_give_two_components():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.standard_normal((200, 3)), rng.standard_normal((200, 3)) + 12])
    lens = X[:, 0]
    g = mapper(X, lens, n_bins=6, overlap=0.3, min_cluster=5, gap_percentile=15)
    assert len(connected_components(g)) == 2


def test_circle_recovers_a_loop():
    """A ring of points must give a graph with a cycle (edges >= nodes in its component)."""
    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    X = np.column_stack([np.cos(t), np.sin(t)]) + 0.02 * np.random.default_rng(2).standard_normal((600, 2))
    g = mapper(X, X[:, 0], n_bins=10, overlap=0.35, min_cluster=4, gap_percentile=40)
    comps = connected_components(g)
    big = max(comps, key=len)
    e = sum(1 for i, j, _ in g.edges if i in set(big) and j in set(big))
    assert e >= len(big)          # a tree would have exactly len(big) - 1 edges
    assert len(comps) == 1


def test_overlap_zero_is_a_partition():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((300, 3))
    g = mapper(X, X[:, 0], n_bins=6, overlap=0.0, min_cluster=1)
    counts = np.zeros(len(X))
    for ix in g.nodes:
        counts[ix] += 1
    assert counts.max() == 1      # no student is shared, so no edges exist
    assert g.edges == []


def test_layout_is_finite_and_deterministic():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((200, 3))
    g = mapper(X, X[:, 0], n_bins=5, overlap=0.4, min_cluster=5)
    a, b = spring_layout(g, seed=7), spring_layout(g, seed=7)
    assert np.allclose(a, b) and np.isfinite(a).all()
