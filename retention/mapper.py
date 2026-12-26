"""Mapper: the topological data analysis algorithm, implemented from scratch.

Mapper (Singh, Memoli & Carlsson 2007) summarizes a point cloud as a graph:

  1. a *lens* (filter) maps each student to one or two numbers;
  2. the lens range is covered by overlapping intervals;
  3. students in each interval are clustered **in the original feature space**;
  4. each cluster becomes a node; nodes sharing students are joined by an edge.

Because the intervals overlap, a student can sit in several nodes, so the graph can keep
structure that a hard partition (k-means, a decision-tree leaf) destroys: a branch means a
cohort splits into paths, a loop means two paths rejoin. This is the method Boyd, Lazar &
Moysey (2023, GSA Bulletin) brought into geoscience education research; here it is applied to
retention in science programs.

Only numpy/scipy are used, so the result is reproducible without a TDA library.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist


@dataclass
class MapperGraph:
    nodes: list[np.ndarray]                  # node -> indices of the students inside it
    edges: list[tuple[int, int, int]]        # (node a, node b, number of shared students)
    node_bin: list[tuple[int, ...]]          # which cover bin each node came from
    lens: np.ndarray                         # (n, d) lens values used
    params: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def node_sizes(self) -> np.ndarray:
        return np.array([len(ix) for ix in self.nodes])

    def node_mean(self, values: np.ndarray) -> np.ndarray:
        return np.array([np.mean(values[ix]) for ix in self.nodes])

    def coverage(self, n: int) -> float:
        return len(set().union(*[set(ix.tolist()) for ix in self.nodes])) / n if self.nodes else 0.0


def cover_intervals(v: np.ndarray, n_bins: int, overlap: float) -> list[tuple[float, float]]:
    """Equalized cover: bins hold equal numbers of points, then expand to overlap by `overlap`."""
    qs = np.quantile(v, np.linspace(0, 1, n_bins + 1))
    qs[0] -= 1e-9; qs[-1] += 1e-9
    out = []
    for i in range(n_bins):
        lo, hi = qs[i], qs[i + 1]
        pad = (hi - lo) * overlap / 2
        out.append((lo - pad, hi + pad))
    return out


def _cluster(X: np.ndarray, idx: np.ndarray, min_cluster: int, gap_percentile: float) -> list[np.ndarray]:
    """Single-linkage clustering with the cut height chosen from the edge-length distribution.

    Mapper's standard heuristic: cut the dendrogram where the merge distances show their first
    large gap, estimated here as a percentile of pairwise distances inside the bin.
    """
    if len(idx) < max(2, min_cluster):
        return [idx] if len(idx) >= min_cluster else []
    d = pdist(X[idx])
    if d.size == 0 or np.allclose(d, 0):
        return [idx]
    Z = linkage(d, method="single")
    height = np.percentile(d, gap_percentile)
    labels = fcluster(Z, t=height, criterion="distance")
    out = []
    for lab in np.unique(labels):
        members = idx[labels == lab]
        if len(members) >= min_cluster:
            out.append(members)
    return out


def mapper(
    X: np.ndarray,
    lens: np.ndarray,
    n_bins: int | tuple[int, int] = 12,
    overlap: float = 0.4,
    min_cluster: int = 12,
    gap_percentile: float = 22.0,
) -> MapperGraph:
    """X: (n, p) standardized features. lens: (n,) or (n, 2)."""
    lens = np.asarray(lens)
    if lens.ndim == 1:
        lens = lens[:, None]
    dims = lens.shape[1]
    bins = (n_bins,) * dims if isinstance(n_bins, int) else tuple(n_bins)
    covers = [cover_intervals(lens[:, d], bins[d], overlap) for d in range(dims)]

    nodes: list[np.ndarray] = []
    node_bin: list[tuple[int, ...]] = []
    grid = np.ndindex(*bins)
    for cell in grid:
        mask = np.ones(len(lens), dtype=bool)
        for d, bi in enumerate(cell):
            lo, hi = covers[d][bi]
            mask &= (lens[:, d] >= lo) & (lens[:, d] <= hi)
        idx = np.flatnonzero(mask)
        for members in _cluster(X, idx, min_cluster, gap_percentile):
            nodes.append(members); node_bin.append(cell)

    sets = [set(ix.tolist()) for ix in nodes]
    edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            shared = len(sets[i] & sets[j])
            if shared:
                edges.append((i, j, shared))
    return MapperGraph(nodes, edges, node_bin, lens,
                       {"n_bins": bins, "overlap": overlap, "min_cluster": min_cluster,
                        "gap_percentile": gap_percentile})


def spring_layout(g: MapperGraph, seed: int = 0, iterations: int = 400) -> np.ndarray:
    """Fruchterman-Reingold layout (small graphs, no networkx dependency)."""
    n = g.n_nodes
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1, 1, (n, 2))
    if n < 2:
        return pos
    A = np.zeros((n, n))
    for i, j, w in g.edges:
        A[i, j] = A[j, i] = w
    A = A / A.max()
    k = 1.0 / np.sqrt(n)
    for step in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=-1)
        safe = dist.copy(); np.fill_diagonal(safe, np.inf)      # no self-repulsion
        rep = (k ** 2 / safe ** 2)[..., None] * delta
        att = (A * dist / k)[..., None] * delta                  # A has a zero diagonal
        disp = (rep - att).sum(1)
        norm = np.linalg.norm(disp, axis=1, keepdims=True)
        temp = 0.1 * (1 - step / iterations) + 1e-3
        pos = pos + disp / np.maximum(norm, 1e-9) * np.minimum(norm, temp)
        pos -= pos.mean(0)
    span = np.abs(pos).max()
    return pos / span if span > 0 else pos


def connected_components(g: MapperGraph) -> list[list[int]]:
    seen, comps = set(), []
    adj: dict[int, list[int]] = {i: [] for i in range(g.n_nodes)}
    for i, j, _ in g.edges:
        adj[i].append(j); adj[j].append(i)
    for s in range(g.n_nodes):
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            u = stack.pop(); comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        comps.append(sorted(comp))
    return comps
