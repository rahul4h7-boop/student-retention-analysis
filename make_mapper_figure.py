"""Rebuild just the Mapper figure (seconds) without repeating the bootstrap and sensitivity runs."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from retention.data import load, stem
from retention.mapper import mapper
from run_analysis import FEATURES, fig_mapper

if __name__ == "__main__":
    sd = stem(load())
    y = sd.left.values
    Xs = StandardScaler().fit_transform(sd[FEATURES].values)
    lens = PCA(n_components=2, random_state=0).fit_transform(Xs)
    g = mapper(Xs, lens, n_bins=(6, 4), overlap=0.3, min_cluster=15, gap_percentile=25)
    fig_mapper(g, g.node_mean(y.astype(float)), g.node_sizes(), y)
    print("wrote outputs/figures/fig3_mapper_graph.png")
