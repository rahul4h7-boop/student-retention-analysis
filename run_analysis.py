"""Cohort structure in science-program retention: Mapper + a transparent predictive baseline.

Research questions
  Q1  How much of a program's retention signal is visible from first-term engagement alone?
  Q2  Does a topological view (Mapper) reveal cohort subgroups that program-level averages and
      flat clustering hide?
  Q3  Are those subgroups stable under resampling, or an artifact of the parameters?
  Q4  Where is a model's error concentrated, and across which student groups?

Everything is reported per cohort or per group; no per-student score is written out.

Usage:  python run_analysis.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from retention.data import ACADEMIC_COLS, SECOND_TERM_COLS, load, outcome_table, stem
from retention.mapper import connected_components, mapper, spring_layout

OUT = Path("outputs"); FIG = OUT / "figures"
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# diverging red<->blue with a gray midpoint, per the validated reference palette
DIV = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f59a9b", "#c42b2c"])
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
})

FEATURES = ACADEMIC_COLS + ["pass_rate_1st", "no_eval_frac_1st"]


def fit_eval(X, y, groups, name, seed=0):
    """Grouped CV by program, so a model is never tested on a program it was tuned on."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06,
                                                            min_samples_leaf=40, l2_regularization=1.0,
                                                            random_state=seed),
    }
    out = {}
    for mname, m in models.items():
        p = cross_val_predict(m, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
        out[mname] = {"proba": p, "auc": float(roc_auc_score(y, p)),
                      "auprc": float(average_precision_score(y, p)),
                      "brier": float(brier_score_loss(y, p)), "base_rate": float(y.mean())}
        print(f"  {name:22s} {mname:20s} AUC {out[mname]['auc']:.3f}  AUPRC {out[mname]['auprc']:.3f}  Brier {out[mname]['brier']:.3f}")
    return out


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    sd = stem(df)
    res = {"data": {"students_total": int(len(df)), "students_stem": int(len(sd)),
                    "programs_stem": int(sd.course_name.nunique()),
                    "left_rate_stem": float(sd.left.mean()), "left_rate_other": float(df[~df.is_stem].left.mean())}}
    print(f"{len(df):,} students; {len(sd):,} in {sd.course_name.nunique()} science/health/tech programs")
    outcome_table(df).to_csv(OUT / "program_outcomes.csv")

    # ---- Q1: how far does first-term engagement go? ------------------------------------
    print("Q1 — predictive baselines (grouped CV by program):")
    y = sd.left.values
    groups = sd.course_name.values
    res["q1"] = {}
    for label, cols in [("admission only", ["Admission grade", "Previous qualification (grade)"]),
                        ("first term", FEATURES),
                        ("first + second term", FEATURES + SECOND_TERM_COLS + ["grade_change", "pass_rate_2nd"])]:
        r = fit_eval(sd[cols].values, y, groups, label)
        res["q1"][label] = {k: {m: v for m, v in d.items() if m != "proba"} for k, d in r.items()}
        if label == "first term":
            proba_first = r["Gradient boosting"]["proba"]

    # ---- Q2: Mapper on first-term engagement -------------------------------------------
    print("Q2 — Mapper graph ...")
    Xs = StandardScaler().fit_transform(sd[FEATURES].values)
    pca = PCA(n_components=2, random_state=0).fit(Xs)
    lens = pca.transform(Xs)                      # 2-D lens: the dominant axes of engagement
    res["q2_lens_explained_variance"] = pca.explained_variance_ratio_[:2].round(3).tolist()
    g = mapper(Xs, lens, n_bins=(6, 4), overlap=0.3, min_cluster=15, gap_percentile=25)
    comps = connected_components(g)
    node_left = g.node_mean(y.astype(float))
    sizes = g.node_sizes()
    res["q2"] = {"n_nodes": g.n_nodes, "n_edges": len(g.edges), "n_components": len(comps),
                 "coverage": round(g.coverage(len(sd)), 3),
                 "node_left_rate_min": float(node_left.min()), "node_left_rate_max": float(node_left.max()),
                 "cohort_left_rate": float(y.mean()), "params": {k: str(v) for k, v in g.params.items()}}
    print(f"  {g.n_nodes} nodes, {len(g.edges)} edges, {len(comps)} components; "
          f"node leaving rate spans {node_left.min():.0%}–{node_left.max():.0%} (cohort {y.mean():.0%})")

    # flat-clustering comparison: can k-means separate outcomes as sharply?
    res["q2_flat_comparison"] = {}
    for k in (4, 8, 12):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xs)
        rates = pd.Series(y).groupby(km).mean()
        res["q2_flat_comparison"][f"kmeans_{k}"] = {"spread": float(rates.max() - rates.min()),
                                                   "min": float(rates.min()), "max": float(rates.max())}
    big = [n for n in range(g.n_nodes) if sizes[n] >= 15]
    res["q2_flat_comparison"]["mapper_nodes"] = {
        "spread": float(node_left[big].max() - node_left[big].min()),
        "min": float(node_left[big].min()), "max": float(node_left[big].max())}

    # Null model: shuffle each feature independently, destroying the joint structure but keeping
    # every marginal. If the real graph's outcome spread is no larger than the null's, the
    # "subgroups" are an artifact of the cover, not structure in the data.
    null_spread, null_nodes = [], []
    rng0 = np.random.default_rng(1)
    for _ in range(20):
        Xn = np.column_stack([rng0.permutation(Xs[:, j]) for j in range(Xs.shape[1])])
        ln = PCA(n_components=2, random_state=0).fit_transform(Xn)
        gn = mapper(Xn, ln, n_bins=(6, 4), overlap=0.3, min_cluster=15, gap_percentile=25)
        nl = gn.node_mean(y.astype(float)); k = gn.node_sizes() >= 15
        if k.any():
            null_spread.append(float(nl[k].max() - nl[k].min())); null_nodes.append(gn.n_nodes)
    obs = res["q2_flat_comparison"]["mapper_nodes"]["spread"]
    res["q2_null_model"] = {
        "observed_spread": obs, "null_spread_median": float(np.median(null_spread)),
        "null_spread_p95": float(np.percentile(null_spread, 95)),
        "null_nodes_median": float(np.median(null_nodes)),
        "p_value": float((np.sum(np.array(null_spread) >= obs) + 1) / (len(null_spread) + 1))}
    print(f"  null model: observed spread {obs:.2f} vs shuffled median "
          f"{np.median(null_spread):.2f} (p = {res['q2_null_model']['p_value']:.3f})")

    # ---- Q2b: describe the extreme nodes ------------------------------------------------
    hi = np.argsort(node_left - (sizes < 20) * 10)[-1]
    lo = np.argsort(node_left + (sizes < 20) * 10)[0]
    desc_cols = FEATURES + ["Age at enrollment", "Scholarship holder", "Debtor", "Tuition fees up to date"]
    prof = pd.DataFrame({
        "cohort": sd[desc_cols].mean(),
        f"node {hi} (highest leaving, n={sizes[hi]})": sd.iloc[g.nodes[hi]][desc_cols].mean(),
        f"node {lo} (lowest leaving, n={sizes[lo]})": sd.iloc[g.nodes[lo]][desc_cols].mean(),
    }).round(2)
    prof.to_csv(OUT / "node_profiles.csv")
    res["q2_extreme_nodes"] = {"highest": {"node": int(hi), "n": int(sizes[hi]), "left_rate": float(node_left[hi])},
                               "lowest": {"node": int(lo), "n": int(sizes[lo]), "left_rate": float(node_left[lo])}}

    # ---- Q3: stability under resampling --------------------------------------------------
    print("Q3 — stability over 20 bootstrap resamples ...")
    rng = np.random.default_rng(0)
    stab = []
    for b in range(20):
        idx = rng.choice(len(sd), size=int(0.8 * len(sd)), replace=False)
        gb_ = mapper(Xs[idx], lens[idx], n_bins=(6, 4), overlap=0.3, min_cluster=12, gap_percentile=25)
        nl = gb_.node_mean(y[idx].astype(float)); sz = gb_.node_sizes()
        keep = sz >= 12
        stab.append({"n_nodes": gb_.n_nodes, "n_components": len(connected_components(gb_)),
                     "spread": float(nl[keep].max() - nl[keep].min()) if keep.any() else np.nan})
    S = pd.DataFrame(stab)
    res["q3_stability"] = {"n_nodes_median": float(S.n_nodes.median()), "n_nodes_iqr": float(S.n_nodes.quantile(.75) - S.n_nodes.quantile(.25)),
                           "components_median": float(S.n_components.median()),
                           "spread_median": float(S.spread.median()), "spread_iqr": float(S.spread.quantile(.75) - S.spread.quantile(.25))}
    # parameter sensitivity grid
    grid = []
    for nb in [(5, 4), (6, 4), (8, 6)]:
        for ov in (0.2, 0.3, 0.45):
            gg = mapper(Xs, lens, n_bins=nb, overlap=ov, min_cluster=15, gap_percentile=25)
            nl = gg.node_mean(y.astype(float)); sz = gg.node_sizes()
            k = sz >= 15
            grid.append({"bins": f"{nb[0]}x{nb[1]}", "overlap": ov, "nodes": gg.n_nodes,
                         "components": len(connected_components(gg)),
                         "spread": float(nl[k].max() - nl[k].min()) if k.any() else np.nan})
    pd.DataFrame(grid).to_csv(OUT / "mapper_sensitivity.csv", index=False)
    res["q3_sensitivity"] = grid

    # ---- Q4: where the error sits -----------------------------------------------------
    print("Q4 — error audit ...")
    sd_a = sd.assign(p=proba_first)
    res["q4_error_by_group"] = {}
    for col, label in [("Scholarship holder", "scholarship holder"), ("Debtor", "has unpaid fees"),
                       ("Displaced", "displaced"), ("Gender", "gender code")]:
        tab = sd_a.groupby(col).apply(lambda t: pd.Series({
            "n": len(t), "left_rate": t.left.mean(), "mean_pred": t.p.mean(),
            "auc": roc_auc_score(t.left, t.p) if t.left.nunique() == 2 else np.nan,
            "calibration_gap": t.p.mean() - t.left.mean()}))
        res["q4_error_by_group"][label] = tab.round(3).to_dict("index")
    # per-program AUC: does one model serve every program equally?
    per_prog = sd_a.groupby("course_name").apply(lambda t: pd.Series({
        "n": len(t), "left_rate": t.left.mean(),
        "auc": roc_auc_score(t.left, t.p) if t.left.nunique() == 2 else np.nan}))
    per_prog.round(3).to_csv(OUT / "per_program_auc.csv")
    res["q4_per_program_auc"] = {"min": float(per_prog.auc.min()), "median": float(per_prog.auc.median()),
                                 "max": float(per_prog.auc.max())}
    # association between Mapper node membership and outcome, as a sanity test
    node_of = np.full(len(sd), -1)
    for ni in np.argsort(-sizes):            # assign each student to their largest node
        node_of[g.nodes[ni]] = ni
    ok = node_of >= 0
    ct = pd.crosstab(node_of[ok], y[ok])
    chi2, p, dof, _ = chi2_contingency(ct)
    res["q2_node_outcome_chi2"] = {"chi2": round(float(chi2), 1), "dof": int(dof), "p_value": float(p),
                                   "cramers_v": round(float(np.sqrt(chi2 / (ok.sum() * min(ct.shape[0] - 1, 1)))), 3)}

    res["runtime_seconds"] = round(time.time() - t0, 1)
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))

    print("Figures ...")
    fig_programs(df)
    fig_q1(res)
    fig_mapper(g, node_left, sizes, y)
    fig_lens(lens, y, pca)
    fig_stability(S, grid)
    fig_audit(res, sd_a)
    print(f"Done in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- figures

def fig_programs(df):
    t = outcome_table(df)
    fig, ax = plt.subplots(figsize=(8, 5))
    cols = [C["blue"] if s else "#b6d5f8" for s in t.stem]
    ax.barh(t.index, t.left_pct, color=cols, height=0.65)
    ax.axvline(df.left.mean() * 100, color=INK, lw=1, ls="--")
    ax.text(df.left.mean() * 100 + 0.6, -0.4, "all programs", fontsize=8, color=INK)
    for i, (v, n) in enumerate(zip(t.left_pct, t.students)):
        ax.text(v + 0.6, i, f"{v:.0f}%  (n={n})", va="center", fontsize=8, color=INK2)
    ax.invert_yaxis(); ax.set_xlim(0, t.left_pct.max() * 1.3); ax.grid(axis="y", visible=False)
    ax.set_xlabel("students who left the program (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=C["blue"]), plt.Rectangle((0, 0), 1, 1, color="#b6d5f8")]
    ax.legend(handles, ["science / health / tech", "other programs"], fontsize=8, loc="lower right")
    ax.set_title("Leaving rates differ more within science programs than between fields", color=INK)
    fig.savefig(FIG / "fig1_program_outcomes.png"); plt.close(fig)


def fig_q1(res):
    labels = list(res["q1"]); models = ["Logistic regression", "Gradient boosting"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(labels)); w = 0.36
    for k, (m, col, mk) in enumerate(zip(models, [C["blue"], C["aqua"]], ["o", "^"])):
        v = [res["q1"][l][m]["auc"] for l in labels]
        ax.bar(x + (k - 0.5) * (w + 0.02), v, w, color=col, label=m)
        for xi, vi in zip(x + (k - 0.5) * (w + 0.02), v):
            ax.text(xi, vi + 0.012, f"{vi:.3f}", ha="center", fontsize=8, color=INK)
    ax.axhline(0.5, color=INK2, lw=1, ls=":"); ax.text(-0.45, 0.515, "chance", fontsize=8, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("AUC (grouped CV by program)"); ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="x", visible=False)
    ax.set_title("What information the retention signal actually comes from", color=INK)
    fig.savefig(FIG / "fig2_information_sources.png"); plt.close(fig)


def fig_mapper(g, node_left, sizes, y, jaccard_min=0.15):
    """Nodes drawn at their mean lens position — for a 2-D lens this is far more readable than a
    force layout, and the axes keep their meaning. Only edges above a Jaccard threshold are drawn;
    the weak ones are an artifact of the overlapping cover and make the graph a hairball."""
    pos = np.array([g.lens[ix].mean(0) for ix in g.nodes])
    sets = [set(ix.tolist()) for ix in g.nodes]
    strong = [(i, j, len(sets[i] & sets[j]) / len(sets[i] | sets[j])) for i, j, _ in g.edges]
    strong = [e for e in strong if e[2] >= jaccard_min]
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    for i, j, w in strong:
        ax.plot(*zip(pos[i], pos[j]), color="#cfcfcf", lw=0.5 + 3.0 * w, zorder=1, solid_capstyle="round")
    s = 60 + 900 * sizes / sizes.max()
    sc = ax.scatter(pos[:, 0], pos[:, 1], s=s, c=node_left, cmap=DIV, vmin=0, vmax=1,
                    edgecolors="#ffffff", linewidths=1.8, zorder=2)
    # label the extremes with offset callouts, so crowded nodes in the core stay legible
    order = np.argsort(node_left)
    for n, (dx, dy) in zip([order[-1], order[-2], order[0]], [(18, 16), (18, -18), (-26, -30)]):
        ax.annotate(f"{node_left[n]:.0%} left\nn={sizes[n]}", pos[n], textcoords="offset points",
                    xytext=(dx, dy), fontsize=7.5, color=INK, ha="left" if dx > 0 else "right",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=0, shrinkB=4), zorder=3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label(f"share of the node who left (cohort average {y.mean():.0%})")
    ax.set_xlabel("engagement axis 1"); ax.set_ylabel("engagement axis 2"); ax.grid(False)
    ax.set_title(f"Mapper graph of first-term engagement — {g.n_nodes} nodes, "
                 f"{len(strong)} of {len(g.edges)} links shown (Jaccard ≥ {jaccard_min})\n"
                 f"nodes placed at their mean lens position; size = students", color=INK, fontsize=10)
    fig.savefig(FIG / "fig3_mapper_graph.png"); plt.close(fig)


def fig_lens(lens, y, pca):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for v, lab, col, mk in [(0, "stayed / graduated", C["blue"], "o"), (1, "left the program", C["orange"], "^")]:
        m = y == v
        ax.scatter(lens[m, 0], lens[m, 1], s=7, color=col, marker=mk, alpha=0.4, linewidths=0, label=lab)
    ax.set_xlabel(f"engagement axis 1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
    ax.set_ylabel(f"axis 2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.legend(fontsize=8, markerscale=2.2, loc="upper right")
    ax.set_title("The two outcome groups overlap heavily in the lens plane", color=INK, fontsize=10)
    ax = axes[1]
    load = pd.Series(pca.components_[0], index=FEATURES).sort_values()
    ax.barh(load.index, load.values, color=[C["orange"] if v < 0 else C["blue"] for v in load.values], height=0.6)
    ax.axvline(0, color=INK2, lw=1); ax.grid(axis="y", visible=False)
    ax.set_xlabel("loading on engagement axis 1"); ax.set_title("What axis 1 measures", color=INK, fontsize=10)
    fig.savefig(FIG / "fig4_lens.png"); plt.close(fig)


def fig_stability(S, grid):
    G = pd.DataFrame(grid)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    ax.hist(S.spread, bins=10, color=C["blue"], edgecolor="#ffffff", linewidth=0.6)
    ax.axvline(S.spread.median(), color=INK, lw=1.5)
    ax.set_xlabel("spread in node leaving rate (max − min)"); ax.set_ylabel("resamples")
    ax.set_title(f"20 bootstrap resamples (80%): median spread {S.spread.median():.0%}", color=INK, fontsize=10)
    ax = axes[1]
    for ov, col, mk in zip(sorted(G.overlap.unique()), [C["blue"], C["aqua"], C["yellow"]], ["o", "^", "D"]):
        sub = G[G.overlap == ov]
        ax.plot(sub.bins, sub.spread, color=col, marker=mk, ms=7, label=f"overlap {ov:.2f}")
    ax.set_ylabel("spread in node leaving rate"); ax.set_xlabel("cover resolution (bins)")
    ax.legend(fontsize=8); ax.set_ylim(bottom=0)
    ax.set_title("Parameter sensitivity", color=INK, fontsize=10)
    fig.savefig(FIG / "fig5_stability.png"); plt.close(fig)


def fig_audit(res, sd_a):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    d = pd.DataFrame(res["q4_error_by_group"]["scholarship holder"]).T
    groups, offs = [], []
    for label, tab in res["q4_error_by_group"].items():
        for lvl, v in tab.items():
            if v["n"] >= 60 and not np.isnan(v["auc"]):
                groups.append(f"{label} = {lvl}"); offs.append(v["calibration_gap"])
    o = np.argsort(offs)
    ax.barh([groups[i] for i in o], [offs[i] for i in o],
            color=[C["orange"] if offs[i] < 0 else C["blue"] for i in o], height=0.6)
    ax.axvline(0, color=INK, lw=1); ax.grid(axis="y", visible=False)
    ax.set_xlabel("predicted − actual leaving rate"); ax.tick_params(labelsize=8)
    ax.set_title("Calibration gap by student group", color=INK, fontsize=10)
    ax = axes[1]
    q = pd.qcut(sd_a.p, 10, labels=False, duplicates="drop")
    tab = sd_a.groupby(q).agg(pred=("p", "mean"), actual=("left", "mean"), n=("left", "size"))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="perfect calibration")
    ax.plot(tab.pred, tab.actual, color=C["blue"], marker="o", ms=7, label="gradient boosting (first term)")
    ax.set_xlabel("predicted leaving rate (decile mean)"); ax.set_ylabel("observed leaving rate")
    ax.legend(fontsize=8, loc="upper left"); ax.set_title("Calibration by decile", color=INK, fontsize=10)
    fig.savefig(FIG / "fig6_error_audit.png"); plt.close(fig)


if __name__ == "__main__":
    main()
