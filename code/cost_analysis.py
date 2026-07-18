"""cost_analysis.py - BCa bootstrap CIs + Friedman/Nemenyi critical-difference
analysis over cost_chunk.py outputs (SoftMCC_Cost). No fabricated numbers.

Cost-selection evaluation:
  results/cost_A_summary.csv   per metric: mean selection regret (oracle - selected
                               net benefit), summarized over dataset-level means
  results/cost_A_friedman.txt  Friedman over regimes on mean regret + Nemenyi CD
  figs/fig1_cost_selection.png mean regret with BCa CIs (lower=better)

Reference-prevalence stability evaluation:
  results/cost_B_summary.csv   per metric: mean Kendall's W across prevalence grid,
                               summarized over dataset-level means
  results/cost_B_friedman.txt  Friedman over regimes on mean W + Nemenyi CD
  figs/fig2_prevalence_stability.png mean W with BCa CIs (higher=better)
  figs/fig3_critical_difference.png  two-panel CD diagram (regret, stability)
"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.environ.get("SOFTMCC_RESULTS_DIR", os.path.join(HERE, "..", "results")))
FIGS = os.path.abspath(os.environ.get("SOFTMCC_FIGS_DIR", os.path.join(HERE, "..", "..", "manuscript", "figs")))
os.makedirs(FIGS, exist_ok=True)
RNG = np.random.default_rng(42)
B = 2000

METRICS = ["csSoftMCC", "piMCC", "SoftMCC", "MCC_05", "F1_05", "AUROC", "AUPRC", "Brier_neg"]
PRETTY = {"csSoftMCC": "cs-SoftMCC", "piMCC": "$\\pi$-MCC", "SoftMCC": "SoftMCC",
          "MCC_05": "MCC@0.5", "F1_05": "F1@0.5", "AUROC": "AUROC",
          "AUPRC": "AUPRC", "Brier_neg": "Brier"}
# Demsar (2006) two-tailed Nemenyi q_alpha at 0.05
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def bca_ci(data, stat_fn, B=B, alpha=0.05):
    data = list(data)
    n = len(data)
    theta_hat = stat_fn(data)
    boots = np.array([stat_fn([data[i] for i in RNG.integers(0, n, n)]) for _ in range(B)])
    boots = boots[~np.isnan(boots)]
    if len(boots) == 0:
        return np.nan, np.nan
    prop = np.mean(boots < theta_hat)
    prop = min(max(prop, 1.0 / (len(boots) + 1)), 1 - 1.0 / (len(boots) + 1))
    z0 = norm.ppf(prop)
    jack = np.array([stat_fn([data[j] for j in range(n) if j != i]) for i in range(n)])
    jm = jack.mean()
    num = np.sum((jm - jack) ** 3); den = 6.0 * (np.sum((jm - jack) ** 2) ** 1.5)
    a = 0.0 if den == 0 else num / den

    def adj(q):
        z = norm.ppf(q)
        return norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    lo = np.percentile(boots, 100 * adj(alpha / 2))
    hi = np.percentile(boots, 100 * adj(1 - alpha / 2))
    return lo, hi


def cliffs_delta(a, b):
    a = np.asarray(a); b = np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def friedman_block(lines, values_by_metric, datasets, label, higher_better):
    k, N = len(METRICS), len(datasets)
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6.0 * N))
    mat = np.array([values_by_metric[m] for m in METRICS])  # k x N
    stat, p = friedmanchisquare(*[mat[i] for i in range(k)])
    sign = -1 if higher_better else 1
    rank_mat = np.array([pd.Series(sign * mat[:, j]).rank().values for j in range(N)]).T
    mean_ranks = rank_mat.mean(axis=1)
    lines.append(f"[{label}] Friedman chi2={stat:.3f} p={p:.4g}  (k={k}, N={N}); "
                 f"Nemenyi CD(0.05)={cd:.3f}")
    for m, r in sorted(zip(METRICS, mean_ranks), key=lambda t: t[1]):
        lines.append(f"    {m:12s} mean rank {r:.3f}")
    return mean_ranks, cd


def main():
    A = pd.read_csv(os.path.join(RESULTS, "cost_A_selection.csv"))
    Bdf = pd.read_csv(os.path.join(RESULTS, "cost_B_prevdrift.csv"))
    datasets = sorted(A.dataset.unique())
    linesA, linesB = [], []

    # ===== Cost-selection evaluation: selection regret =====
    rowsA = []
    base = (
        A[A.metric == "csSoftMCC"]
        .groupby("dataset")["regret"]
        .mean()
        .reindex(datasets)
    )
    for m in METRICS:
        sub = A[A.metric == m]
        vals = sub.groupby("dataset")["regret"].mean().reindex(datasets).values
        lo, hi = bca_ci(list(vals), lambda d: float(np.mean(d)))
        # paired diff cs-SoftMCC - baseline at the regime level
        # (negative = cs-SoftMCC lower regret = better)
        comp = sub.groupby("dataset")["regret"].mean().reindex(datasets)
        a_, b_ = base.align(comp, join="inner")
        diffs = (a_ - b_).values
        if m == "csSoftMCC" or np.allclose(diffs, 0):
            wp, cd_eff = 1.0, 0.0
        else:
            try:
                _, wp = wilcoxon(diffs)
            except Exception:
                wp = np.nan
            cd_eff = cliffs_delta(a_.values, b_.values)
        rowsA.append({"metric": m, "mean_regret": float(np.mean(vals)),
                      "bca_lo": lo, "bca_hi": hi,
                      "vs_cs_wilcoxon_p": wp, "vs_cs_cliffs_delta": cd_eff})
    sumA = pd.DataFrame(rowsA).sort_values("mean_regret")
    sumA.to_csv(os.path.join(RESULTS, "cost_A_summary.csv"), index=False)

    # Friedman on per-regime mean regret (lower better).
    Apiv = A.pivot_table(index="metric", columns="dataset", values="regret", aggfunc="mean")
    Avals = {m: Apiv.loc[m, datasets].values for m in METRICS}
    ranks_A, cd_A = friedman_block(linesA, Avals, datasets, "Cost-selection regret",
                                   higher_better=False)
    with open(os.path.join(RESULTS, "cost_A_friedman.txt"), "w") as f:
        f.write("\n".join(linesA) + "\n")

    # ===== Reference-prevalence stability =====
    rowsB = []
    baseB = (
        Bdf[Bdf.metric == "piMCC"]
        .groupby("dataset")["kendalls_w"]
        .mean()
        .reindex(datasets)
    )
    for m in METRICS:
        sub = Bdf[Bdf.metric == m]
        vals = sub.groupby("dataset")["kendalls_w"].mean().reindex(datasets).values
        lo, hi = bca_ci(list(vals), lambda d: float(np.mean(d)))
        comp = sub.groupby("dataset")["kendalls_w"].mean().reindex(datasets)
        a_, b_ = baseB.align(comp, join="inner")
        diffs = (a_ - b_).values  # pi-MCC - baseline (positive = pi-MCC more stable)
        if m == "piMCC" or np.allclose(diffs, 0):
            wp, cd_eff = 1.0, 0.0
        else:
            try:
                _, wp = wilcoxon(diffs)
            except Exception:
                wp = np.nan
            cd_eff = cliffs_delta(a_.values, b_.values)
        rowsB.append({"metric": m, "mean_kendalls_w": float(np.mean(vals)),
                      "bca_lo": lo, "bca_hi": hi,
                      "vs_pi_wilcoxon_p": wp, "vs_pi_cliffs_delta": cd_eff})
    sumB = pd.DataFrame(rowsB).sort_values("mean_kendalls_w", ascending=False)
    sumB.to_csv(os.path.join(RESULTS, "cost_B_summary.csv"), index=False)

    Bpiv = Bdf.pivot_table(index="metric", columns="dataset", values="kendalls_w", aggfunc="mean")
    Bvals = {m: Bpiv.loc[m, datasets].values for m in METRICS}
    ranks_B, cd_B = friedman_block(linesB, Bvals, datasets, "Reference-prevalence stability",
                                   higher_better=True)
    with open(os.path.join(RESULTS, "cost_B_friedman.txt"), "w") as f:
        f.write("\n".join(linesB) + "\n")

    print("\n".join(linesA)); print(); print("\n".join(linesB))

    # ===== Figure 1: cost-selection regret bar with BCa CIs (lower=better) =====
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    order = sumA["metric"].tolist()
    means = sumA["mean_regret"].values
    lo = means - sumA["bca_lo"].values
    hi = sumA["bca_hi"].values - means
    colors = ["#2b6cb0" if m == "csSoftMCC" else "#a0aec0" for m in order]
    ax.bar(range(len(order)), means, yerr=[lo, hi], capsize=3, color=colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([PRETTY[m] for m in order], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Mean selection regret (net benefit)\nlower = better", fontsize=8)
    ax.set_title("Cost-sensitive model selection: regret with BCa 95% CI", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig1_cost_selection.png"), dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # ===== Figure 2: reference-prevalence stability bar with BCa CIs (higher=better) =====
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    order = sumB["metric"].tolist()
    means = sumB["mean_kendalls_w"].values
    lo = means - sumB["bca_lo"].values
    hi = sumB["bca_hi"].values - means
    colors = ["#2b6cb0" if m == "piMCC" else "#a0aec0" for m in order]
    ax.bar(range(len(order)), means, yerr=[lo, hi], capsize=3, color=colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([PRETTY[m] for m in order], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Mean Kendall's W across\nstatic prevalence grid (higher = better)", fontsize=8)
    ax.set_title("Reference-prevalence ranking stability: Kendall's W with BCa 95% CI", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig2_prevalence_stability.png"), dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # ===== Figure 3: two-panel CD diagram =====
    def cd_panel(ax, mean_ranks, cd, title):
        k = len(METRICS)
        order = np.argsort(mean_ranks)
        lo_, hi_ = 1, k
        ax.set_xlim(hi_ + 0.4, lo_ - 0.4); ax.set_ylim(-3.4, 2.3)
        ax.spines[["left", "right", "bottom"]].set_visible(False)
        ax.xaxis.set_ticks_position("top"); ax.set_xticks(range(1, k + 1))
        ax.tick_params(axis="x", labelsize=8); ax.set_yticks([])
        ax.plot([lo_, hi_], [1, 1], color="k", lw=1.2, clip_on=False)
        for t in range(1, k + 1):
            ax.plot([t, t], [1, 1.12], color="k", lw=1.0, clip_on=False)
        half = int(np.ceil(k / 2))
        for i, idx in enumerate(order):
            r = mean_ranks[idx]
            if i < half:
                xend, y = lo_ - 0.35, 0.45 - 0.5 * i; ha = "right"
            else:
                xend, y = hi_ + 0.35, 0.45 - 0.5 * (k - 1 - i); ha = "left"
            ax.plot([r, r], [1, y], color="k", lw=0.8)
            ax.plot([r, xend], [y, y], color="k", lw=0.8)
            ax.text(xend, y + 0.02, f" {PRETTY[METRICS[idx]]} ({r:.2f}) ",
                    ha=ha, va="bottom", fontsize=8)
        sr = np.sort(mean_ranks)
        cliques = []
        for i in range(k):
            grp = [j for j in range(k) if sr[j] - sr[i] <= cd and j >= i]
            if len(grp) > 1:
                cliques.append(grp)
        cliques = [g for g in cliques if not any(set(g) < set(h) for h in cliques if h != g)]
        for ci_, grp in enumerate(cliques):
            y = 0.78 - 0.20 * ci_
            ax.plot([sr[grp[0]] - 0.06, sr[grp[-1]] + 0.06], [y, y], color="k", lw=2.6,
                    solid_capstyle="round")
        ax.plot([lo_, lo_ + cd], [1.85, 1.85], color="k", lw=1.4)
        ax.plot([lo_, lo_], [1.78, 1.92], color="k", lw=1.2)
        ax.plot([lo_ + cd, lo_ + cd], [1.78, 1.92], color="k", lw=1.2)
        ax.text(lo_ + cd / 2, 1.95, f"CD = {cd:.2f}", ha="center", fontsize=8)
        ax.set_title(title, fontsize=9, pad=34)

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 6.4))
    cd_panel(axes[0], ranks_A, cd_A,
             f"(a) Cost-sensitive selection regret: mean ranks over {len(datasets)} regimes (lower=better)")
    cd_panel(axes[1], ranks_B, cd_B,
             f"(b) Reference-prevalence stability (Kendall's W): mean ranks over {len(datasets)} regimes")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig3_critical_difference.png"), dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("\nsaved figures to", FIGS)


if __name__ == "__main__":
    main()
