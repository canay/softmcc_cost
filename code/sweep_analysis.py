"""sweep_analysis.py - Summaries + figure for the cost-ratio sensitivity sweep.

Reads results/cost_sweep.csv (9 evaluation regimes x 12 repeats x 5 ratios x 8 metrics).
Per cost ratio r:
  - mean selection regret of cs-SoftMCC and of each baseline (over 108 blocks),
  - paired Wilcoxon of cs-SoftMCC vs the best-performing cost-agnostic baseline
    at that r, and vs SoftMCC (its r=1 reduction control),
  - per-block win/tie/loss of cs-SoftMCC vs SoftMCC.
Outputs:
  results/cost_sweep_summary.csv
  results/cost_sweep_report.txt
  figs/fig4_cost_ratio_sweep.png  (cs-SoftMCC vs best baseline vs SoftMCC by r)
No fabricated numbers.
"""
import os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.environ.get("SOFTMCC_RESULTS_DIR", os.path.join(HERE, "..", "results")))
FIGS = os.path.abspath(os.environ.get("SOFTMCC_FIGS_DIR", os.path.join(HERE, "..", "..", "manuscript", "figs")))
BASELINES = ["piMCC", "SoftMCC", "MCC_05", "F1_05", "AUROC", "AUPRC", "Brier_neg"]
PRETTY = {"csSoftMCC": "cs-SoftMCC", "piMCC": "pi-MCC", "SoftMCC": "SoftMCC",
          "MCC_05": "MCC@0.5", "F1_05": "F1@0.5", "AUROC": "AUROC",
          "AUPRC": "AUPRC", "Brier_neg": "Brier"}

df = pd.read_csv(os.path.join(RESULTS, "cost_sweep.csv"))
ratios = sorted(df.ratio.unique())
rows, lines = [], []
cs_by_r, bestbl_by_r, soft_by_r = [], [], []
soft_p_by_r = []

for r in ratios:
    d = df[df.ratio == r]
    piv = d.pivot_table(index=["dataset", "repeat"], columns="metric", values="regret")
    cs = piv["csSoftMCC"].values
    mean_cs = float(np.mean(cs))
    # best cost-agnostic baseline at this r = lowest mean regret
    bl_means = {b: float(piv[b].mean()) for b in BASELINES}
    best_bl = min(bl_means, key=bl_means.get)
    mean_best = bl_means[best_bl]
    # Wilcoxon cs vs best baseline (paired over blocks)
    diff_best = cs - piv[best_bl].values
    try:
        _, p_best = wilcoxon(diff_best) if not np.allclose(diff_best, 0) else (0.0, 1.0)
    except Exception:
        p_best = np.nan
    # cs vs SoftMCC (control: identical at r=1)
    soft = piv["SoftMCC"].values
    diff_soft = cs - soft
    max_abs_soft = float(np.max(np.abs(diff_soft)))
    try:
        _, p_soft = wilcoxon(diff_soft) if not np.allclose(diff_soft, 0) else (0.0, 1.0)
    except Exception:
        p_soft = np.nan
    wins = int(np.sum(cs < soft - 1e-12)); ties = int(np.sum(np.abs(diff_soft) <= 1e-12))
    losses = int(np.sum(cs > soft + 1e-12))
    rows.append({"ratio": r, "mean_regret_csSoftMCC": mean_cs,
                 "best_baseline": best_bl, "mean_regret_best_baseline": mean_best,
                 "wilcoxon_p_vs_best": p_best,
                 "mean_regret_SoftMCC": float(np.mean(soft)),
                 "wilcoxon_p_vs_SoftMCC": p_soft,
                 "max_abs_diff_vs_SoftMCC": max_abs_soft,
                 "cs_win_vs_soft": wins, "cs_tie_vs_soft": ties, "cs_loss_vs_soft": losses})
    cs_by_r.append(mean_cs); bestbl_by_r.append(mean_best); soft_by_r.append(float(np.mean(soft)))
    soft_p_by_r.append(p_soft)
    lines.append(f"r={r:>4.0f}: cs-SoftMCC regret={mean_cs:.5f}  "
                 f"best baseline={PRETTY[best_bl]} ({mean_best:.5f}, Wilcoxon p={p_best:.3g})  "
                 f"SoftMCC={np.mean(soft):.5f} (p={p_soft:.3g}, maxdiff={max_abs_soft:.2e}, "
                 f"win/tie/loss vs SoftMCC={wins}/{ties}/{losses})")

summ = pd.DataFrame(rows)
valid = summ["wilcoxon_p_vs_SoftMCC"].notna() & (summ["ratio"] != 1)
ranked = summ.loc[valid, "wilcoxon_p_vs_SoftMCC"].sort_values()
holm = {}
prev = 0.0
m = len(ranked)
for i, (idx, p) in enumerate(ranked.items()):
    adj = max(prev, min(1.0, (m - i) * float(p)))
    holm[idx] = adj
    prev = adj
summ["holm_p_vs_SoftMCC_nontrivial_ratios"] = np.nan
for idx, adj in holm.items():
    summ.loc[idx, "holm_p_vs_SoftMCC_nontrivial_ratios"] = adj
summ.to_csv(os.path.join(RESULTS, "cost_sweep_summary.csv"), index=False)
hdr = ("Cost-ratio sensitivity sweep. 9 evaluation regimes x 12 repeats "
       "= 108 blocks per ratio. Regret = oracle_nb - selected_nb, lower=better.\n"
       "r=1 is a control: cs-SoftMCC must equal SoftMCC exactly (Proposition P2).\n"
       "Holm-adjusted p-values are computed over nontrivial ratios for cs-SoftMCC "
       "vs SoftMCC.\n")
for _, r in summ.iterrows():
    if not np.isnan(r.get("holm_p_vs_SoftMCC_nontrivial_ratios", np.nan)):
        lines.append(f"    Holm adjusted p vs SoftMCC at r={r['ratio']:.0f}: "
                     f"{r['holm_p_vs_SoftMCC_nontrivial_ratios']:.4g}")
open(os.path.join(RESULTS, "cost_sweep_report.txt"), "w").write(hdr + "\n".join(lines) + "\n")
print(hdr + "\n".join(lines))

# ---- figure: mean regret vs cost ratio ----
fig, ax = plt.subplots(figsize=(6.4, 3.6))
x = np.arange(len(ratios))
ax.plot(x, cs_by_r, "-o", color="#2b6cb0", lw=2, label="cs-SoftMCC")
ax.plot(x, bestbl_by_r, "--s", color="#dd6b20", lw=1.6, label="best cost-agnostic baseline")
ax.plot(x, soft_by_r, ":^", color="#718096", lw=1.4, label="SoftMCC (r=1 reduction)")
ax.set_xticks(x); ax.set_xticklabels([f"{int(r)}:1" for r in ratios])
ax.set_xlabel("cost ratio $c_{FN}{:}c_{FP}$", fontsize=9)
ax.set_ylabel("Mean selection regret\n(lower = better)", fontsize=9)
ax.set_title("Cost-ratio sensitivity of cost-sensitive selection (9 regimes)", fontsize=9)
ax.legend(fontsize=8, frameon=False); ax.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig4_cost_ratio_sweep.png"), dpi=300,
            bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("\nsaved figs/fig4_cost_ratio_sweep.png")
