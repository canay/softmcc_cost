"""curve_analysis.py - Summary + figure for the decision-curve threshold sweep.

Reads results/cost_curve.csv. Per threshold t (over 9x12 blocks):
  - mean net benefit NB(t) of the model selected by each metric,
  - mean treat-all / treat-none / oracle reference curves,
  - threshold-integrated NB regret (oracle - selected, trapezoid over t).
Outputs:
  results/cost_curve_summary.csv
  results/cost_curve_report.txt
  figs/fig5_decision_curve.png
No fabricated numbers.
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.environ.get("SOFTMCC_RESULTS_DIR", os.path.join(HERE, "..", "results")))
FIGS = os.path.abspath(os.environ.get("SOFTMCC_FIGS_DIR", os.path.join(HERE, "..", "..", "manuscript", "figs")))
METRICS = ["csSoftMCC", "piMCC", "SoftMCC", "MCC_05", "F1_05", "AUROC", "AUPRC", "Brier_neg"]
PRETTY = {"csSoftMCC": "cs-SoftMCC", "piMCC": "pi-MCC", "SoftMCC": "SoftMCC",
          "MCC_05": "MCC@0.5", "F1_05": "F1@0.5", "AUROC": "AUROC",
          "AUPRC": "AUPRC", "Brier_neg": "Brier"}

df = pd.read_csv(os.path.join(RESULTS, "cost_curve.csv"))
ts = sorted(df.t.unique())
g = df.groupby("t")
mean_oracle = np.array([g.get_group(t)["nb_oracle"].mean() for t in ts])
mean_all = np.array([g.get_group(t)["nb_treat_all"].mean() for t in ts])
mean_none = np.zeros(len(ts))
mean_metric = {m: np.array([g.get_group(t)[f"nb_{m}"].mean() for t in ts]) for m in METRICS}

rows = []
for m in METRICS:
    regret_t = mean_oracle - mean_metric[m]
    area = float(np.trapezoid(regret_t, ts))
    rows.append({"metric": m, "auc_nb_regret": area,
                 **{f"nb_t{int(t*100):02d}": float(mean_metric[m][i]) for i, t in enumerate(ts)}})
summ = pd.DataFrame(rows).sort_values("auc_nb_regret")
summ.to_csv(os.path.join(RESULTS, "cost_curve_summary.csv"), index=False)

lines = ["Decision-curve threshold sweep. 9 evaluation regimes x 12 "
         "repeats. Vickers net benefit NB(t) of the model selected by each metric.",
         "Threshold-integrated NB regret (oracle - selected, trapezoid over t), lower=better:"]
for _, r in summ.iterrows():
    lines.append(f"    {r['metric']:12s} AUC(NB regret) = {r['auc_nb_regret']:.5f}")
lines.append("Lowest-regret metric at each threshold:")
for i, t in enumerate(ts):
    reg = {m: mean_oracle[i] - mean_metric[m][i] for m in METRICS}
    best = min(reg, key=reg.get)
    lines.append(f"    t={t:.2f}: {PRETTY[best]} (regret={reg[best]:.5f}; "
                 f"cs-SoftMCC regret={reg['csSoftMCC']:.5f})")
open(os.path.join(RESULTS, "cost_curve_report.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

fig, ax = plt.subplots(figsize=(6.6, 3.8))
best_bl = summ[summ.metric != "csSoftMCC"].iloc[0]["metric"]
ax.plot(ts, mean_oracle, "-", color="#1a202c", lw=1.6, label="oracle (best pool model)")
ax.plot(ts, mean_metric["csSoftMCC"], "-o", color="#2b6cb0", lw=2, ms=4, label="cs-SoftMCC selection")
ax.plot(ts, mean_metric[best_bl], "--s", color="#dd6b20", lw=1.5, ms=4,
        label=f"{PRETTY[best_bl]} selection (best baseline)")
ax.plot(ts, mean_all, ":", color="#e53e3e", lw=1.3, label="treat all")
ax.plot(ts, mean_none, ":", color="#718096", lw=1.3, label="treat none")
ax.set_xlabel("threshold probability $t$", fontsize=9)
ax.set_ylabel("Mean net benefit $NB(t)$\n(higher = better)", fontsize=9)
ax.set_title("Decision curve: net benefit of metric-selected models (9 regimes)", fontsize=9)
ax.legend(fontsize=7.5, frameon=False, loc="lower left"); ax.tick_params(labelsize=8)
ax.set_ylim(-0.06, mean_oracle.max() * 1.10 + 0.01)
ax.axhline(0.0, color="#cbd5e0", lw=0.6, zorder=0)
ax.annotate("treat all falls off-scale", xy=(0.55, -0.05), fontsize=7, color="#e53e3e")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig5_decision_curve.png"), dpi=300,
            bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("\nsaved figs/fig5_decision_curve.png")
