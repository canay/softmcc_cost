"""Generate the four manuscript figures for the limits-first SoftMCC study.

The script reads only checksum-backed canonical aggregates.  Figure 2 is
analytic; Figures 3--4 are direct renders of registered or explicitly marked
post-hoc summaries.  No model fitting or outcome selection occurs here.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/2026-08-26_codex_vps_scientific_redesign_v2/run/aggregate"
POSTHOC = ROOT / "experiments/2026-08-26_codex_vps_scientific_redesign_v2/posthoc_sensitivity_20260826_v2"
OUT = ROOT / "Information_Sciences/manuscript-r0/figs"

COLORS = {
    "raw": "#6E6E6E",
    "sigmoid": "#0072B2",
    "isotonic": "#D55E00",
    "shrink_0.50": "#009E73",
    "shrink_0.75": "#CC79A7",
}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.75,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def softmcc(q: np.ndarray, a: float, b: float) -> np.ndarray:
    m = q * a + (1.0 - q) * b
    return (a - b) * np.sqrt(q * (1.0 - q) / (m * (1.0 - m)))


def qstar(a: float, b: float) -> float:
    u = np.sqrt(b * (1.0 - b))
    v = np.sqrt(a * (1.0 - a))
    return float(u / (u + v))


def risk_bounds(t: np.ndarray, a: float, b: float, pi: float) -> tuple[np.ndarray, np.ndarray]:
    lower = pi * np.maximum(0.0, 1.0 - a / t) + (1.0 - pi) * np.maximum(
        0.0, (b - t) / (1.0 - t)
    )
    upper = pi * np.minimum(1.0, (1.0 - a) / (1.0 - t)) + (1.0 - pi) * np.minimum(
        1.0, b / t
    )
    return lower, upper


def figure2_theory() -> None:
    q = np.linspace(0.001, 0.999, 1200)
    examples = [
        (0.82, 0.10, "$(a,b)=(0.82,0.10)$", "#0072B2"),
        (0.68, 0.32, "$(a,b)=(0.68,0.32)$", "#D55E00"),
        (0.54, 0.08, "$(a,b)=(0.54,0.08)$", "#009E73"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.85))

    ax = axes[0]
    for a, b, label, color in examples:
        s = softmcc(q, a, b)
        qs = qstar(a, b)
        ax.plot(q, s, lw=1.9, color=color, label=label)
        ax.plot(qs, softmcc(np.array([qs]), a, b)[0], marker="o", ms=4.2, color=color)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.82)
    ax.set_xlabel("Reference prevalence $q$")
    ax.set_ylabel("Signed profile $S_q$")
    ax.set_title("A  Entire profile from two means", loc="left")
    ax.legend(frameon=False, loc="lower center")

    ax = axes[1]
    t = np.linspace(0.02, 0.98, 600)
    a, b, pi = 17 / 25, 8 / 25, 0.5
    lo, hi = risk_bounds(t, a, b, pi)
    ax.fill_between(t, lo, hi, color="#D9D9D9", label="Sharp identified set")
    ax.plot(t, lo, color="#4D4D4D", lw=1.4)
    ax.plot(t, hi, color="#4D4D4D", lw=1.4)
    ax.scatter([0.5, 0.5], [1 / 5, 8 / 25], s=31, marker="D", color=["#0072B2", "#D55E00"], zorder=4)
    ax.annotate("$A$: 0.20", (0.5, 0.20), xytext=(0.56, 0.14), arrowprops={"arrowstyle": "-", "color": "#0072B2"}, color="#0072B2")
    ax.annotate("$A'$: 0.32", (0.5, 0.32), xytext=(0.56, 0.36), arrowprops={"arrowstyle": "-", "color": "#D55E00"}, color="#D55E00")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("Decision threshold $t$")
    ax.set_ylabel("Symmetric classification error")
    ax.set_title("B  Same profile, different decisions", loc="left")
    ax.legend(frameon=False, loc="upper center")

    fig.tight_layout(w_pad=2.0)
    save(fig, "fig2_exact_geometry")


def figure3_calibration() -> None:
    registered = pd.read_csv(RUN / "rank_collapse_dataset_summary.csv")
    common = pd.read_csv(POSTHOC / "rank_tau_complete_case_dataset.csv")
    placebo = pd.read_csv(POSTHOC / "monotone_placebo_dataset.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.0))
    ax = axes[0]
    for treatment in ["raw", "sigmoid", "isotonic"]:
        d = registered.loc[registered.calibration == treatment].sort_values("q")
        x = d.q.to_numpy(float)
        med = d["median"].to_numpy(float)
        q25 = d.q25.to_numpy(float)
        q75 = d.q75.to_numpy(float)
        ax.plot(x, med, color=COLORS[treatment], lw=1.8, label=treatment.capitalize())
        ax.fill_between(x, q25, q75, color=COLORS[treatment], alpha=0.13, linewidth=0)
    ax.axhline(1.0, color="#222222", lw=0.8, ls="--")
    ax.set_xlim(0.01, 0.99)
    ax.set_ylim(-0.45, 1.03)
    ax.set_xlabel("Reference prevalence $q$")
    ax.set_ylabel("Kendall $\tau$ with reverse-Brier ranking")
    ax.set_title("A  Registered audit (median and IQR)", loc="left")
    ax.legend(frameon=False, ncol=3, loc="lower right")

    ax = axes[1]
    order = ["raw", "shrink_0.75", "shrink_0.50", "isotonic", "sigmoid"]
    labels = ["Raw", "Shrink .75", "Shrink .50", "Isotonic", "Sigmoid"]
    combined = pd.concat(
        [
            placebo.loc[placebo.treatment.isin(["raw", "shrink_0.50", "shrink_0.75"])],
            common.loc[common.treatment.isin(["isotonic", "sigmoid"])],
        ],
        ignore_index=True,
    )
    rng = np.random.default_rng(26082026)
    for i, treatment in enumerate(order):
        vals = combined.loc[combined.treatment == treatment, "mean_tau"].to_numpy(float)
        jitter = rng.uniform(-0.075, 0.075, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=19, alpha=0.78, color=COLORS[treatment], edgecolor="white", linewidth=0.35)
        ax.plot([i - 0.18, i + 0.18], [np.median(vals)] * 2, color="#111111", lw=1.6)
    ax.set_xticks(range(len(order)), labels, rotation=24, ha="right")
    ax.set_ylim(-0.55, 1.03)
    ax.set_ylabel("Dataset-level mean Kendall $\tau$")
    ax.set_title("B  Common-model sensitivity (post-hoc)", loc="left")
    ax.text(0.02, 0.03, "Dots: 12 datasets; bars: medians", transform=ax.transAxes, fontsize=7.8, color="#555555")

    fig.tight_layout(w_pad=1.8)
    save(fig, "fig3_calibration_rank_collapse")


def figure4_decision_limits() -> None:
    widths = pd.read_csv(RUN / "risk_width_dataset.csv")
    matches = pd.read_csv(POSTHOC / "near_match_maximum_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.0))
    ax = axes[0]
    order = ["raw", "sigmoid", "isotonic"]
    rng = np.random.default_rng(26082026)
    for i, treatment in enumerate(order):
        vals = widths.loc[widths.calibration == treatment, "median_risk_width"].to_numpy(float)
        jitter = rng.uniform(-0.08, 0.08, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=22, alpha=0.80, color=COLORS[treatment], edgecolor="white", linewidth=0.35)
        ax.plot([i - 0.19, i + 0.19], [np.median(vals)] * 2, color="#111111", lw=1.7)
    ax.set_xticks(range(3), [x.capitalize() for x in order])
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("Median sharp error-interval width at $t=0.5$")
    ax.set_title("A  Profile-conditioned uncertainty", loc="left")

    ax = axes[1]
    x = matches.tolerance.to_numpy(float)
    y_med = matches.median_dataset_max_error_difference.to_numpy(float)
    y_max = matches.maximum_dataset_max_error_difference.to_numpy(float)
    ax.plot(x, y_max, marker="o", color="#D55E00", lw=1.8, label="Maximum across datasets")
    ax.plot(x, y_med, marker="s", color="#0072B2", lw=1.8, label="Median dataset maximum")
    ax.axhline(3 / 25, color="#222222", lw=1.0, ls="--", label="Exact counterexample gap")
    for xi, n in zip(x, matches.total_matched_pairs.astype(int)):
        ax.text(xi, 0.004, f"{n} pairs", ha="center", va="bottom", fontsize=7.2, color="#555555")
    ax.set_xlim(0.0015, 0.011)
    ax.set_ylim(0, 0.135)
    ax.set_xlabel("Near-match tolerance in $(a,b)$")
    ax.set_ylabel("Absolute error difference at $t=0.5$")
    ax.set_title("B  Near-matched empirical profiles", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)

    fig.tight_layout(w_pad=1.8)
    save(fig, "fig4_decision_nonidentification")


def main() -> None:
    style()
    figure2_theory()
    figure3_calibration()
    figure4_decision_limits()


if __name__ == "__main__":
    main()
