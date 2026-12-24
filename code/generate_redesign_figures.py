"""Generate Figures 2 to 4 of the article. Figure 1 is a drawing without data.

The script reads only checksum-backed canonical aggregates.  Figure 2 is
analytic; Figures 3--4 are direct renders of registered or explicitly marked
post-hoc summaries.  No model fitting or outcome selection occurs here.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("SOFTMCC_WORK", ROOT / "work")).resolve()
RUN = WORK / "main_run/run/aggregate"
POSTHOC = ROOT / "results/posthoc_sensitivity_20260826_v2"
OUT = WORK / "figures"
# Every text artist is set at TEXT_PT points. The prime of A' is set as the full-size character U+2032 so that
# it does not shrink to a 0.7 superscript. Figure 4 carries the most labels per panel width.
TEXT_PT = 10.0
PRIME = chr(0x2032)
FIG4_TEXT_PT = 9.5

COLORS = {
    "raw": "#6E6E6E",
    "sigmoid": "#0072B2",
    "isotonic": "#D55E00",
    "shrink_0.50": "#009E73",
    "shrink_0.75": "#CC79A7",
}


def style(text_pt: float = TEXT_PT) -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": text_pt,
            "axes.titlesize": text_pt,
            "axes.titleweight": "normal",
            "axes.labelsize": text_pt,
            "legend.fontsize": text_pt,
            "xtick.labelsize": text_pt,
            "ytick.labelsize": text_pt,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.75,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT / f"{stem}.png",
        bbox_inches="tight",
        pad_inches=0.06,
        facecolor="white",
    )
    fig.savefig(
        OUT / f"{stem}.pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        facecolor="white",
    )
    plt.close(fig)


def add_panel_labels(fig: plt.Figure, axes: np.ndarray, labels: list[str], size: float = TEXT_PT) -> None:
    """Place restrained subfigure labels below the two plotting panels."""
    for ax, label in zip(axes, labels):
        box = ax.get_position()
        fig.text(
            box.x0 + box.width / 2.0,
            0.025,
            label,
            ha="center",
            va="bottom",
            fontsize=size,
            fontweight="normal",
            color="#222222",
        )


def keep_inside(fig: plt.Figure, ax: plt.Axes, texts: list, pad_pt: float = 2.0) -> None:
    """Shift each text horizontally so that it stays inside the axes (placement only; text and data unchanged)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = ax.get_window_extent(renderer)
    pad = pad_pt * fig.dpi / 72.0
    for text in texts:
        bb = text.get_window_extent(renderer)
        dx = max(0.0, box.x0 + pad - bb.x0) + min(0.0, box.x1 - pad - bb.x1)
        if dx:
            x_disp, y_disp = ax.transData.transform(text.get_position())
            text.set_x(ax.transData.inverted().transform((x_disp + dx, y_disp))[0])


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
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.25))

    ax = axes[0]
    for a, b, label, color in examples:
        s = softmcc(q, a, b)
        qs = qstar(a, b)
        ax.plot(q, s, lw=1.9, color=color, label=label)
        ax.plot(qs, softmcc(np.array([qs]), a, b)[0], marker="o", ms=4.2, color=color)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.82)
    ax.set_xlabel("Reference prevalence $q$")
    # Fixed ticks, so that the labels do not thin them out.
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Signed SoftMCC profile")
    ax.legend(frameon=False, loc="lower center", labelspacing=0.25, borderaxespad=0.2, handlelength=1.3, handletextpad=0.6)

    ax = axes[1]
    t = np.linspace(0.02, 0.98, 600)
    a, b, pi = 17 / 25, 8 / 25, 0.5
    lo, hi = risk_bounds(t, a, b, pi)
    ax.fill_between(t, lo, hi, color="#D9D9D9", label="Sharp identified set")
    ax.plot(t, lo, color="#4D4D4D", lw=1.4)
    ax.plot(t, hi, color="#4D4D4D", lw=1.4)
    ax.scatter([0.5, 0.5], [1 / 5, 8 / 25], s=31, marker="D", color=["#0072B2", "#D55E00"], zorder=4)
    ax.annotate("$A$: 0.20", (0.5, 0.20), xytext=(0.56, 0.14), arrowprops={"arrowstyle": "-", "color": "#0072B2"}, color="#0072B2")
    ax.annotate("$A$" + PRIME + ": 0.32", (0.5, 0.32), xytext=(0.56, 0.36), arrowprops={"arrowstyle": "-", "color": "#D55E00"}, color="#D55E00")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.75)
    # Fixed ticks, so that the labels do not thin them out.
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Decision threshold $t$")
    ax.set_ylabel("Symmetric classification error")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.77))

    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=2.0)
    add_panel_labels(
        fig,
        axes,
        ["(a) Entire profile from two means", "(b) Same profile, different decisions"],
    )
    save(fig, "fig2_exact_geometry")


def figure3_calibration() -> None:
    registered = pd.read_csv(RUN / "rank_collapse_dataset_summary.csv")
    common = pd.read_csv(POSTHOC / "rank_tau_complete_case_dataset.csv")
    placebo = pd.read_csv(POSTHOC / "monotone_placebo_dataset.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.2))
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
    # Fixed ticks, so that the labels do not thin them out.
    ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([-0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel(r"Kendall $\tau$-b with reverse-Brier ranking")
    ax.legend(frameon=False, ncol=3, loc="lower right", handlelength=0.9,
              columnspacing=0.7, handletextpad=0.35)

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
    # Fixed ticks, so that the labels do not thin them out.
    ax.set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel(r"Dataset-level mean Kendall $\tau$-b")
    ax.text(0.02, 0.03, "Dots: 12 datasets; bars: medians", transform=ax.transAxes, fontsize=TEXT_PT, color="#555555")

    # Every text artist at TEXT_PT (see TEXT_PT above).
    for text in fig.findobj(mpl.text.Text):
        text.set_fontsize(max(TEXT_PT, text.get_fontsize()))
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.8)
    add_panel_labels(
        fig,
        axes,
        ["(a) Prespecified audit (median and quartiles)", "(b) Common-model sensitivity (post-hoc)"],
    )
    for text in fig.texts:
        text.set_fontsize(TEXT_PT)
    save(fig, "fig3_calibration_rank_collapse")


def figure4_decision_limits() -> None:
    style(FIG4_TEXT_PT)
    widths = pd.read_csv(RUN / "risk_width_dataset.csv")
    matches = pd.read_csv(POSTHOC / "near_match_maximum_summary.csv")

    fig, axes = plt.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.8]}, figsize=(7.25, 3.2))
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
    # Fixed ticks, so that the labels do not thin them out.
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_ylabel("Median sharp error-interval" + "\n" + "width at $t=0.5$")

    ax = axes[1]
    x = matches.tolerance.to_numpy(float)
    y_med = matches.median_dataset_max_error_difference.to_numpy(float)
    y_max = matches.maximum_dataset_max_error_difference.to_numpy(float)
    ax.plot(x, y_max, marker="o", color="#D55E00", lw=1.8, label="Maximum across datasets")
    ax.plot(x, y_med, marker="s", color="#0072B2", lw=1.8, label="Median dataset maximum")
    ax.axhline(3 / 25, color="#222222", lw=1.0, ls="--", label="Exact gap in Example 1")
    counts = []
    for xi, n in zip(x, matches.total_matched_pairs.astype(int)):
        counts.append(ax.text(xi, 0.004, f"{n} pairs", ha="center", va="bottom", fontsize=FIG4_TEXT_PT, color="#555555"))
    ax.set_xlim(0.0015, 0.011)
    ax.set_ylim(0, 0.135)
    # Fixed ticks, so that the labels do not thin them out.
    ax.set_xticks([0.002, 0.004, 0.006, 0.008, 0.010])
    ax.set_yticks([0.0, 0.05, 0.10])
    ax.set_xlabel("Near-match tolerance in $(a,b)$")
    ax.set_ylabel("Absolute error difference" + "\n" + "at $t=0.5$")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02),
              borderaxespad=0.0, fontsize=FIG4_TEXT_PT)

    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.0)
    # The first and last pair counts would cross the panel edges; keep them inside.
    keep_inside(fig, ax, counts)
    add_panel_labels(
        fig,
        axes,
        ["(a) Profile-conditioned uncertainty", "(b) Near-matched empirical profiles"], FIG4_TEXT_PT,
    )
    save(fig, "fig4_decision_nonidentification")
    style()


def main() -> None:
    global OUT, RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="Figure output directory (default: work/figures).")
    parser.add_argument("--aggregate-dir", type=Path, default=RUN,
                        help="Directory containing the unchanged canonical aggregate CSVs.")
    parser.add_argument("--figure", choices=("all", "2", "3", "4"), default="all",
                        help="Regenerate only the selected figure; default regenerates all.")
    args = parser.parse_args()
    OUT = args.output_dir
    RUN = args.aggregate_dir
    style()
    for number, generate in (("2", figure2_theory), ("3", figure3_calibration),
                             ("4", figure4_decision_limits)):
        if args.figure in ("all", number):
            generate()


if __name__ == "__main__":
    main()
