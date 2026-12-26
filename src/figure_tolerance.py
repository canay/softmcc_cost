"""Figure on the tolerance of an exclusion: (a) theory at t = 1/2, (b) thresholds of exclusion for one pair, (c) contradicted orders by tolerance in a run.

python figure_tolerance.py --results <analysis folder> --out <folder> [--stem fig5_tolerance]

Reads results.json and cells.npz of analyse.py. No model is fitted and no number is chosen here.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rule_lib import tolerance, tolerance_half  # noqa: E402

TEXT_PT = 9.5
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#6E6E6E"


def style():
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": TEXT_PT, "axes.titlesize": TEXT_PT, "axes.titleweight": "normal", "axes.labelsize": TEXT_PT, "legend.fontsize": TEXT_PT, "xtick.labelsize": TEXT_PT, "ytick.labelsize": TEXT_PT, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.55, "grid.alpha": 0.75, "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})


def at_level(v, y):
    """Point with tolerance v at height y (Brier score of forecast k)."""
    x = np.linspace(1e-6, y, 200001)
    r = np.where(y > 2 * x * (1 - 2 * x), tolerance_half(x, np.full_like(x, y)), 0.0)
    return float(x[np.argmin(np.abs(r - v))]), y


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--results", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--stem", default="fig5_tolerance")
    a = a.parse_args()
    style()
    r = json.loads((a.results / "results.json").read_text(encoding="utf-8"))
    z = np.load(a.results / "cells.npz")
    fig, ax = plt.subplots(1, 3, figsize=(7.25, 2.95), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.99, top=0.97, bottom=0.27, wspace=0.36)

    # (a) tolerance at one half
    g = np.linspace(0.0005, 0.25, 700)
    X, Y = np.meshgrid(g, g)
    ok = Y > 2 * X * (1 - 2 * X)
    R = np.where(ok, tolerance_half(X, np.maximum(Y, X)), np.nan)
    R = np.where(Y >= X, R, np.nan)
    levels = [0.02, 0.05, 0.10, 0.20, 0.30]
    c = ax[0].contour(X, Y, R, levels=levels, colors=[BLUE], linewidths=[0.8, 1.0, 1.2, 1.4, 1.6])
    ax[0].plot(g, 2 * g * (1 - 2 * g), color=ORANGE, lw=1.4)
    ax[0].plot(g, g, color=GREY, lw=0.9, ls="--")
    ax[0].fill_between(g, g, 2 * g * (1 - 2 * g), color=ORANGE, alpha=0.13, lw=0)
    ax[0].clabel(c, fmt="%.2f", fontsize=TEXT_PT - 1.5, inline=True, inline_spacing=1, manual=[at_level(v, y) for v, y in zip(levels, (0.222, 0.196, 0.170, 0.150, 0.135))])
    ax[0].set(xlim=(0, 0.25), ylim=(0, 0.25), xlabel="Brier score of forecast $j$", ylabel="Brier score of forecast $k$")
    ax[0].set_xticks([0, 0.1, 0.2])
    ax[0].set_yticks([0, 0.1, 0.2])
    ax[0].text(0.155, 0.183, "open", fontsize=TEXT_PT - 1, color="#8A3B00")

    # (b) tolerance over the thresholds
    t = np.linspace(0.005, 0.995, 991)
    pi = 0.3
    V = pi * (1 - pi)
    for sk, colour, ls in ((0.0, BLUE, "-"), (0.2, GREEN, "--"), (0.4, ORANGE, "-.")):
        y = tolerance(t, pi, V * 0.3, V * (1 - sk), 40)
        ax[1].plot(t, np.where(y > 0, y, np.nan), color=colour, ls=ls, lw=1.4, label="%.1f" % sk)
    b, aa = pi - pi * 0.7, pi + (1 - pi) * 0.7
    for x in (b, aa):
        ax[1].axvline(x, color=GREY, lw=0.9, ls=":")
    ax[1].set(xlim=(0, 1), ylim=(0, None), xlabel="Threshold $t$", ylabel="Tolerance $r^*_t$")
    ax[1].legend(title="Skill of $k$", frameon=False, loc="upper right", handlelength=1.7, borderaxespad=0.0, title_fontsize=TEXT_PT)

    # (c) contradicted orders by tolerance, per dataset and pooled
    edges, rs, sign, ids = [0.0, 0.02, 0.05, 0.10, np.inf], z["tolerance"], z["sign"], z["data_id"]
    rng = np.random.default_rng(1)
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        N = (rs > lo) & (rs <= hi)
        v = [100 * (sign[N & (ids == d)[:, None]] > 0).mean() for d in np.unique(ids) if (N & (ids == d)[:, None]).sum() >= 50]
        ax[2].scatter(k + rng.uniform(-0.16, 0.16, len(v)), v, s=11, color=GREY, alpha=0.55, lw=0, zorder=2)
        p = 100 * r["strata"]["all"]["bins"][k]["contradicted"]["share"]
        ax[2].plot([k - 0.28, k + 0.28], [p, p], color=ORANGE, lw=2.0, zorder=3)
    ax[2].set_xticks(range(4), ["0 to\n0.02", "0.02 to\n0.05", "0.05 to\n0.10", "above\n0.10"])
    ax[2].tick_params(axis="x", labelsize=TEXT_PT - 1.5)
    ax[2].set(xlabel="Tolerance $r^*_t$", ylabel="Contradicted orders (%)")
    ax[2].set_ylim(bottom=-0.4)
    for x, label in zip(ax, ("(a) Tolerance at $t=1/2$", "(b) Tolerance over $t$", "(c) Orders on new cases")):
        box = x.get_position()
        fig.text(box.x0 + box.width / 2, 0.02, label, ha="center", va="bottom", fontsize=TEXT_PT, color="#222222")
    a.out.mkdir(parents=True, exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig(a.out / ("%s.%s" % (a.stem, e)), bbox_inches="tight", pad_inches=0.06, facecolor="white")


if __name__ == "__main__":
    main()
