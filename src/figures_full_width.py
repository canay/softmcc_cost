"""The four data figures of the article at their printed size, as wide as the text block of the journal class (372 TeX points).

python figures_full_width.py --results <analysis folder> --flares <flare_curves.npz> --softmcc <softmcc_screening.json> --out <folder> --fonts <folder of figure_fonts.py>

Same data, curves and checks as figures_classifiers.py. Nothing is rescaled in the article, so that every label is printed in the size given here. No model is fitted and no number is chosen here.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fontTools import subset  # noqa: E402
from fontTools.pens.cu2quPen import Cu2QuPen  # noqa: E402
from fontTools.pens.ttGlyphPen import TTGlyphPen  # noqa: E402
from fontTools.ttLib import TTFont, newTable  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

from figure_tolerance import BLUE, GREEN, GREY, ORANGE, at_level  # noqa: E402
from rule_lib import constant_risk, excludes, lower, tolerance, tolerance_half  # noqa: E402

WIDTH = 372 / 72.27                                                      # inches
SIZE, SMALL = 8.0, 7.4                                                   # points, printed
SPLIT = -0.6                                                             # left end of the axis in panel (a) of the figure on SoftMCC
FONT = {}


def style():
    mpl.rcParams.update({"font.size": SIZE, "mathtext.fontset": "cm", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "axes.edgecolor": "#333333", "axes.labelpad": 3.0,
                         "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.pad": 2.4, "ytick.major.pad": 2.2, "xtick.color": "#333333", "ytick.color": "#333333",
                         "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.45, "grid.alpha": 0.8, "axes.axisbelow": True, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})


def as_truetype(prop, folder):
    """The same face with TrueType outlines for the printable ASCII characters and the minus sign. The file has PostScript outlines, which the PDF writer embeds under a wrong type."""
    f = TTFont(prop.get_file(), recalcTimestamp=False)
    s = subset.Subsetter()
    s.populate(unicodes=[*range(0x20, 0x7F), 0x2212])
    s.subset(f)
    order, shapes, new = f.getGlyphOrder(), f.getGlyphSet(), {}
    for n in order:
        pen = TTGlyphPen(shapes)
        shapes[n].draw(Cu2QuPen(pen, 0.5, reverse_direction=True))
        new[n] = pen.glyph()
    f["loca"], f["glyf"] = newTable("loca"), newTable("glyf")
    f["glyf"].glyphOrder, f["glyf"].glyphs = order, new
    del f["CFF "]
    m = f["maxp"]
    m.tableVersion, m.maxZones = 0x00010000, 1
    m.maxTwilightPoints = m.maxStorage = m.maxFunctionDefs = m.maxInstructionDefs = m.maxStackElements = m.maxSizeOfInstructions = m.maxComponentElements = 0
    f["post"].formatType, f["post"].extraNames, f["post"].mapping, f["post"].glyphOrder = 2.0, [], {}, order
    f.sfntVersion = "\x00\x01\x00\x00"
    f.save(Path(folder) / "axis.ttf")
    q = FontProperties(fname=str(Path(folder) / "axis.ttf"), size=prop.get_size())
    assert q.get_name() == prop.get_name()
    return q


def canvas(height, left, gaps, right=0.06, top=0.07, bottom=0.62, ratios=None):
    """Axes side by side; all margins in inches. left: space before the first panel, gaps: before every further one."""
    n = len(gaps) + 1
    ratios = ratios or [1.0] * n
    free = WIDTH - left - sum(gaps) - right
    fig, ax, x = plt.figure(figsize=(WIDTH, height)), [], left
    for k in range(n):
        w = free * ratios[k] / sum(ratios)
        ax.append(fig.add_axes([x / WIDTH, bottom / height, w / WIDTH, (height - top - bottom) / height]))
        x += w + (gaps[k] if k < n - 1 else 0)
    return fig, ax


def axis(x, xlabel, ylabel, xticks, yticks):
    """Ticks are pairs of positions and labels; axis titles and tick labels in role D1."""
    x.set_xticks(*xticks)
    x.set_yticks(*yticks)
    for q in x.get_xticklabels() + x.get_yticklabels():
        q.set_fontproperties(FONT["D1"])
    x.set_xlabel(xlabel, fontproperties=FONT["D1"])
    if ylabel:
        x.set_ylabel(ylabel, fontproperties=FONT["D1"])


def plain(v):
    return v, ["%g" % q for q in v]


def legend(x, title=None, **k):
    q = x.legend(title=title, prop=FONT["D2small"], borderaxespad=0.0, labelspacing=0.3, **k)
    if title:
        q.get_title().set_fontproperties(FONT["D2small"])
    return q


def finish(fig, ax, names, out, stem):
    for x, name in zip(ax, names):
        box = x.get_position()
        fig.text(box.x0 + box.width / 2, 0.035 / fig.get_figheight(), name, ha="center", va="bottom", fontproperties=FONT["D2"], color="#222222")
    fig.canvas.draw()
    r, W, H = fig.canvas.get_renderer(), *fig.canvas.get_width_height()
    for q in fig.findobj(mpl.text.Text):
        if q.get_text() and q.get_visible():
            b = q.get_window_extent(r)
            assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= W + 0.5 and b.y1 <= H + 0.5, (stem, q.get_text(), b)
    out.mkdir(parents=True, exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig(out / ("%s.%s" % (stem, e)), facecolor="white", metadata={"CreationDate": None, "Creator": None, "Producer": None} if e == "pdf" else {"Software": None})
    plt.close(fig)


def theory(out):
    fig, ax = canvas(2.32, 0.43, (0.60, 0.52))
    pi, sj, sk = 0.3, 0.7, 0.4
    V, t = pi * (1 - pi), np.linspace(0.001, 0.999, 1997)
    Bj, Bk = V * (1 - sj), V * (1 - sk)
    # (a) intervals of the expected cost of two calibrated classifiers
    e = excludes(t, pi, Bj, 0.0, Bk, 0.0)
    ax[0].axvspan(t[e].min(), t[e].max(), color=GREY, alpha=0.16, lw=0)
    ax[0].plot(t, constant_risk(t, pi), color=GREY, lw=0.8, ls="--")
    for B, c, name, at in ((Bk, ORANGE, "$k$", (0.33, 0.106)), (Bj, BLUE, "$j$", (0.41, 0.047))):
        lo, hi = lower(t, pi, B, 0.0), np.minimum(B, constant_risk(t, pi))
        ax[0].fill_between(t, lo, hi, color=c, alpha=0.30, lw=0)
        ax[0].plot(t, lo, color=c, lw=1.0)
        ax[0].plot(t, hi, color=c, lw=1.0)
        ax[0].text(*at, name, color=c, fontsize=SIZE + 1.5, ha="center", va="center")
    ax[0].set(xlim=(0, 1), ylim=(0, 0.225))
    axis(ax[0], "Threshold $t$", "Expected cost", plain([0, 0.25, 0.5, 0.75, 1]), plain([0, 0.1, 0.2]))
    # (b) tolerance over the thresholds
    for x, colour, ls in ((0.0, BLUE, "-"), (0.2, GREEN, "--"), (0.4, ORANGE, "-.")):
        y = tolerance(t, pi, Bj, V * (1 - x), 40)
        ax[1].plot(t, np.where(y > 0, y, np.nan), color=colour, ls=ls, lw=1.1, label="%.1f" % x)
    for x in (pi - pi * sj, pi + (1 - pi) * sj):
        ax[1].axvline(x, ymax=0.6, color=GREY, lw=0.8, ls=":")
    ax[1].set(xlim=(0, 1), ylim=(0, 0.225))
    axis(ax[1], "Threshold $t$", "Tolerance $r^*_t$", plain([0, 0.25, 0.5, 0.75, 1]), plain([0, 0.05, 0.1, 0.15, 0.2]))
    legend(ax[1], "Skill of $k$", frameon=False, loc="upper right", handlelength=1.6, handletextpad=0.5, bbox_to_anchor=(0.995, 1.0))
    # (c) tolerance at one half for any two scores
    g = np.linspace(0.0005, 0.25, 700)
    X, Y = np.meshgrid(g, g)
    R = np.where(Y > 2 * X * (1 - 2 * X), tolerance_half(X, np.maximum(Y, X)), np.nan)
    R = np.where(Y >= X, R, np.nan)
    levels = [0.05, 0.10, 0.20, 0.30]
    c = ax[2].contour(X, Y, R, levels=levels, colors=[BLUE], linewidths=[0.7, 0.85, 1.0, 1.15])
    ax[2].plot(g, 2 * g * (1 - 2 * g), color=ORANGE, lw=1.1)
    ax[2].plot(g, g, color=GREY, lw=0.8, ls="--")
    ax[2].fill_between(g, g, 2 * g * (1 - 2 * g), color=ORANGE, alpha=0.13, lw=0)
    ax[2].set(xlim=(0, 0.25), ylim=(0, 0.25))
    axis(ax[2], "Brier score of $j$", "Brier score of $k$", plain([0, 0.1, 0.2]), plain([0, 0.1, 0.2]))
    for q in ax[2].clabel(c, fmt="%.2f", inline=True, inline_spacing=1, manual=[at_level(v, y) for v, y in zip(levels, (0.190, 0.158, 0.128, 0.200))]):
        q.set_fontproperties(FONT["D2small"])
    ax[2].text(0.1452, 0.1765, "open", fontproperties=FONT["D2small"], color="#8A3B00", ha="center", va="center")
    finish(fig, ax, ("(a) Cost intervals", "(b) Tolerance over $t$", "(c) Tolerance at $t=1/2$"), out, "fig1_guarantees")


def published(flares, out):
    fig, ax = canvas(2.28, 0.43, (0.30,))
    z = np.load(flares)
    t = z["t"]
    for x, (k, c) in zip(ax, (("NOAA", BLUE), ("MCSTAT", ORANGE))):
        x.axvspan(0.3043, 0.4270, color=GREY, alpha=0.16, lw=0)
        x.fill_between(t, z[k + "_lo1"], np.minimum(z[k + "_hi1"], 1), color=c, alpha=0.16, lw=0)
        x.fill_between(t, z[k + "_lo0"], z[k + "_hi0"], color=c, alpha=0.34, lw=0)
        x.plot(t, z["constant"], color=GREY, lw=0.8, ls="--")
        x.plot(t, z[k], color=c, lw=1.2)
        x.set(xlim=(0, 1), ylim=(0, 0.32))
        axis(x, "Threshold $t$", "Expected cost" if k == "NOAA" else None, plain([0, 0.2, 0.4, 0.6, 0.8, 1]), plain([0, 0.1, 0.2, 0.3]))
    finish(fig, ax, ("(a) NOAA", "(b) MCSTAT"), out, "fig2_published")


def by_skill(results, out):
    """Contradicted comparisons by tolerance, apart for competitors with nonnegative and with negative skill, and the loss of the best score in panels whose best classifier has positive skill."""
    z, h = np.load(results / "cells.npz"), pd.read_csv(results / "choice_table.csv")
    fig, ax = canvas(2.55, 0.40, (0.70,), right=0.10, bottom=0.74)
    edges, rs, bad, ids = [0.0, 0.02, 0.05, 0.10, np.inf], z["tolerance"], z["sign"] > 0, z["data_id"]
    skilled, seen = (z["Bk"] <= z["pi"] * (1 - z["pi"]))[:, None], []
    rng = np.random.default_rng(1)
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        for dx, m, c, name in ((-0.21, skilled, BLUE, "skill score at least zero"), (0.21, ~skilled, ORANGE, "negative skill score")):
            N = (rs > lo) & (rs <= hi) & m
            v = [100 * bad[N & (ids == d)[:, None]].mean() for d in np.unique(ids) if (N & (ids == d)[:, None]).sum() >= 50]
            ax[0].scatter(k + dx + rng.uniform(-0.09, 0.09, len(v)), v, s=8, color=c, alpha=0.45, lw=0, zorder=2)
            p = 100 * bad[N].mean()
            ax[0].plot([k + dx - 0.18, k + dx + 0.18], [p, p], color=c, lw=1.7, zorder=3, label=name if k == 0 else None, solid_capstyle="butt")
            seen.append((int(N.sum()), int((N & bad).sum())))
    assert [sum(x) for x in zip(*seen)] == [11762, 150] and [sum(x) for x in zip(*seen[::2])] == [7217, 7]
    ax[0].set_ylim(-0.8, 29.5)
    axis(ax[0], "Tolerance $r^*_t$", "Contradicted (%)", (range(4), ["0 to\n0.02", "0.02 to\n0.05", "0.05 to\n0.10", "above\n0.10"]), plain([0, 5, 10, 15, 20, 25]))
    ax[0].set_xlim(-0.6, 3.6)
    q = legend(ax[0], "Competitor", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, loc="upper right", handlelength=1.3, handletextpad=0.5)
    q._legend_box.align = "left"
    # loss of the best score against its bound under exact calibration; the bound needs a positive skill score
    V = h.prevalence_report * (1 - h.prevalence_report)
    h = h[h.brier_report < V]
    x, y = h.bound_calibrated.to_numpy(), np.maximum(h.excess_by_score.to_numpy(), 0)
    over = y > x + 1e-12
    assert len(h) == 1529 and over.sum() == 9
    root = (lambda v: np.sqrt(np.maximum(v, 0)), np.square)
    ax[1].set_xscale("function", functions=root)
    ax[1].set_yscale("function", functions=root)
    ax[1].plot([0, 0.0085], [0, 0.0085], color=GREY, lw=0.8, ls="--")
    ax[1].scatter(x[~over], y[~over], s=4.6, color=BLUE, alpha=0.35, lw=0)
    ax[1].scatter(x[over], y[over], s=8, color=ORANGE, alpha=0.9, lw=0, clip_on=False, zorder=4)
    ax[1].set(xlim=(0, 0.095), ylim=(0, 0.0085))
    axis(ax[1], "Loss bound $\\Delta_t(s)$", "Loss of the choice", plain([0, 0.003, 0.015, 0.04, 0.09]), plain([0, 0.0005, 0.002, 0.0045, 0.008]))
    finish(fig, ax, ("(a) Settled comparisons", "(b) Choice of the best score"), out, "fig3_test")
    print("groups (settled, contradicted), skill >= 0 and < 0 in turn:", seen, "; above the bound:", int(over.sum()), "of", len(h))


def softmcc(path, out):
    d, z = json.loads(path.read_text(encoding="utf-8")), np.load(path.with_suffix(".npz"))
    S, s, tr, fam = z["S"], z["s"], z["treatment"], z["family"]
    nb = (tr == 0) & (fam == "gaussian_nb")
    fig, ax = canvas(2.45, 0.50, (0.64,), right=0.12)
    # (a) SoftMCC against the skill score
    ax[0].plot([SPLIT, 1], [SPLIT, 1], color=GREY, lw=0.8, ls="--", zorder=1)
    for q, c, a, n, name in (((tr == 0) & ~nb, GREY, 0.40, 3.4, "raw"), (nb, ORANGE, 0.75, 4.8, "raw naive Bayes"), (tr != 0, BLUE, 0.35, 3.4, "recalibrated")):
        q = q & (s >= SPLIT)
        ax[0].scatter(s[q], S[q], s=n, color=c, alpha=a, lw=0, label=name, zorder=2 if name != "recalibrated" else 3)
    ax[0].set(xlim=(SPLIT, 1.0), ylim=(-0.1, 1.0))
    axis(ax[0], "Skill score $s$", "SoftMCC $S$", plain([-0.5, 0, 0.5, 1]), plain([0, 0.25, 0.5, 0.75, 1]))
    h = legend(ax[0], frameon=False, loc="lower right", bbox_to_anchor=(1.01, 0.03), handletextpad=0.1)
    for q in h.legend_handles:
        q.set_alpha(1)
        q.set_sizes([10])
    # (b) mean loss of the two choices, one point per dataset
    root = (lambda v: np.sqrt(np.maximum(v, 0)), np.square)
    ax[1].set_xscale("function", functions=root)
    ax[1].set_yscale("function", functions=root)
    ax[1].plot([0, 0.003], [0, 0.003], color=GREY, lw=0.8, ls="--", zorder=1)
    top = 0
    for g, c, name in (("all", ORANGE, "all"), ("recalibrated", BLUE, "recalibrated")):
        x, y = (np.array(d["choice"][k + ":" + g]["dataset_mean_loss"]) for k in ("brier", "softmcc"))
        assert len(x) == 28 and x.max() < 0.003
        top = max(top, y.max())
        ax[1].scatter(x, y, s=11, color=c, alpha=0.75, lw=0, label=name, zorder=2, clip_on=False)
    ax[1].set(xlim=(0, 0.003), ylim=(0, 0.36))
    assert top < 0.36, top
    axis(ax[1], "Loss, choice by Brier score", "Loss, choice by SoftMCC", plain([0, 0.0003, 0.0012, 0.0027]), plain([0, 0.01, 0.05, 0.15, 0.3]))
    legend(ax[1], frameon=False, loc="upper right", handletextpad=0.1)
    finish(fig, ax, ("(a) SoftMCC and skill score", "(b) Mean loss by dataset"), out, "fig4_softmcc")
    print("outside panel (a):", int((s < SPLIT).sum()), "of", len(s), "; all raw naive Bayes:", bool(nb[s < SPLIT].all()), "; largest mean loss by SoftMCC %.3f" % top)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("results", "flares", "softmcc", "out", "fonts"):
        p.add_argument("--" + n, type=Path, required=True)
    p = p.parse_args()
    sys.path.insert(0, str(p.fonts))
    from figure_fonts import data_roles  # noqa: E402

    style()                                                              # before the fonts are loaded, because they take over the setting for formulas
    FONT.update(data_roles(SIZE))
    FONT["D2small"] = data_roles(SMALL)["D2"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:      # Windows keeps the font file open until the program ends
        FONT["D1"] = as_truetype(FONT["D1"], folder)
        theory(p.out)
        published(p.flares, p.out)
        by_skill(p.results, p.out)
        softmcc(p.softmcc, p.out)
