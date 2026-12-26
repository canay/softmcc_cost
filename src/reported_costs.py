"""Exploratory analysis on the stored scores: what a report gains if it adds the expected cost at m equally spaced thresholds. No model is fitted, no stored result is changed.

python reported_costs.py --run <run/main> --out <json> [--jobs 6]

A calibrated classifier has a concave cost curve with slopes between -pi and 1 - pi. Between two reported thresholds the curve lies above the chord and below the extensions
of the neighboring chords. These bounds are combined with the bounds from the Brier score. Report sample: first 1,600 rows; costs are compared on the decision sample at the
20 thresholds 0.025, 0.075, ..., 0.975, none of which is ever reported.
The costs of a fitted classifier need not form a concave curve, so its lower bound can exceed its upper bound. Such a classifier is not read at this threshold; the reading
that keeps these bounds is reported as a sensitivity analysis (keys ending in _all).
Control: with m = 0 the settled comparisons are those of the condition of Theorem 1.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rule_lib import constant_risk, lower, upper  # noqa: E402

MISSING, SCALE, ROWS = 65535, 10000, 1600
M = (0, 1, 3, 4, 9, 19)
EVAL = np.arange(25, 1000, 50) / 1000


def cost_curve(Q, y, t):
    """Mean cost of every classifier (rows of Q, integers in 1/SCALE) at the thresholds t."""
    cut = np.rint(np.asarray(t) * SCALE).astype(np.int64)
    out = np.empty((len(Q), len(cut)))
    for c, k in enumerate(cut):
        act = Q >= k
        out[:, c] = ((1 - t[c]) * (~act & (y == 1)) + t[c] * (act & (y == 0))).mean(1)
    return out


def envelope(R, g, pi, t):
    """Bounds of concave curves with the values R at the thresholds g (0 and 1 included) and end slopes 1 - pi and -pi."""
    s = np.concatenate([np.full((len(R), 1), 1 - pi), np.diff(R, axis=1) / np.diff(g), np.full((len(R), 1), -pi)], 1)
    i = np.searchsorted(g, t) - 1
    lo = R[:, i] + s[:, i + 1] * (t - g[i])
    hi = np.minimum(R[:, i] + s[:, i] * (t - g[i]), R[:, i + 1] - s[:, i + 2] * (g[i + 1] - t))
    return lo, hi


def unit(d):
    rec, z = json.loads((d / "unit.json").read_text(encoding="utf-8")), np.load(d / "scores.npz")
    P1, P2, y1, y2 = z["p_report"], z["p_decision"], z["y_report"], z["y_decision"]
    keep = np.flatnonzero((P1[:, 0] != MISSING) & (P2[:, 0] != MISSING))
    n = min(ROWS, len(y1))
    y1, Q1, Q2 = y1[:n], P1[keep][:, :n].astype(np.int64), P2[keep].astype(np.int64)
    pi = float(y1.mean())
    V = pi * (1 - pi)
    B = ((Q1 / SCALE - y1) ** 2).mean(1)
    skill, recal = 1 - B / V, keep % 3 != 0
    order = np.argsort(B, kind="stable")
    C2 = cost_curve(Q2, y2, EVAL)
    ub = np.stack([np.minimum(upper(t, B, np.zeros_like(B)), constant_risk(np.array([t]), pi)[0]) for t in EVAL], 1)
    lb = np.stack([lower(t, pi, np.minimum(B, V), 0.0) for t in EVAL], 1)
    i, k = np.triu_indices(len(keep), 1)
    J, K = np.where(B[i] <= B[k], i, k), np.where(B[i] <= B[k], k, i)
    ok = (skill[J] >= 0) & (skill[K] >= 0)
    res = {"data_id": rec["data_id"], "n_pairs": int(ok.sum()), "m": {}}
    for m in M:
        lo, hi = lb, ub
        if m:
            g = np.linspace(0, 1, m + 2)
            R = np.concatenate([np.zeros((len(keep), 1)), cost_curve(Q1, y1, g[1:-1]), np.zeros((len(keep), 1))], 1)
            a, b = envelope(R, g, pi, EVAL)
            lo, hi = np.maximum(lb, a), np.minimum(ub, b)
        good = lo <= hi + 1e-12
        p = skill >= 0
        r = {"width_sum": float((hi - lo)[p][good[p]].sum()), "read": int(good[p].sum()), "cells": int(good[p].size)}
        for name, q in (("nonnegative", ok), ("recalibrated", ok & recal[J] & recal[K])):
            f = hi[J][q] < lo[K][q] - 1e-12                                              # settled in favor of the better score
            v = hi[K][q] < lo[J][q] - 1e-12                                              # settled against the better score (possible only with reported costs)
            one = f ^ v                                                                  # empty intervals can give two opposite readings
            wrong = one & ((f & (C2[J][q] > C2[K][q] + 1e-12)) | (v & (C2[K][q] > C2[J][q] + 1e-12)))
            use = good[J][q] & good[K][q]
            r[name + "_all"] = [int(q.sum() * len(EVAL)), int((f & one).sum()), int((v & one).sum()), int(wrong.sum())]
            r[name] = [int(q.sum() * len(EVAL)), int((f & use).sum()), int((v & use).sum()), int((wrong & use).sum())]
        j, l = order[0], order[1]
        if skill[l] >= 0:
            f, v = hi[j] < lo[l] - 1e-12, hi[l] < lo[j] - 1e-12
            one = f ^ v
            wrong = one & ((f & (C2[j] > C2[l] + 1e-12)) | (v & (C2[l] > C2[j] + 1e-12)))
            use = good[j] & good[l]
            r["two_best_all"] = [len(EVAL), int((f & one).sum()), int((v & one).sum()), int(wrong.sum())]
            assert not (f & v & use).any()
            r["two_best"] = [len(EVAL), int((f & use).sum()), int((v & use).sum()), int((wrong & use).sum())]
        res["m"][str(m)] = r
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    dirs = sorted(d for d in (a.run / "units").iterdir() if (d / "scores.npz").exists())
    with ProcessPoolExecutor(a.jobs) as ex:
        R = list(ex.map(unit, dirs, chunksize=4))
    assert len(R) == 140 and len({r["data_id"] for r in R}) == 28
    out = {"units": 140, "rows": ROWS, "evaluated_thresholds": EVAL.tolist(), "m": {}}
    for m in map(str, M):
        w = [r["m"][m] for r in R if r["m"][m]["cells"]]
        o = {"width": float(sum(x["width_sum"] for x in w) / sum(x["read"] for x in w)), "empty_share": 1 - sum(x["read"] for x in w) / sum(x["cells"] for x in w), "largest_gap_of_the_theorem": None if m == "0" else 1 / (4 * (int(m) + 1))}
        for g in ("nonnegative", "recalibrated", "two_best", "nonnegative_all", "recalibrated_all", "two_best_all"):
            x = np.array([r["m"][m][g] for r in R if g in r["m"][m]])
            s = x.sum(0)
            o[g] = {"comparisons": int(s[0]), "settled": int(s[1] + s[2]), "against_the_better_score": int(s[2]), "contradicted": int(s[3]), "panels": len(x), "panels_with_one": int(((x[:, 1] + x[:, 2]) > 0).sum())}
        out["m"][m] = o
        print("m", m, "width %.4f empty %.3f" % (o["width"], o["empty_share"]), {g: (o[g]["settled"], round(100 * o[g]["settled"] / o[g]["comparisons"], 1), o[g]["contradicted"], round(100 * o[g]["contradicted"] / max(1, o[g]["settled"]), 1), o[g]["panels_with_one"], o[g]["panels"]) for g in ("nonnegative", "two_best", "two_best_all")})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
