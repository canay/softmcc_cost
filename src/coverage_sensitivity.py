"""Exploratory, after the results of the test were known: how much does the covered share depend on the estimator of the calibration error?

python coverage_sensitivity.py [--jobs 8]     writes run/exploratory/coverage_sensitivity.json

A settled comparison (tolerance above 0.05) is covered if Theorem 3(iii) holds with the errors of its two classifiers. Three estimates on the decision sample:
  binned10     ten bins of equal size with the correction for sampling error (the one of the article; tends to be too small),
  binned30     the same with thirty bins,
  isotonic     root of the in-sample miscalibration component by isotonic regression, no correction (tends to be too large, hence cautious on both sides).
The control repeats the counts of covered_comparisons.py for binned10 with an own implementation of the bins.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from rule_lib import excludes

E = Path(__file__).resolve().parents[1]


def binned(p, y, bins):
    """Bias-corrected mean squared calibration error with bins of equal size (never below zero)."""
    o = np.argsort(p, kind="stable")
    total = 0.0
    for c in np.array_split(o, bins):
        n = len(c)
        if n < 2:
            continue
        o_bar, p_bar = y[c].mean(), p[c].mean()
        total += n * ((p_bar - o_bar) ** 2 - o_bar * (1 - o_bar) / (n - 1))
    return max(total / len(p), 0.0)


def unit(d):
    z = np.load(d / "scores.npz")
    P2, y2 = z["p_decision"], z["y_decision"].astype(float)
    keep = np.flatnonzero((z["p_report"][:, 0] != 65535) & (P2[:, 0] != 65535))
    out = {}
    for i in keep:
        p = P2[i] / 10000.0
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit_transform(p, y2)
        out[int(i)] = [np.sqrt(binned(p, y2, 10)), np.sqrt(binned(p, y2, 30)), np.sqrt(max(((p - y2) ** 2).mean() - ((iso - y2) ** 2).mean(), 0))]
    return d.name, out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=8)
    a = a.parse_args()
    z = np.load(E / "run/main/analysis_1600/cells.npz")
    t, rs, sign, ids, seeds, J, K, Bj, Bk, pi = (z[k] for k in ("thresholds", "tolerance", "sign", "data_id", "seed", "J", "K", "Bj", "Bk", "pi"))
    dirs = sorted(x for x in (E / "run/main/units").iterdir() if (x / "scores.npz").exists())
    with ProcessPoolExecutor(a.jobs) as ex:
        R = dict(ex.map(unit, dirs, chunksize=2))
    key = ["d%d_s%d" % x for x in zip(ids, seeds)]
    bad, N5, N0 = sign > 0, rs > 0.05, rs > 0
    V = pi * (1 - pi)
    cap = (Bk - 0.0025 > V)[:, None]
    out = {"note": "exploratory, after the results of the test were known; coverage before the check that the estimated errors are possible for the reported score, see skill_domain.json", "settled": int(N5.sum())}
    for e, name in enumerate(("binned10", "binned30", "isotonic")):
        rj = np.array([R[u][int(j)][e] for u, j in zip(key, J)])
        rk = np.array([R[u][int(k)][e] for u, k in zip(key, K)])
        big = np.maximum(rj, rk)[:, None]
        sep = excludes(t[None], pi[:, None], Bj[:, None], np.minimum(rj, np.sqrt(Bj))[:, None], Bk[:, None], rk[:, None])
        own = rs > big
        f = lambda m: [int(m.sum()), int((m & bad).sum())]  # noqa: E731
        out[name] = {"separate": f(N5 & sep), "common": f(N5 & own), "separate_possible_bound": f(N5 & sep & ~cap), "separate_impossible_bound": f(N5 & sep & cap),
                     "separate_all_positive_tolerance": f(N0 & sep), "common_all_positive_tolerance": f(N0 & own)}
        by = {}
        for w, lab in enumerate(("raw", "sigmoid", "isotonic")):
            x = np.array([v[e] for u in R.values() for k, v in u.items() if k % 3 == w])
            by[lab] = [round(float(np.median(x)), 4), round(float((x <= 0.05).mean()), 4)]
        out[name]["median_and_share_at_most_0.05"] = by
    g = E / "run/exploratory/coverage_sensitivity.json"
    g.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
