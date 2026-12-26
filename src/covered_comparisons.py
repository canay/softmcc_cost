"""Exploratory, after the results of the test were known; no model is fitted and no stored result is changed.

python covered_comparisons.py [--jobs 6]     writes run/exploratory/covered_comparisons.json

(1) Which of the comparisons settled at a tolerance of 0.05 does the theorem cover by the calibration errors estimated on the decision sample?
    A comparison is covered if its own tolerance exceeds both errors. The older count used "both errors at most 0.05", which is stricter.
    Two routes that share no step: the stored tolerance against the larger error, and the inequality of the theorem itself at the larger error.
(2) Which of them can hold a common bound of 0.05 at all? The reported score of the competitor implies a calibration error of at least sqrt(Bk - V).
(3) SoftMCC and Brier scores on the same comparisons: both classifiers have a mean prediction within 0.05 of the prevalence, S >= 0, and Bk - 0.05^2 <= V.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rule_lib import excludes, lower, upper
from softmcc_screening import MISSING, ROWS, SCALE, T, brier_limits, constant_risk

E = Path(__file__).resolve().parents[1]
FAM = ("logistic_l2", "gaussian_nb", "knn_distance", "random_forest", "extra_trees", "hist_gradient_boosting")
TR = ("raw", "sigmoid", "isotonic")


def n_bad(mask, bad):
    return [int(mask.sum()), int((mask & bad).sum())]


def unit(d):
    z = np.load(d / "scores.npz")
    P1, P2, y1, y2 = z["p_report"], z["p_decision"], z["y_report"], z["y_decision"]
    keep = np.flatnonzero((P1[:, 0] != MISSING) & (P2[:, 0] != MISSING))
    m = min(ROWS, len(y1))
    y1, Q1 = y1[:m].astype(float), P1[keep][:, :m] / SCALE
    pi = float(y1.mean())
    V = pi * (1 - pi)
    B, mu = ((Q1 - y1) ** 2).mean(1), Q1.mean(1)
    S = ((Q1 * y1).mean(1) - mu * pi) / np.sqrt(V * mu * (1 - mu))
    cut = np.rint(T * 100).astype(np.int64)
    act = P2[keep].astype(np.int64)[:, :, None] >= cut[None, None, :] * (SCALE // 100)
    cost = np.where(y2[None, :, None] == 1, (100 - cut) * ~act, cut * act).sum(1)
    i, k = np.triu_indices(len(keep), 1)
    inside = (abs(mu - pi) <= 0.05) & (S >= 0)
    out = {}
    lo, hi = brier_limits(S, V, mu, pi, 0.05)
    for name in ("brier", "softmcc"):
        v = -B if name == "brier" else S
        J, K = np.where(v[i] >= v[k], i, k), np.where(v[i] >= v[k], k, i)
        bj, bk = (B[J], B[K]) if name == "brier" else (hi[J], lo[K])
        same = inside[J] & inside[K] & (B[K] - 0.0025 <= V) & (B[J] - 0.0025 <= V)
        U = np.stack([upper(t, bj, np.minimum(0.05, np.sqrt(np.maximum(bj, 0)))) for t in T], 1)
        L = np.stack([lower(t, pi, bk, 0.05) for t in T], 1)
        named = U < L - 1e-12
        bad = cost[J] > cost[K]
        out[name + ":all"] = [int(np.nansum(named)), int((named & bad).sum())]
        out[name + ":same"] = [int((named & same[:, None]).sum()), int((named & same[:, None] & bad).sum())]
        out[name + ":comparisons_same"] = [int(same.sum() * len(T)), 0]
    pi2 = float(y2.mean())
    assert constant_risk(0.5, pi2) <= 0.25 + 1e-12
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=6)
    a = a.parse_args()
    z = np.load(E / "run/main/analysis_1600/cells.npz")
    t, rs, sign, ids, seeds, J, K, Bj, Bk, pi = (z[k] for k in ("thresholds", "tolerance", "sign", "data_id", "seed", "J", "K", "Bj", "Bk", "pi"))
    bad = sign > 0
    f = pd.read_csv(E / "run/main/analysis_1600/forecast_table.csv")
    r = {(d, s, 3 * FAM.index(c) + TR.index(w)): e for d, s, c, w, e in zip(f.data_id, f.seed, f.family, f.treatment, f.rms_calibration_error)}
    rj = np.array([r[x] for x in zip(ids, seeds, J)])
    rk = np.array([r[x] for x in zip(ids, seeds, K)])
    big = np.maximum(rj, rk)[:, None]
    V = pi * (1 - pi)
    N5, N0 = rs > 0.05, rs > 0
    assert n_bad(N5, bad) == [5863, 2] and rs.size == 223135 and n_bad(N0, bad) == [11762, 150]
    own = rs > big
    # second route: the inequality itself with the larger estimated error as the common bound (no use of the stored tolerance)
    direct = excludes(t[None], pi[:, None], Bj[:, None], np.minimum(big, np.sqrt(Bj)[:, None]), Bk[:, None], big)
    near = abs(rs - big) < 1e-6
    assert ((own == direct) | near).all(), int((own != direct).sum())
    separate = excludes(t[None], pi[:, None], Bj[:, None], np.minimum(rj, np.sqrt(Bj))[:, None], Bk[:, None], rk[:, None])
    assert (separate | ~own | near).all(), "separate errors settle at least what the larger one settles"
    both = (big <= 0.05)
    out = {"note": "exploratory, after the results of the test were known; coverage before the check that the estimated errors are possible for the reported score, see skill_domain.json"}
    out["settled_at_0.05"] = n_bad(N5, bad)
    out["settled_at_0.05_covered_own_tolerance"] = n_bad(N5 & own, bad)
    out["settled_at_0.05_not_covered"] = n_bad(N5 & ~own, bad)
    out["settled_at_0.05_covered_separate_errors"] = n_bad(N5 & separate, bad)
    out["settled_at_0.05_both_errors_at_most_0.05"] = n_bad(N5 & both, bad)
    out["settled_at_0_covered_own_tolerance"] = n_bad(own & N0, bad)
    out["settled_at_0_covered_separate_errors"] = n_bad(separate & N0, bad)
    neg = (Bk > V)[:, None]
    cap = (Bk - 0.0025 > V)[:, None]
    lowest = np.sqrt(np.maximum(Bk - V, 0))[:, None]                                              # calibration error that the score of the competitor implies
    out["negative_skill"] = n_bad(N5 & neg, bad)
    out["bound_0.05_impossible"] = n_bad(N5 & cap, bad)
    out["bound_0.05_possible"] = n_bad(N5 & ~cap, bad)
    out["bound_0.05_possible_share"] = float((N5 & ~cap).mean())
    out["impossible_at_0.05_but_some_common_bound_below_tolerance_possible"] = n_bad(N5 & cap & (rs > lowest), bad)
    out["covered_among_possible"] = n_bad(N5 & ~cap & own, bad)
    out["covered_among_impossible"] = n_bad(N5 & cap & own, bad)
    out["positive_skill"] = n_bad(N5 & ~neg, bad)
    out["covered_among_positive_skill"] = n_bad(N5 & ~neg & own, bad)
    out["tolerance_of_settled_quantiles"] = np.quantile(rs[N5], [0.05, 0.25, 0.5, 0.75, 0.95]).round(4).tolist()
    d = {}
    for i in np.unique(ids):
        q = ids == i
        n, b = n_bad(N5[q] & ~cap[q], bad[q])
        if n:
            d[int(i)] = [n, b]
    out["datasets_with_possible_bound"] = [len(d), sum(b / n > 0.01 for n, b in d.values())]
    out["covered_datasets"] = int(len(np.unique(ids[(N5 & own).any(1)])))
    dirs = sorted(x for x in (E / "run/main/units").iterdir() if (x / "scores.npz").exists())
    with ProcessPoolExecutor(a.jobs) as ex:
        R = list(ex.map(unit, dirs, chunksize=4))
    assert len(R) == 140
    out["same_comparisons"] = {k: np.sum([x[k] for x in R], 0).tolist() for k in R[0]}
    assert out["same_comparisons"]["brier:all"] == [5863, 2], out["same_comparisons"]
    g = E / "run/exploratory/covered_comparisons.json"
    g.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
