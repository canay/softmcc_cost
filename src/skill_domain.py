"""Exploratory, after the results of the test were known: the counts of the test for competitors with nonnegative and with negative skill.

python skill_domain.py [--jobs 8]     writes run/exploratory/skill_domain.json

A Brier score above V = pi (1 - pi) excludes exact calibration, so the condition for calibrated classifiers does not apply to such a competitor and the protocol reads it by a convention.
This program repeats the counts of the test apart for the two kinds of competitors. It also repeats the count of covered comparisons with a check that the estimated errors are possible
for the reported score (Bk - rk^2 <= V), since the condition of Theorem 3(iii) stays sufficient for Bk > V as long as the bound is valid.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from coverage_sensitivity import unit as errors_of
from rule_lib import constant_risk, excludes, lower, matched_contradictions
from softmcc_screening import MISSING, ROWS, SCALE, T, tolerance

E = Path(__file__).resolve().parents[1]
Q = norm.ppf(0.99)


def soft_unit(d):
    """Pairs of recalibrated classifiers and of all classifiers whose Brier scores are at most V, read as if calibrated by both numbers."""
    z = np.load(d / "scores.npz")
    P1, P2, y1, y2 = z["p_report"], z["p_decision"], z["y_report"], z["y_decision"]
    keep = np.flatnonzero((P1[:, 0] != MISSING) & (P2[:, 0] != MISSING))
    m = min(ROWS, len(y1))
    y1, Q1 = y1[:m].astype(float), P1[keep][:, :m] / SCALE
    pi = float(y1.mean())
    V = pi * (1 - pi)
    B, mu = ((Q1 - y1) ** 2).mean(1), Q1.mean(1)
    S, s = ((Q1 * y1).mean(1) - mu * pi) / np.sqrt(V * mu * (1 - mu)), 1 - B / V
    cut = np.rint(T * 100).astype(np.int64)
    act = P2[keep].astype(np.int64)[:, :, None] >= cut[None, None, :] * (SCALE // 100)
    cost = np.where(y2[None, :, None] == 1, (100 - cut) * ~act, cut * act).sum(1)
    i, k = np.triu_indices(len(keep), 1)
    out = {}
    for name, v in (("brier", s), ("softmcc", S)):
        J, K = np.where(v[i] >= v[k], i, k), np.where(v[i] >= v[k], k, i)
        tol = np.stack([tolerance(t, pi, V * (1 - v[J]), V * (1 - v[K])) for t in T], 1)
        bad, ok = cost[J] > cost[K], (s[J] >= 0) & (s[K] >= 0)
        for g, q in (("all", ok), ("recalibrated", ok & (keep[J] % 3 != 0) & (keep[K] % 3 != 0))):
            out[name + ":" + g] = [int(q.sum() * len(T)), int((tol[q] > 0).sum()), int((bad[q] & (tol[q] > 0)).sum())]
    # clear difference of the two reported scores, with the quantile of the test
    d2 = (Q1 - y1) ** 2
    w = d2[i] - d2[k]
    out["score_z"] = (abs(w.mean(1)) / np.maximum(w.std(1, ddof=1) / np.sqrt(m), 1e-300)).tolist()
    out["pair"] = np.stack([keep[i], keep[k]], 1).tolist()
    return d.name, out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=8)
    a = a.parse_args()
    z = np.load(E / "run/main/analysis_1600/cells.npz")
    t, rs, sign, sd, D, ids, seeds, J, K, Bj, Bk, pi = (z[k] for k in ("thresholds", "tolerance", "sign", "sd", "D", "data_id", "seed", "J", "K", "Bj", "Bk", "pi"))
    col = lambda v: v[:, None]  # noqa: E731
    bad, V = sign > 0, pi * (1 - pi)
    clear = D > Q * sd
    fine = Bk <= V
    out = {"note": "exploratory, after the results of the test were known", "quantile": float(Q)}
    assert int((rs > 0.05).sum()) == 5863 and int(((rs > 0.05) & bad).sum()) == 2

    def block(mask):
        m = np.broadcast_to(col(mask), rs.shape)
        r = {"comparisons": int(m.sum()), "pairs": int(mask.sum()), "contradicted_among_all": int((m & bad).sum()), "clearly_among_all": int((m & clear).sum()), "at": {}, "between": {}}
        margin = lower(t[None], col(pi), col(Bk), 0.0) - np.minimum(col(Bj), constant_risk(t[None], col(pi)))
        sj, sk = np.maximum(1 - Bj / V, 0), np.maximum(1 - Bk / V, 0)
        inside = (t[None] > col(Bj / (1 - pi))) & (t[None] < col(1 - Bj / pi))
        skill = np.where(inside, col(sj - sk), -1.0)
        for x in (0.0, 0.02, 0.05, 0.10):
            N = m & (rs > x)
            n = int(N.sum())
            sets = {int(i): (int(N[ids == i].sum()), int((N & bad)[ids == i].sum())) for i in np.unique(ids)}
            sets = {i: v for i, v in sets.items() if v[0]}
            r["at"]["%.2f" % x] = {"settled": n, "contradicted": int((N & bad).sum()), "clearly": int((N & clear).sum()), "pairs": int(N.any(1).sum()), "datasets": len(sets),
                                   "datasets_above_1pct": sum(b / c > 0.01 for c, b in sets.values()), "skill_rule": matched_contradictions(skill[mask].ravel(), bad[mask].ravel(), n), "margin_rule": matched_contradictions(margin[mask].ravel(), bad[mask].ravel(), n)}
        for lo, hi in ((0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 9.0)):
            N = m & (rs > lo) & (rs <= hi)
            r["between"]["%.2f-%.2f" % (lo, hi)] = [int(N.sum()), int((N & bad).sum())]
        low = m & (rs > 0) & (t[None] < 0.06)
        r["low_thresholds_at_0"] = [int(low.sum()), int((low & bad).sum())]
        return r

    out["all"], out["nonnegative"], out["negative"] = block(np.ones(len(J), bool)), block(fine), block(~fine)
    for k in ("comparisons", "pairs"):
        assert out["nonnegative"][k] + out["negative"][k] == out["all"][k]

    # panels: the two best classifiers, on the continuum of thresholds, and the panels in which no classifier has positive skill
    f = pd.read_csv(E / "run/main/analysis_1600/forecast_table.csv")
    f["skill"] = 1 - f.brier_report / (f.prevalence_report * (1 - f.prevalence_report))
    top = f.sort_values("skill", ascending=False).groupby(["data_id", "seed"]).skill.apply(lambda v: v.iloc[:2].tolist())
    two = np.array(top.tolist())
    both = (two >= 0).all(1)
    out["top_two"] = {"panels": len(two), "both_nonnegative": int(both.sum()), "settled_somewhere_both_nonnegative": int((both & (two[:, 1] < two[:, 0] ** 2)).sum()),
                      "other_panels": [[int(i), int(s), *[round(x, 5) for x in v]] for (i, s), v in top.items() if min(v) < 0]}
    out["panels_without_positive_skill"] = [[int(i), int(s)] for (i, s), v in top.items() if v[0] <= 0]
    c = pd.read_csv(E / "run/main/analysis_1600/choice_table.csv")
    out["choice_columns"] = list(c.columns)

    # discarding by the best score at 0.05
    best = {}
    for i, s, b in zip(ids, seeds, Bj):
        best[i, s] = min(best.get((i, s), 9), b)
    first = np.array([Bj[n] == best[ids[n], seeds[n]] for n in range(len(J))])
    N = col(first) & (rs > 0.05)
    out["discarded_by_best"] = {"competitors": int(first.sum() * len(t)), "discarded": int(N.sum()), "wrongly": int((N & bad).sum()), "nonnegative_skill": int((N & col(fine)).sum())}

    # coverage by the theorem with a check of the estimated errors
    dirs = sorted(x for x in (E / "run/main/units").iterdir() if (x / "scores.npz").exists())
    key = ["d%d_s%d" % x for x in zip(ids, seeds)]
    with ProcessPoolExecutor(a.jobs) as ex:
        R = dict(ex.map(errors_of, dirs, chunksize=2))
        W = dict(ex.map(soft_unit, dirs, chunksize=2))
    N5 = rs > 0.05
    out["coverage"] = {}
    for e, name in enumerate(("binned10", "binned30", "isotonic")):
        rj = np.array([R[u][int(j)][e] for u, j in zip(key, J)])
        rk = np.array([R[u][int(k)][e] for u, k in zip(key, K)])
        big = np.maximum(rj, rk)
        possible = {"separate": Bk - rk ** 2 <= V, "common": Bk - big ** 2 <= V}
        hit = {"separate": excludes(t[None], col(pi), col(Bj), col(np.minimum(rj, np.sqrt(Bj))), col(Bk), col(rk)), "common": excludes(t[None], col(pi), col(Bj), col(np.minimum(big, np.sqrt(Bj))), col(Bk), col(big))}
        out["coverage"][name] = {}
        for h in ("separate", "common"):
            M = N5 & hit[h] & col(possible[h])
            out["coverage"][name][h] = {"covered": int(M.sum()), "contradicted": int((M & bad).sum()), "nonnegative": int((M & col(fine)).sum()), "negative": int((M & ~col(fine)).sum()), "impossible_error": int((N5 & hit[h] & ~col(possible[h])).sum())}
    keys = [k for k in next(iter(W.values())) if ":" in k]
    out["as_if_calibrated"] = {k: np.sum([w[k] for w in W.values()], 0).tolist() for k in keys}

    # clear differences of the reported scores with the quantile of the test
    sz = {(u, *p): v for u, w in W.items() for p, v in zip(w["pair"], w["score_z"])}
    v = np.array([sz[u, min(j, k), max(j, k)] for u, j, k in zip(key, J, K)])
    sure, never, never05 = v > Q, ~(rs > 0).any(1), ~(rs > 0.05).any(1)
    out["clear_scores"] = {k: [int((sure & m).sum()), int((sure & m & never).sum()), int((sure & m & never05).sum())] for k, m in (("all", np.ones(len(J), bool)), ("nonnegative", fine))}
    g = E / "run/exploratory/skill_domain.json"
    g.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
