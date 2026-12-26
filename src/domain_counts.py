"""Exploratory, after the results of the test were known: second, independent count for competitors with nonnegative skill, and the numbers that the text needs beyond it.

python domain_counts.py [--jobs 8]     writes run/exploratory/domain_counts.json

The formulas are written here a second time and rule_lib is not imported. All counts that skill_domain.py also gives have to agree, otherwise the program stops.
Domain: comparisons whose competitor has a Brier score of at most V = pi (1 - pi), the condition of the theorems. The rest was read by a convention of the protocol.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parents[1]
FAM = ("logistic_l2", "gaussian_nb", "knn_distance", "random_forest", "extra_trees", "hist_gradient_boosting")
TR = ("raw", "sigmoid", "isotonic")
Z = 2.3263478740408408
TOL = (0.0, 0.02, 0.05, 0.10)


def largest_cost(t, B, r):
    k = np.maximum((1 - t) / t, t / (1 - t))
    return B + (k - 1) * r ** 2 / 2 + r * np.sqrt(k * B + ((k - 1) * r / 2) ** 2)


def smallest_cost(t, p, beta):
    """Smallest cost of a calibrated classifier with E P(1-P) = beta <= p (1 - p)."""
    a, b = 1 - beta / p, beta / (1 - p)
    h = np.sqrt((t - p) ** 2 + p * (1 - p) - beta)
    out = ((1 - t) * p + t * (1 - p) - h) / 2
    out = np.where(2 * t < a, t * beta / np.where(a > 0, a, 1), out)
    return np.where(2 * t > 1 + b, (1 - t) * beta / np.where(b < 1, 1 - b, 1), out)


def settled(t, p, Bj, Bk, rj, rk, cap=True):
    beta = np.maximum(Bk - rk ** 2, 0)
    V = p * (1 - p)
    low = smallest_cost(t, p, np.minimum(beta, V))
    s = largest_cost(t, Bj, np.minimum(rj, np.sqrt(Bj))) < low - 1e-12
    return s if cap else s & (beta <= V)


def limit_counts(d):
    """Comparisons settled with limits of three standard errors for the prevalence and the scores, at r = 0 and at r = 0.05, and the loss of the best score of the panel.

    A selection against a competitor of negative skill is compatible with the bound r if the lower limit of its score minus r^2 is at most the largest pi (1 - pi) inside the limits of the prevalence.
    The loss is taken against all classifiers and the constant decisions, against those with nonnegative skill and the constant decisions, and in panels without a negative skill score.
    """
    z = np.load(d / "scores.npz")
    y, P1, P2 = z["y_report"][:1600].astype(float), z["p_report"][:, :1600], z["p_decision"]
    keep = np.flatnonzero((P1[:, 0] != 65535) & (P2[:, 0] != 65535))
    q = (P1[keep] / 10000.0 - y) ** 2
    B, se, p, n = q.mean(1), q.std(1, ddof=1) / np.sqrt(len(y)), y.mean(), len(y)
    y2 = z["y_decision"]
    T = np.array([2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    cost = np.array([[np.where(y2 == 1, (100 - c) * (P2[i] < 100 * c), c * (P2[i] >= 100 * c)).sum() for c in T] for i in keep])
    out = {}
    ends = np.clip(p + np.array([-3, 3]) * np.sqrt(p * (1 - p) / n), 1 / n, 1 - 1 / n)
    top = 0.25 if ends[0] <= 0.5 <= ends[1] else max(e * (1 - e) for e in ends)
    for x, r in (("0.00", 0.0), ("0.05", 0.05)):
        n_all = n_dom = bad_all = bad_dom = n_fit = bad_fit = 0
        for i in range(len(keep)):
            for k in range(len(keep)):
                if (B[i], i) < (B[k], k):
                    hi, lo = B[i] + 3 * se[i], max(B[k] - 3 * se[k], 0)
                    t = T / 100.0
                    far = np.clip(p + np.where(t < 0.5, 3, -3) * np.sqrt(p * (1 - p) / n), 1 / n, 1 - 1 / n)
                    s = settled(t, far, hi, lo, r, r)
                    w = s & (cost[i] > cost[k])
                    n_all, bad_all = n_all + int(s.sum()), bad_all + int(w.sum())
                    if B[k] <= p * (1 - p):
                        n_dom, bad_dom = n_dom + int(s.sum()), bad_dom + int(w.sum())
                    elif lo - r * r <= top:
                        n_fit, bad_fit = n_fit + int(s.sum()), bad_fit + int(w.sum())
        out[x] = [n_all, bad_all, n_dom, bad_dom, n_fit, bad_fit]
    t, V, j, p2 = T / 100.0, p * (1 - p), int(np.argmin(B)), y2.mean()
    risk, plain = cost / (100.0 * len(y2)), np.minimum(t * (1 - p2), (1 - t) * p2)
    skilled = B <= V
    out["choice"] = [0] * 6
    if B[j] < V:
        bound = np.minimum(B[j], np.minimum((1 - t) * p, t * (1 - p))) - smallest_cost(t, p, np.full(len(t), B[j]))
        over = [int((risk[j] - np.minimum(risk[m].min(0), plain) > bound + 1e-12).sum()) for m in (np.ones(len(B), bool), skilled)]
        out["choice"] = [len(t), over[0], over[1], len(t) * int(skilled.all()), over[0] * int(skilled.all()), int(skilled.all())]
    # SoftMCC: selections from its interval of Brier scores at a bound of 0.05, with the conditions checked one by one and with the reported Brier score inside that interval as well
    Q = P1[keep] / 10000.0
    mu = Q.mean(1)
    S = ((Q * y).mean(1) - mu * p) / np.sqrt(V * mu * (1 - mu))
    g, d2 = np.maximum(S, 0) * np.sqrt(V * mu * (1 - mu)), (mu - p) ** 2
    q2 = np.maximum(0.0025 - d2, 0)
    mid, half = V - g + d2 + q2 / 2, np.sqrt(q2) / 2 * np.sqrt(q2 + 4 * g)
    one = (S >= 0) & (d2 <= 0.0025) & (B - 0.0025 <= V)
    both = one & (mid - half <= B) & (B <= mid + half)
    c = dict.fromkeys(("separate", "separate_soft", "separate_brier", "joint", "joint_soft", "joint_brier", "wrong", "negative", "negative_wrong", "calibrated", "calibrated_wrong"), 0)
    for i in range(len(keep)):
        for k in range(i + 1, len(keep)):
            j_, k_ = (i, k) if S[i] >= S[k] else (k, i)
            soft = settled(t, p, mid[j_] + half[j_], mid[k_] - half[k_], 0.05, 0.05)
            j, l = (i, k) if B[i] <= B[k] else (k, i)
            brier = settled(t, p, B[j], B[l], 0.05, 0.05)
            for name, m in (("separate", one), ("joint", both)):
                if m[i] and m[k]:
                    c[name] += len(t)
                    c[name + "_soft"] += int(soft.sum())
                    c[name + "_brier"] += int(brier.sum())
                    c["wrong"] += int((soft & (cost[j_] > cost[k_])).sum() + (brier & (cost[j] > cost[l])).sum())
            plain_ = settled(t, p, V * (1 - S[j_]), V * (1 - S[k_]), 0.0, 0.0) & (S[j_] > S[k_])
            w = plain_ & (cost[j_] > cost[k_])
            c["calibrated"] += int(plain_.sum())
            c["calibrated_wrong"] += int(w.sum())
            if S[k_] < 0:
                c["negative"] += int(plain_.sum())
                c["negative_wrong"] += int(w.sum())
    out["soft"] = c
    return out


def matched(value, bad, n):
    """Contradicted comparisons among the n largest values, ties at the cut by their share."""
    f = pd.DataFrame({"v": value, "b": bad}).groupby("v").b.agg(["size", "sum"]).sort_index(ascending=False)
    c = f["size"].cumsum()
    full = c <= n
    left = n - int(f["size"][full].sum())
    first = f[~full].iloc[0] if left else None
    return float(f["sum"][full].sum() + (left * first["sum"] / first["size"] if left else 0))


def read(folder):
    z = np.load(E / "run/main" / folder / "cells.npz")
    X = {k: z[k] for k in z.files}
    return X, X["thresholds"][None], X["pi"][:, None], X["Bj"][:, None], X["Bk"][:, None]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=8)
    a = a.parse_args()
    X, t, p, Bj, Bk = read("analysis_1600")
    ids, seeds, J, K, bad, D, sd = X["data_id"], X["seed"], X["J"], X["K"], X["sign"] > 0, X["D"], X["sd"]
    V = p * (1 - p)
    dom = np.broadcast_to(Bk <= V, D.shape)
    clear, ordered = D > Z * sd + 1e-15, abs(D) > Z * sd + 1e-15
    S = {r: settled(t, p, Bj, Bk, r, r) & (Bj < Bk) for r in TOL}
    out = {"note": "exploratory, after the results of the test were known", "comparisons": int(dom.sum())}
    old = json.loads((E / "run/exploratory/skill_domain.json").read_text(encoding="utf-8"))
    for name, m in (("nonnegative", dom), ("negative", ~dom)):
        out[name] = {}
        for r in TOL:
            N = S[r] & m
            u = old[name]["at"]["%.2f" % r]
            g = [int(N.sum()), int((N & bad).sum()), int((N & clear).sum()), int(N.any(1).sum()), len(np.unique(ids[N.any(1)]))]
            assert g == [u[k] for k in ("settled", "contradicted", "clearly", "pairs", "datasets")], (name, r, g, u)
            out[name]["%.2f" % r] = g
    # by threshold, by competitor, by dataset
    out["by_threshold"] = {"%.2f" % r: {"%.2f" % v: [int((S[r] & dom)[:, i].sum()), int((S[r] & dom & bad)[:, i].sum()), int((S[r] & ~dom)[:, i].sum()), int((S[r] & ~dom & bad)[:, i].sum())] for i, v in enumerate(X["thresholds"])} for r in (0.0, 0.05)}
    N = S[0.05] & dom
    out["middle_thresholds_share"] = float(N[:, 4:8].sum() / N.sum())
    assert np.allclose(X["thresholds"][4:8], (0.3, 0.4, 0.5, 0.6))
    out["competitor_raw_naive_bayes"] = [int(N[K == 3].sum()), int((S[0.05] & ~dom)[K == 3].sum()), int((S[0.05] & ~dom).sum())]
    out["both_recalibrated"] = [int(N[(J % 3 != 0) & (K % 3 != 0)].sum()), int(S[0.05][(J % 3 != 0) & (K % 3 != 0)].sum())]
    size = pd.Series(N.sum(1)).groupby(ids).sum().sort_values(ascending=False)
    out["datasets_by_size"] = {str(k): int(v) for k, v in size.items() if v}
    out["per_dataset"] = {str(d): [int((S[r] & dom & w)[ids == d].sum()) for r in (0.0, 0.05) for w in (np.ones_like(bad), bad)] for d in np.unique(ids)}
    out["datasets_over_1pct"] = {"%.2f" % r: sum(int((S[r] & dom & bad)[ids == d].sum()) > 0.01 * int((S[r] & dom)[ids == d].sum()) for d in np.unique(ids)) for r in TOL}
    # share of the clear differences that the scores settle
    out["clear_differences"] = {k: [int((ordered & m).sum()), int((ordered & m & S[0.0]).sum()), int((ordered & m & S[0.05]).sum())] for k, m in (("all", np.ones_like(bad)), ("nonnegative", dom))}
    # baseline rules inside the domain
    sj, sk = np.maximum(1 - Bj / V, 0), np.maximum(1 - Bk / V, 0)
    inside = (t > Bj / (1 - p)) & (t < 1 - Bj / p)
    skill = np.where(inside, sj - sk, -np.inf)
    margin = smallest_cost(t, p, np.minimum(Bk, V)) - np.minimum(Bj, np.minimum((1 - t) * p, t * (1 - p)))
    out["rules"] = {}
    for r in TOL:
        n = int((S[r] & dom).sum())
        out["rules"]["%.2f" % r] = [matched(skill[dom], bad[dom], n), matched(np.round(margin[dom], 14), bad[dom], n)]
        assert abs(out["rules"]["%.2f" % r][0] - old["nonnegative"]["at"]["%.2f" % r]["skill_rule"]) < 1e-6 and abs(out["rules"]["%.2f" % r][1] - old["nonnegative"]["at"]["%.2f" % r]["margin_rule"]) < 1e-6
    out["fixed_cuts"] = {"%.2f" % c: [int(((skill >= c) & dom).sum()), int(((skill >= c) & dom & bad).sum()), int((skill >= c).sum()), int(((skill >= c) & bad).sum())] for c in (0.05, 0.10, 0.20)}
    # estimated calibration errors: tolerance above both of them
    f = pd.read_csv(E / "run/main/analysis_1600/forecast_table.csv")
    err = {(d, s, 3 * FAM.index(c) + TR.index(w)): e for d, s, c, w, e in zip(f.data_id, f.seed, f.family, f.treatment, f.rms_calibration_error)}
    rj, rk = (np.array([err[x] for x in zip(ids, seeds, k)])[:, None] for k in (J, K))
    big = np.maximum(rj, rk)
    own = settled(t, p, Bj, Bk, big, big, cap=False) & S[0.0]
    sep = settled(t, p, Bj, Bk, rj, rk, cap=False) & S[0.0]
    c = lambda M: [int(M.sum()), int((M & bad).sum()), len(np.unique(ids[M.any(1)]))]  # noqa: E731
    out["covered"] = {"common_at_0": c(own & dom), "separate_at_0": c(sep & dom), "common_at_0.05": c(own & dom & S[0.05]), "separate_at_0.05": c(sep & dom & S[0.05]), "separate_at_0.05_negative": c(sep & ~dom & S[0.05]), "common_at_0.05_negative": c(own & ~dom & S[0.05]),
                      "contradicted_at_0_not_covered": int((S[0.0] & dom & bad & ~sep).sum())}
    u = old["coverage"]["binned10"]
    assert [out["covered"][k][0] for k in ("separate_at_0.05", "separate_at_0.05_negative", "common_at_0.05", "common_at_0.05_negative")] == [u["separate"]["nonnegative"], u["separate"]["negative"], u["common"]["nonnegative"], u["common"]["negative"]]
    # classifiers with negative skill
    neg = f[f.brier_report > f.prevalence_report * (1 - f.prevalence_report)]
    out["negative_skill_classifiers"] = {"%s:%s" % k: int(v) for k, v in neg.groupby(["family", "treatment"]).size().items()}
    out["negative_skill_classifiers"]["all"], out["classifiers"] = len(neg), len(f)
    out["least_error_of_negative"] = float(np.sqrt(neg.brier_report - neg.prevalence_report * (1 - neg.prevalence_report)).median())
    # choice of the best score, panels whose best classifier has positive skill
    h = pd.read_csv(E / "run/main/analysis_1600/choice_table.csv")
    h["skill"] = 1 - h.brier_report / (h.prevalence_report * (1 - h.prevalence_report))
    over = h.excess_by_score > h.bound_calibrated + 1e-12
    g = h[h.skill > 0]
    o = over[h.skill > 0]
    out["choice"] = {"all": [len(h), int(over.sum())], "positive_skill": [len(g), int(o.sum())], "largest_bound_of_an_excess": float(g.bound_calibrated[o].max()), "largest_excess_over_the_bound": float((g.excess_by_score - g.bound_calibrated)[o].max()), "datasets_with_an_excess": sorted(set(int(x) for x in g.data_id[o])),
                     "mean": float(g.excess_by_score.mean()), "median": float(g.excess_by_score.median()), "q95": float(g.excess_by_score.quantile(0.95)), "largest": float(g.excess_by_score.max()), "mean_cautious": float(g.excess_robust.mean()),
                     "mean_all": float(h.excess_by_score.mean()), "largest_all": float(h.excess_by_score.max()), "mean_cautious_all": float(h.excess_robust.mean())}
    # other report samples
    out["other_samples"] = {}
    for name in ("analysis_400", "analysis_full", "analysis_without_1053"):
        Y, t_, p_, bj, bk = read(name)
        ok = (p_ > 0) & (p_ < 1)
        q = np.where(ok, p_, 0.5)
        m = (bk <= p_ * (1 - p_)) & ok
        s = settled(t_, q, bj, bk, 0.05, 0.05) & (bj < bk) & ok
        s0 = settled(t_, q, bj, bk, 0.0, 0.0) & (bj < bk) & ok
        w = Y["sign"] > 0
        out["other_samples"][name] = {"comparisons": int(np.broadcast_to(m, w.shape).sum()), "at_0.05": [int((s & m).sum()), int((s & m & w).sum()), int(s.sum()), int((s & w).sum())], "at_0": [int((s0 & m).sum()), int((s0 & m & w).sum()), int(s0.sum()), int((s0 & w).sum())]}
    # limits of three standard errors
    dirs = sorted(x for x in (E / "run/main/units").iterdir() if (x / "scores.npz").exists())
    with ProcessPoolExecutor(a.jobs) as ex:
        L = list(ex.map(limit_counts, dirs, chunksize=2))
    out["limits"] = {k: np.sum([x[k] for x in L], 0).tolist() for k in ("0.00", "0.05")}
    out["loss_above_bound"] = dict(zip(("combinations", "all_options", "options_with_nonnegative_skill", "combinations_in_panels_without_negative_skill", "above_there", "such_panels"), np.sum([x["choice"] for x in L], 0).tolist()))
    assert [out["loss_above_bound"][k] for k in ("combinations", "all_options")] == [len(g), int(o.sum())]
    out["softmcc"] = {k: int(sum(x["soft"][k] for x in L)) for k in L[0]["soft"]}
    # costs outside the interval of Theorem 1(i) on the decision sample, for classifiers whose Brier score there is at most V
    pt = pd.read_csv(E / "run/main/analysis_1600/position_table.csv")
    assert len(pt) == 11 * len(f) and (pt.treatment.to_numpy()[::11] == f.treatment.to_numpy()).all() and (pt.data_id.to_numpy()[::11] == f.data_id.to_numpy()).all()
    v2 = (f.prevalence_decision * (1 - f.prevalence_decision)).to_numpy()
    ok = np.repeat(f.brier_decision.to_numpy() <= v2, 11)
    out["outside_interval"] = {"classifiers_left_out": int((~ok).sum() // 11)}
    for w in TR:
        m = ok & (pt.treatment == w).to_numpy()
        out["outside_interval"][w] = [int(m.sum()), int(pt.above_calibrated[m].sum()), int(pt.below_calibrated[m].sum()), float(pt.position[m].median())]
    small = (rj <= 0.05) & (rk <= 0.05)
    out["both_errors_at_most_0.05"] = [int((S[0.05] & dom & small).sum()), int((S[0.05] & small).sum())]
    e = json.loads((E / "run/exploratory/exploratory.json").read_text(encoding="utf-8"))
    assert out["limits"]["0.05"][:2] == [e["limits_r005"]["named"], e["limits_r005"]["contradicted"]] and out["limits"]["0.00"][:2] == [e["limits_r0"]["named"], e["limits_r0"]["contradicted"]], out["limits"]
    (E / "run/exploratory/domain_counts.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
