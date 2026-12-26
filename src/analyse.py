"""Analysis of the stored scores of a run: how far do the guarantees of the theorems reach on real forecasts? No model is fitted here.

python analyse.py --run <run folder> --config config.json --out <folder> [--report-size N]

The rule sees only reported numbers: prevalence and Brier scores of the leading N rows of the report sample. Risks come from the independent decision sample.
Cell: one pair of forecasts of a unit (dataset, split seed) at one threshold t. Forecast j has the smaller reported Brier score; a pair with equal scores names nothing.
Named at tolerance rho: forecast j excludes forecast k at t for calibration errors up to rho (rule_lib.excludes with the reported numbers).
Contradicted: the risk of j on the decision sample is larger (compared in integers). Clearly contradicted: the paired difference exceeds 2.326 standard errors.
Datasets are the independent units; the counts of a dataset are summed over its seeds.
Outputs: results.json, dataset_table.csv, forecast_table.csv, choice_table.csv, position_table.csv, cells.npz.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, wilcoxon

from rule_lib import constant_risk, excludes, lower, matched_contradictions, tolerance, upper, width_calibrated

MISSING, SCALE = 65535, 10000
FAMILIES = ("logistic_l2", "gaussian_nb", "knn_distance", "random_forest", "extra_trees", "hist_gradient_boosting")
TREATMENTS = ("raw", "sigmoid", "isotonic")
Z = 2.326347874040841
ZERO = 1e-12                                                                # smaller dataset differences count as zero


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def at_most(rho, B):
    """A calibration error is at most the root of the Brier score."""
    return np.minimum(rho, np.sqrt(B))


def reliability(y, p, bins):
    """Bias-corrected reliability term with equal-count bins, truncated at zero."""
    o, n, v = np.argsort(p, kind="stable"), len(y), 0.0
    for g in np.array_split(o, bins):
        q = y[g].mean()
        v += len(g) / n * ((p[g].mean() - q) ** 2 - q * (1 - q) / (len(g) - 1))
    return max(v, 0.0)


def read_unit(d, T, A, m):
    rec, z = json.loads((d / "unit.json").read_text(encoding="utf-8")), np.load(d / "scores.npz")
    assert rec["scores_sha256"] == sha(d / "scores.npz"), rec["unit"] + ": stored scores do not match their record"
    P1, P2, y1, y2 = z["p_report"], z["p_decision"], z["y_report"], z["y_decision"]
    keep = np.flatnonzero((P1[:, 0] != MISSING) & (P2[:, 0] != MISSING))
    m = min(m, len(y1))
    y1, Q1, I2 = y1[:m], P1[keep][:, :m] / SCALE, P2[keep].astype(np.int64)
    pi, n = float(y1.mean()), len(y2)
    S1 = ((P1[keep][:, :m].astype(np.int64) - SCALE * y1.astype(np.int64)) ** 2).sum(1)
    B = S1 / (SCALE ** 2 * m)                                               # exact sums, so equal scores are found without rounding
    a, b = (Q1[:, y1 == v].mean(1) if (y1 == v).any() else np.full(len(Q1), np.nan) for v in (1, 0))   # class means, the content of the profile
    cut = np.rint(T * 100).astype(np.int64)                                 # thresholds in per cent
    act = I2[:, :, None] >= cut[None, None, :] * (SCALE // 100)
    cost = np.where(y2[None, :, None] == 1, (100 - cut) * ~act, cut * act)  # loss of every row in per cent
    total = cost.sum(1)                                                     # integer risk, times 100 n
    i, k = np.triu_indices(len(keep), 1)
    first = S1[i] <= S1[k]
    J, K = np.where(first, i, k), np.where(first, k, i)
    sd = np.empty((len(J), len(T)))
    for c in range(len(T)):
        C = np.cov(cost[:, :, c] / 100.0, ddof=1)
        v = np.diag(C)
        sd[:, c] = np.sqrt(np.maximum(v[J] + v[K] - 2 * C[J, K], 0) / n)
    diff = total[J] - total[K]
    pi2 = float(y2.mean())
    p2 = P2[keep] / SCALE
    B2 = ((p2 - y2) ** 2).mean(1)
    tr = keep % 3
    pairs = {"data_id": np.full(len(J), rec["data_id"]), "seed": np.full(len(J), rec["seed"]), "J": keep[J], "K": keep[K], "Bj": B[J], "Bk": B[K], "pi": np.full(len(J), pi), "aj": a[J], "bj": b[J], "positives": np.full(len(J), int(y1.sum())), "rows": np.full(len(J), m), "raw": (tr[J] == 0) | (tr[K] == 0), "D": diff / (100.0 * n), "sign": np.sign(diff), "sd": sd}
    forecasts = [{"data_id": rec["data_id"], "seed": rec["seed"], "family": FAMILIES[f // 3], "treatment": TREATMENTS[f % 3], "brier_report": B[x], "prevalence_report": pi, "a_report": a[x], "b_report": b[x], "brier_decision": B2[x], "prevalence_decision": pi2,
                  "rms_calibration_error": float(np.sqrt(reliability(y2, p2[x], A["calibration_bins"])))} for x, f in enumerate(keep)]
    risk = total / (100.0 * n)
    c2 = constant_risk(T, pi2)
    position = []
    for x, f in enumerate(keep):                                           # where the risk lies in the interval of the calibrated theorem, all numbers from the decision sample
        L, U = lower(T, pi2, B2[x], 0.0), np.minimum(B2[x], c2)
        U5, L5 = upper(T, B2[x], at_most(A["primary_tolerance"], B2[x])), lower(T, pi2, B2[x], A["primary_tolerance"])
        for c, t in enumerate(T):
            position.append((rec["data_id"], rec["seed"], TREATMENTS[f % 3], t, float((risk[x, c] - L[c]) / (U[c] - L[c])) if U[c] - L[c] > 1e-9 else np.nan, bool(risk[x, c] < L[c] - 1e-12), bool(risk[x, c] > U[c] + 1e-12), bool(risk[x, c] < L5[c] - 1e-12), bool(risk[x, c] > U5[c] + 1e-12 and U5[c] <= c2[c])))
    always, never, best, r0 = T * (1 - pi2), (1 - T) * pi2, int(np.argmin(B)), A["primary_tolerance"]
    constant = np.where(T * (1 - pi) <= (1 - T) * pi, always, never)       # the constant decision that looks better on the report sample
    U1 = upper(T, B[best], at_most(r0, B[best]))
    safe = U1 <= constant_risk(T, pi)
    choice = []
    for c, t in enumerate(T):
        options = min(risk[:, c].min(), always[c], never[c])
        r = risk[best, c] if safe[c] else constant[c]
        choice.append({"data_id": rec["data_id"], "seed": rec["seed"], "threshold": t, "chosen": "%s:%s" % (FAMILIES[keep[best] // 3], TREATMENTS[keep[best] % 3]), "brier_report": B[best], "prevalence_report": pi, "risk_best_option": options, "risk_by_score": risk[best, c],
                       "excess_by_score": risk[best, c] - options, "bound_calibrated": float(width_calibrated(t, pi, B[best])), "robust_uses_forecast": bool(safe[c]), "excess_robust": r - options,
                       "bound_robust": float((U1[c] if safe[c] else constant_risk(t, pi)) - lower(t, pi, B[best], r0)), "constant_risk": float(c2[c])})
    return pairs, forecasts, choice, position, {"unit": rec["unit"], "scores_sha256": rec["scores_sha256"], "missing_forecasts": 18 - len(keep), "decision_rows": n, "report_rows": m, "decision_positives": int(y2.sum()), "report_positives": int(y1.sum())}


def signed_rank(x, side="greater"):
    x = np.asarray(x, float)
    x = x[np.abs(x) > ZERO]
    return float(wilcoxon(x, alternative=side, zero_method="wilcox").pvalue) if len(x) >= 5 else None


def nearest(distance, size):
    """For every row the `size` columns with the smallest distance; ties go to the column on the left."""
    rank = np.argsort(np.argsort(distance, axis=1, kind="stable"), axis=1, kind="stable")
    return rank < size[:, None]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--config", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--report-size", type=int, default=0)
    a = a.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    A = cfg["analysis"]
    T, m, p0 = np.array(A["thresholds"], float), a.report_size or A["report_size"], A["primary_tolerance"]
    units = ["d%d_s%d" % (d, s) for d in cfg["datasets"] for s in cfg["seeds"]]
    missing = [u for u in units if not (a.run / "units" / u / "unit.json").exists()]
    assert not missing, "units without a result: %s" % missing
    parts, forecasts, choice, position, log = [], [], [], [], []
    for u in units:
        p, f, c, q, r = read_unit(a.run / "units" / u, T, A, m)
        parts.append(p)
        forecasts += f
        choice += c
        position += q
        log.append(r)
    X = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    Bj, Bk, pi, D, sd, raw, ids = (X[k] for k in ("Bj", "Bk", "pi", "D", "sd", "raw", "data_id"))
    t, c = T[None, :], lambda v: v[:, None]  # noqa: E731
    shape = D.shape
    distinct = c(Bj < Bk)
    both = c((pi > 0) & (pi < 1))                                           # a unit with one class among the report rows names nothing
    ph = c(np.where(both[:, 0], pi, 0.5))
    named = {rho: excludes(t, ph, c(Bj), at_most(rho, c(Bj)), c(Bk), rho) & distinct & both for rho in A["tolerances"]}
    rs = np.where(distinct & both, tolerance(t, ph, c(Bj), c(Bk)), -1.0)
    for rho, N in named.items():
        assert np.mean(N != (rs > rho)) < 1e-4, "tolerance and direct rule disagree at %.2f" % rho
    bad, clear, ordered = X["sign"] > 0, D > Z * sd + 1e-15, np.abs(D) > Z * sd + 1e-15
    every = np.ones(shape, bool)
    data = np.array(cfg["datasets"])
    at = [ids == d for d in data]
    count = lambda M: np.array([M[k].sum() for k in at], float)  # noqa: E731
    G = np.random.default_rng(A["bootstrap_seed"]).integers(0, len(data), size=(A["bootstrap_replicates"], len(data)))

    def share(num, den):
        """Pooled share, mean of the dataset shares, and percentile limits (descriptive: they are too narrow for rare events)."""
        b = np.divide(num[G].sum(1), den[G].sum(1), out=np.full(len(G), np.nan), where=den[G].sum(1) > 0)
        k = den > 0
        return {"count": int(num.sum()), "of": int(den.sum()), "share": float(num.sum() / den.sum()) if den.sum() else None, "mean_of_datasets": float(np.mean(num[k] / den[k])) if k.any() else None, "percentile_95": [float(x) for x in np.nanquantile(b, (0.025, 0.975))] if k.any() else None}

    finite = lambda v, b: (v[np.isfinite(v)], b[np.isfinite(v)])  # noqa: E731
    V = c(pi * (1 - pi))
    two = V > 0                                                             # both classes among the report rows
    W0 = np.where(two, V, 1.0)
    sj, sk = np.where(two, 1 - c(Bj) / W0, 0.0), np.where(two, 1 - c(Bk) / W0, 0.0)
    clipped = (np.maximum(sj, 0) - np.maximum(sk, 0)) * every
    implied = (t > c(Bj) / (1 - c(pi))) & (t < 1 - c(Bj) / c(pi))          # between the class means that B and pi imply under calibration
    profile = (t > c(X["bj"])) & (t < c(X["aj"]))                          # between the class means of the profile
    pct = np.rint(T * 100).astype(np.int64)[None, :]
    around_half = nearest(np.abs(pct - 50) * np.ones((len(Bj), 1), np.int64), profile.sum(1))
    around_prevalence = nearest(np.abs(pct * X["rows"][:, None] - 100 * X["positives"][:, None]), profile.sum(1))
    assert (around_half.sum(1) == profile.sum(1)).all() and (around_prevalence.sum(1) == profile.sum(1)).all()
    rivals = {"skill_difference": (sj - sk) * every, "skill_difference_nonnegative": clipped, "skill_difference_nonnegative_between_class_means": np.where(implied, clipped, -np.inf),
              "brier_ratio": c(Bk / np.maximum(Bj, 1e-12)) * every, "calibrated_margin": np.where(two, lower(t, c(np.where(two[:, 0], pi, 0.5)), c(Bk), 0.0) - np.minimum(c(Bj), constant_risk(t, c(pi))), -np.inf)}
    out = {"run_id": cfg["run_id"], "report_size": m, "datasets": len(data), "units": len(units), "pairs": len(Bj), "cells": int(D.size), "missing_forecasts": int(sum(r["missing_forecasts"] for r in log)), "contradicted_all": share(count(bad & distinct), count(distinct & every)), "clearly_contradicted_all": share(count(clear & distinct), count(distinct & every)),
           "clearly_ordered": share(count(ordered), count(every)), "strata": {}}
    per_dataset = {}                                                       # dataset values behind H2 and H3
    for name, S in (("all", np.ones(len(Bj), bool)), ("with_raw", raw), ("both_recalibrated", ~raw)):
        S2, s = c(S) & every, {"named": {}, "bins": [], "rivals": {}, "fixed_cuts": {}}
        for rho in A["tolerances"]:
            N = named[rho] & S2
            q, b = count(N), count(N & bad)
            k = q > 0
            over = int((b[k] > A["h1_limit"] * q[k]).sum())
            s["named"]["%.2f" % rho] = {"coverage": share(q, count(S2)), "pairs_named_somewhere": float(N[S].any(1).mean()), "contradicted": share(b, q), "clearly_contradicted": share(count(N & clear), q), "datasets_naming": int(k.sum()), "datasets_over_limit": over, "datasets_with_100_named": int((q >= 100).sum()), "of_these_over_limit": int((b[q >= 100] > A["h1_limit"] * q[q >= 100]).sum()),
                                        "datasets_over_limit_upper_95": float(beta.ppf(0.95, over + 1, k.sum() - over)) if k.sum() > over else 1.0, "largest_share_of_one_dataset": float(q.max() / q.sum()) if q.sum() else None, "settled_share_of_clearly_ordered": float((N & ordered)[S].sum() / ordered[S].sum())}
            row = {}
            for r, v in rivals.items():
                w = v[S].ravel()
                n = min(int(q.sum()), int(np.isfinite(w).sum()))
                if n == 0:
                    continue
                cutoff = np.partition(w, w.size - n)[w.size - n]
                above, tie = v > cutoff, v == cutoff
                f = (n - (above & S2).sum()) / (tie & S2).sum()
                W = (above + f * tie) * S2
                q2, b2 = count(W), count(W * bad)
                per = (b2 - b) / count(S2)                                  # contradicted cells per cell of the dataset
                row[r] = {"cut": float(cutoff), "contradicted": float(b2.sum() / q2.sum()), "clearly_contradicted": float(count(W * clear).sum() / q2.sum()), "difference_to_rule": float((b2.sum() - b.sum()) / q.sum()), "percentile_95": [float(x) for x in np.quantile((b2[G].sum(1) / np.maximum(q2[G].sum(1), 1e-9)) - np.divide(b[G].sum(1), q[G].sum(1), out=np.zeros(len(G)), where=q[G].sum(1) > 0), (0.025, 0.975))],
                          "two_sided_p": signed_rank(per, "two-sided"), "datasets_rival_worse": int((per > ZERO).sum()), "datasets_rival_better": int((per < -ZERO).sum()),
                          "matched_within_dataset": float(sum(matched_contradictions(*finite(v[z & S].ravel(), bad[z & S].ravel()), int(x)) for z, x in zip(at, q)) / q.sum())}
            s["rivals"]["%.2f" % rho] = row
        edges = A["bins"] + [np.inf]
        for lo, hi in zip(edges[:-1], edges[1:]):
            N = S2 & (rs > lo) & (rs <= hi)
            s["bins"].append({"above": lo, "up_to": None if np.isinf(hi) else hi, "contradicted": share(count(N & bad), count(N)), "clearly_contradicted": share(count(N & clear), count(N))})
        for cut_value in A["fixed_cuts"]:
            N = (rivals["skill_difference_nonnegative_between_class_means"] >= cut_value) & S2
            s["fixed_cuts"]["%.2f" % cut_value] = {"coverage": share(count(N), count(S2)), "contradicted": share(count(N & bad), count(N)), "clearly_contradicted": share(count(N & clear), count(N)), "settled_share_of_clearly_ordered": float((N & ordered)[S].sum() / ordered[S].sum())}
        # H2: contradicted share of weakly tolerant orders against orders named at the primary tolerance, per dataset
        low, high = named[0.0] & ~named[A["bins"][1]] & S2, named[p0] & S2
        ql, qh = count(low), count(high)
        k = (ql >= A["minimum_cells"]) & (qh >= A["minimum_cells"])
        d2 = count(low & bad)[k] / ql[k] - count(high & bad)[k] / qh[k]
        if name == "all":
            per_dataset["weak_minus_primary"] = {int(x): float(y) for x, y in zip(data[k], d2)}
        s["trend"] = {"datasets": int(k.sum()), "mean_difference": float(d2.mean()) if k.any() else None, "median_difference": float(np.median(d2)) if k.any() else None, "positive": int((d2 > ZERO).sum()), "negative": int((d2 < -ZERO).sum()), "one_sided_p": signed_rank(d2), "low": share(count(low & bad), ql), "high": share(count(high & bad), qh)}
        # H3: order of the scores at thresholds between and outside the class means of the profile of forecast j, equal weight for every pair
        s["class_means"] = {}
        between = {}
        for label, inside in (("profile", profile), ("implied", implied), ("around_half", around_half), ("around_prevalence", around_prevalence)):
            P = S & (Bj < Bk) & (sj[:, 0] > 0) & inside.any(1) & ~inside.all(1)
            for what, M in (("clearly_contradicted", clear), ("contradicted", bad)):
                i = (inside & M).sum(1) / np.maximum(inside.sum(1), 1)
                o = (~inside & M).sum(1) / np.maximum((~inside).sum(1), 1)
                k = np.array([(P & z).any() for z in at])
                per = np.array([(o - i)[P & z].mean() for z, y in zip(at, k) if y])
                between[label, what] = i, P
                if name == "all" and label == "profile" and what == "clearly_contradicted":
                    per_dataset["outside_minus_between"] = {int(x): float(y) for x, y in zip(data[k], per)}
                s["class_means"][label + "_" + what] = {"pairs": int(P.sum()), "datasets": int(k.sum()), "share_between": float(i[P].mean()), "share_outside": float(o[P].mean()), "mean_difference_of_datasets": float(per.mean()), "positive": int((per > ZERO).sum()), "negative": int((per < -ZERO).sum()), "one_sided_p": signed_rank(per)}
        for label in ("around_half", "around_prevalence"):                 # same pairs, same number of thresholds: share in the reference set minus share between the class means
            (i, P), (r, P2) = between["profile", "clearly_contradicted"], between[label, "clearly_contradicted"]
            assert np.array_equal(P, P2)
            per = np.array([(r - i)[P & z].mean() for z in at if (P & z).any()])
            s["class_means"][label + "_minus_profile"] = {"share_reference": float(r[P].mean()), "share_profile": float(i[P].mean()), "mean_difference_of_datasets": float(per.mean()), "positive": int((per > ZERO).sum()), "negative": int((per < -ZERO).sum()), "two_sided_p": signed_rank(per, "two-sided")}
        out["strata"][name] = s
    s = out["strata"]["all"]
    n1, h2, h3 = s["named"]["%.2f" % p0], s["trend"], s["class_means"]["profile_clearly_contradicted"]
    within = 1 - n1["datasets_over_limit"] / max(1, n1["datasets_naming"])
    some = n1["datasets_naming"] > 0
    checks = {"pooled_share": some and n1["contradicted"]["share"] <= A["h1_limit"], "mean_of_datasets": some and n1["contradicted"]["mean_of_datasets"] <= A["h1_limit"], "datasets_within_limit": some and within >= A["h1_datasets"], "coverage": n1["coverage"]["share"] >= A["h1_yield_floor"]}
    verdict = lambda p, d: "supported" if p is not None and p < A["alpha_each"] and d > 0 else "not_supported"  # noqa: E731
    r1 = s["rivals"]["%.2f" % p0].get("skill_difference_nonnegative_between_class_means", {})
    out["hypotheses"] = {"H1": {"target": A["h1_limit"], "parts": checks, "share_of_datasets_within_limit": within, "verdict": "met" if all(checks.values()) else "not_met"},
                         "H2": {"mean_difference": h2["mean_difference"], "one_sided_p": h2["one_sided_p"], "verdict": verdict(h2["one_sided_p"], h2["mean_difference"] or 0)},
                         "H3": {"mean_difference": h3["mean_difference_of_datasets"], "one_sided_p": h3["one_sided_p"], "verdict": verdict(h3["one_sided_p"], h3["mean_difference_of_datasets"])},
                         "R1": {"rule": n1["contradicted"]["share"], "rival": r1.get("contradicted"), "difference": r1.get("difference_to_rule"), "percentile_95": r1.get("percentile_95"), "two_sided_p": r1.get("two_sided_p")}}
    out["per_dataset"] = per_dataset
    out["leave_one_dataset_out"] = {"H2_largest_p": max(signed_rank([y for x, y in per_dataset["weak_minus_primary"].items() if x != d]) or 1.0 for d in per_dataset["weak_minus_primary"]) if len(per_dataset["weak_minus_primary"]) > 5 else None,
                                    "H3_largest_p": max(signed_rank([y for x, y in per_dataset["outside_minus_between"].items() if x != d]) or 1.0 for d in per_dataset["outside_minus_between"]),
                                    "H1_largest_pooled_share": None if not some else max(float((count(named[p0] & bad).sum() - (named[p0] & bad)[k].sum()) / max(1, named[p0].sum() - named[p0][k].sum())) for k in at)}
    F, H = pd.DataFrame(forecasts), pd.DataFrame(choice)
    Q = pd.DataFrame(position, columns=["data_id", "seed", "treatment", "threshold", "position", "below_calibrated", "above_calibrated", "below_tolerant", "above_tolerant"])
    out["calibration_error"] = {k: {"median": float(g.rms_calibration_error.median()), "q90": float(g.rms_calibration_error.quantile(0.9)), "maximum": float(g.rms_calibration_error.max()), **{"share_up_to_%.2f" % x: float((g.rms_calibration_error <= x).mean()) for x in A["tolerances"][1:]}} for k, g in [("%s:%s" % k, g) for k, g in F.groupby(["treatment", "family"])] + list(F.groupby("treatment"))}
    out["position"] = {k: {"cells": int(g.position.notna().sum()), "quantiles_05_25_50_75_95": [float(x) for x in g.position.quantile((0.05, 0.25, 0.5, 0.75, 0.95))], "below_calibrated": float(g.below_calibrated.mean()), "above_calibrated": float(g.above_calibrated.mean()), "below_tolerant": float(g.below_tolerant.mean()), "above_tolerant": float(g.above_tolerant.mean())} for k, g in Q.groupby("treatment")}
    out["choice"] = {"%.2f" % x: {"cells": len(g), "median_excess": float(g.excess_by_score.median()), "mean_excess": float(g.excess_by_score.mean()), "largest_excess": float(g.excess_by_score.max()), "median_bound": float(g.bound_calibrated.median()), "above_bound": int((g.excess_by_score > g.bound_calibrated + 1e-12).sum()), "score_is_best": float((g.excess_by_score <= 1e-12).mean()),
                                  "robust_uses_forecast": float(g.robust_uses_forecast.mean()), "mean_excess_robust": float(g.excess_robust.mean()), "largest_excess_robust": float(g.excess_robust.max()), "above_bound_robust": int((g.excess_robust > g.bound_robust + 1e-12).sum()), "median_relative_excess": float((g.excess_by_score / g.constant_risk).median())} for x, g in H.groupby("threshold")}
    out["choice"]["all"] = {"cells": len(H), "median_excess": float(H.excess_by_score.median()), "mean_excess": float(H.excess_by_score.mean()), "q95_excess": float(H.excess_by_score.quantile(0.95)), "largest_excess": float(H.excess_by_score.max()), "above_bound": int((H.excess_by_score > H.bound_calibrated + 1e-12).sum()), "mean_excess_robust": float(H.excess_robust.mean()), "largest_excess_robust": float(H.excess_robust.max()), "above_bound_robust": int((H.excess_robust > H.bound_robust + 1e-12).sum())}
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"data_id": int(d), "prevalence": float(pi[k].mean()), "cells": int(D[k].size), "contradicted_all": float(bad[k].mean()), **{"%s_%.2f" % (w, rho): int((named[rho][k] & M[k]).sum()) for rho in A["tolerances"] for w, M in (("named", every), ("contradicted", bad), ("clear", clear))}} for d, k in zip(data, at)]).to_csv(a.out / "dataset_table.csv", index=False, lineterminator="\n")
    F.to_csv(a.out / "forecast_table.csv", index=False, float_format="%.10g", lineterminator="\n")
    H.to_csv(a.out / "choice_table.csv", index=False, float_format="%.10g", lineterminator="\n")
    Q.to_csv(a.out / "position_table.csv", index=False, float_format="%.6g", lineterminator="\n")
    np.savez_compressed(a.out / "cells.npz", thresholds=T, tolerance=rs.astype(np.float32), sd=sd.astype(np.float32), **{k: v for k, v in X.items() if k != "sd"})
    out["inputs"] = {"config_sha256": sha(a.config), "analysis_sha256": sha(Path(__file__).resolve()), "rule_sha256": sha(Path(__file__).resolve().with_name("rule_lib.py")), "units_sha256": hashlib.sha256("".join(r["unit"] + r["scores_sha256"] for r in log).encode()).hexdigest(), "report_positives_min": min(r["report_positives"] for r in log), "decision_positives_min": min(r["decision_positives"] for r in log), "decision_rows_min_max": [min(r["decision_rows"] for r in log), max(r["decision_rows"] for r in log)]}
    (a.out / "results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    pc = lambda x: "%.3f%%" % (100 * x)  # noqa: E731
    print("datasets %d, units %d, cells %d; contradicted %s, clearly %s; clearly ordered %s" % (len(data), len(units), D.size, pc(out["contradicted_all"]["share"]), pc(out["clearly_contradicted_all"]["share"]), pc(out["clearly_ordered"]["share"])))
    for rho, x in s["named"].items():
        r = s["rivals"][rho]
        print("  tolerance %s: cells %s, pairs %s, contradicted %s (mean of datasets %s), clearly %s, datasets over 1%% %d of %d, settles %s of clear orders | rivals %s" % (rho, pc(x["coverage"]["share"]), pc(x["pairs_named_somewhere"]), pc(x["contradicted"]["share"]), pc(x["contradicted"]["mean_of_datasets"]), pc(x["clearly_contradicted"]["share"]), x["datasets_over_limit"], x["datasets_naming"], pc(x["settled_share_of_clearly_ordered"]), "; ".join("%s %s (cut %.3f)" % (k, pc(v["contradicted"]), v["cut"]) for k, v in r.items())))
    print("  bins:", "; ".join("%s to %s: %s of %d, clearly %s" % (b["above"], b["up_to"], pc(b["contradicted"]["share"]), b["contradicted"]["of"], pc(b["clearly_contradicted"]["share"])) for b in s["bins"] if b["contradicted"]["of"]))
    print("  fixed cuts:", "; ".join("%s: cells %s, contradicted %s, clearly %s, settles %s" % (k, pc(v["coverage"]["share"]), pc(v["contradicted"]["share"]), pc(v["clearly_contradicted"]["share"]), pc(v["settled_share_of_clearly_ordered"])) for k, v in s["fixed_cuts"].items()))
    print("  class means:", {k: (round(100 * v["share_between"], 2), round(100 * v["share_outside"], 2), v["positive"], v["datasets"], v["one_sided_p"]) for k, v in s["class_means"].items() if "share_between" in v})
    print("  class means against reference sets:", {k: (round(100 * v["share_profile"], 2), round(100 * v["share_reference"], 2), v["positive"], v["negative"], v["two_sided_p"]) for k, v in s["class_means"].items() if "share_reference" in v})
    print("  position:", {k: ([round(x, 2) for x in v["quantiles_05_25_50_75_95"]], round(100 * v["below_calibrated"], 2), round(100 * v["above_calibrated"], 2), round(100 * v["below_tolerant"], 2), round(100 * v["above_tolerant"], 2)) for k, v in out["position"].items()})
    print("  calibration error:", {k: (round(v["median"], 3), round(v["q90"], 3), round(v["maximum"], 3), round(v["share_up_to_0.05"], 2)) for k, v in out["calibration_error"].items() if ":" not in k})
    print("  choice:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["choice"]["all"].items()})
    for k, v in out["hypotheses"].items():
        print("  %s: %s" % (k, v))


if __name__ == "__main__":
    main()
