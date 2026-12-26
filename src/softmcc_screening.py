"""Exploratory analyses on the stored scores of the test, made after its results were known. No model is fitted and no stored result is changed.

python softmcc_screening.py --run <run/main> --out <json> [--jobs 6]

(1) Screening: which classifiers of a table can be discarded because the classifier with the best Brier score settles the comparison against them (tolerance as in the test).
(2) SoftMCC: S = Cov(Y,P) / sqrt(V mu (1 - mu)) beside the Brier skill score s = 1 - B/V, V = pi (1 - pi), mu = mean prediction.
    (a) reading of S in the place of s; (b) guarantee from S with a bound r on the calibration error, through the bounds on B:
        g = S sqrt(V mu (1 - mu)), d = mu - pi, q^2 = r^2 - d^2:  |B - (V - g + d^2 + q^2 / 2)| <= (q / 2) sqrt(q^2 + 4 g);
    (c) loss of choosing the largest S or the smallest B.
Control: the pair counts of the locked analysis (5,863 settled and 2 contradicted at 0.05, 8,563 and 5 at 0.02) have to come out again.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rule_lib import constant_risk, lower, tolerance, upper  # noqa: E402

MISSING, SCALE, ROWS = 65535, 10000, 1600
T = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
FAMILIES = ("logistic_l2", "gaussian_nb", "knn_distance", "random_forest", "extra_trees", "hist_gradient_boosting")
LEVELS = (0.0, 0.02, 0.05)


def brier_limits(S, V, mu, pi, r):
    """Smallest and largest Brier score for a SoftMCC value S >= 0, mean prediction mu and calibration error at most r (NaN if |mu - pi| > r)."""
    g, d = S * np.sqrt(V * mu * (1 - mu)), mu - pi
    q2 = r * r - d * d
    q = np.sqrt(np.where(q2 >= 0, q2, np.nan))
    mid, half = V - g + d * d + q * q / 2, q / 2 * np.sqrt(q * q + 4 * np.maximum(g, 0))
    return mid - half, mid + half


def unit(d):
    rec, z = json.loads((d / "unit.json").read_text(encoding="utf-8")), np.load(d / "scores.npz")
    P1, P2, y1, y2 = z["p_report"], z["p_decision"], z["y_report"], z["y_decision"]
    keep = np.flatnonzero((P1[:, 0] != MISSING) & (P2[:, 0] != MISSING))
    m = min(ROWS, len(y1))
    y1, Q1 = y1[:m].astype(float), P1[keep][:, :m] / SCALE
    pi, n = float(y1.mean()), len(y2)
    V = pi * (1 - pi)
    B = ((Q1 - y1) ** 2).mean(1)
    mu = Q1.mean(1)
    S = ((Q1 * y1).mean(1) - mu * pi) / np.sqrt(V * mu * (1 - mu))
    s = 1 - B / V
    cut = np.rint(T * 100).astype(np.int64)
    act = P2[keep].astype(np.int64)[:, :, None] >= cut[None, None, :] * (SCALE // 100)
    cost = np.where(y2[None, :, None] == 1, (100 - cut) * ~act, cut * act).sum(1)
    pi2 = float(y2.mean())
    options = np.minimum(cost.min(0) / (100 * n), constant_risk(T, pi2))
    fam, tr = keep // 3, keep % 3
    out = {"data_id": rec["data_id"], "seed": rec["seed"], "S": S.tolist(), "s": s.tolist(), "family": [FAMILIES[f] for f in fam], "treatment": tr.tolist(), "pairs": {}, "screen": {}, "choice": {}}
    i, k = np.triu_indices(len(keep), 1)
    groups = {"all": np.ones(len(keep), bool), "raw": tr == 0, "recalibrated": tr != 0}
    for name, v in (("brier", s), ("softmcc", S)):
        J, K = np.where(v[i] >= v[k], i, k), np.where(v[i] >= v[k], k, i)
        tol = np.stack([tolerance(t, pi, V * (1 - v[J]), V * (1 - v[K])) for t in T], 1)
        bad = cost[J] > cost[K]
        for g, q in groups.items():
            e = q[J] & q[K]
            out["pairs"][name + ":" + g] = [[int(e.sum() * len(T)), int((tol[e] > x).sum()), int((bad[e] & (tol[e] > x)).sum())] for x in LEVELS]
        if name == "brier":
            top = int(np.argmin(B))
            f = J == top
            out["screen"] = {"classifiers": int(f.sum()), "discarded": [[int((tol[f, c] > x).sum()) for c in range(len(T))] for x in LEVELS], "contradicted": [int((bad[f] & (tol[f] > x)).sum()) for x in LEVELS]}
            # the largest class of discarded classifiers comes from the best score: nobody else discards more
            for x in LEVELS:
                for c in range(len(T)):
                    assert set(K[tol[:, c] > x]) <= set(K[f & (tol[:, c] > x)]), "a classifier is discarded only by another one"
    lo, hi = brier_limits(S, V, mu, pi, 0.05)                                                   # guarantee from SoftMCC with r <= 0.05 for both classifiers
    J, K = np.where(S[i] >= S[k], i, k), np.where(S[i] >= S[k], k, i)
    ok = np.isfinite(lo[J]) & np.isfinite(lo[K]) & (S[J] >= 0) & (S[K] >= 0)
    U = np.stack([upper(t, hi[J], np.minimum(0.05, np.sqrt(np.maximum(hi[J], 0)))) for t in T], 1)
    L = np.stack([lower(t, pi, lo[K], 0.05) for t in T], 1)
    named = ok[:, None] & (U < L - 1e-12)
    out["softmcc_guarantee"] = [int(named.sum()), int((named & (cost[J] > cost[K])).sum())]
    out["inside"] = [int(np.isfinite(lo).sum()), int(len(lo))]
    for name, v in (("brier", s), ("softmcc", S)):
        for g, q in groups.items():
            idx = np.flatnonzero(q)
            w = int(idx[np.argmax(v[idx])])
            best = np.minimum(cost[idx].min(0) / (100 * n), constant_risk(T, pi2)) if g != "all" else options
            out["choice"][name + ":" + g] = {"family": FAMILIES[fam[w]], "treatment": int(tr[w]), "loss": (cost[w] / (100 * n) - best).tolist()}
    return out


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
    ids = sorted({r["data_id"] for r in R})
    res = {"units": 140, "datasets": 28, "rows": ROWS, "thresholds": T.tolist(), "levels": LEVELS, "pairs": {}, "choice": {}}
    for k in R[0]["pairs"]:
        res["pairs"][k] = np.sum([r["pairs"][k] for r in R], 0).tolist()
    assert res["pairs"]["brier:all"][2] == [223135, 5863, 2] and res["pairs"]["brier:all"][1][1:] == [8563, 5], res["pairs"]["brier:all"]
    cl = np.array([r["screen"]["classifiers"] for r in R])
    dis = np.array([r["screen"]["discarded"] for r in R])                                      # unit x level x threshold
    share = dis / cl[:, None, None]
    res["screening"] = {
        "others_per_table": [int(cl.min()), float(cl.mean()), int(cl.max())], "tables": int(len(R) * len(T)), "comparisons_with_best": int(cl.sum() * len(T)),
        "discarded": dis.sum((0, 2)).tolist(), "contradicted": np.sum([r["screen"]["contradicted"] for r in R], 0).tolist(),
        "share_by_threshold": {str(x): share[:, l].mean(0).tolist() for l, x in enumerate(LEVELS)},
        "discarded_by_threshold": {str(x): dis[:, l].sum(0).tolist() for l, x in enumerate(LEVELS)},
        "tables_with_a_discard": [int((dis[:, l] > 0).sum()) for l in range(len(LEVELS))],
        "tables_with_a_discard_by_threshold": {str(x): (dis[:, l] > 0).sum(0).tolist() for l, x in enumerate(LEVELS)},
        "datasets_with_a_discard": [int(sum(any(dis[u, l].sum() > 0 for u, r in enumerate(R) if r["data_id"] == d) for d in ids)) for l in range(len(LEVELS))]}
    res["softmcc_guarantee_0.05"] = np.sum([r["softmcc_guarantee"] for r in R], 0).tolist()
    res["mean_prediction_within_0.05"] = np.sum([r["inside"] for r in R], 0).tolist()
    for k in R[0]["choice"]:
        x = np.array([r["choice"][k]["loss"] for r in R])
        by = np.array([x[[r["data_id"] == d for r in R]].mean() for d in ids])
        fams = [r["choice"][k]["family"] + "/" + str(r["choice"][k]["treatment"]) for r in R]
        res["choice"][k] = {"mean_loss": float(x.mean()), "largest_loss": float(x.max()), "dataset_mean_loss": by.tolist(), "naive_bayes_raw": int(sum(f == "gaussian_nb/0" for f in fams))}
    for g in ("all", "raw", "recalibrated"):
        b, c = (np.array(res["choice"][n + ":" + g]["dataset_mean_loss"]) for n in ("brier", "softmcc"))
        res["choice"]["compare:" + g] = {"softmcc_smaller": int((c < b - 1e-15).sum()), "equal": int((abs(c - b) <= 1e-15).sum()), "softmcc_larger": int((c > b + 1e-15).sum())}
    S, s = (np.concatenate([r[k] for r in R]) for k in ("S", "s"))
    tr, fam = np.concatenate([r["treatment"] for r in R]), np.concatenate([r["family"] for r in R])
    res["difference"] = {}
    for lab, q in (("raw", tr == 0), ("raw without naive Bayes", (tr == 0) & (fam != "gaussian_nb")), ("naive Bayes raw", (tr == 0) & (fam == "gaussian_nb")), ("recalibrated", tr != 0), ("sigmoid", tr == 1), ("isotonic", tr == 2)):
        d = (S - s)[q]
        res["difference"][lab] = {"n": int(q.sum()), "median": float(np.median(d)), "q05": float(np.quantile(d, 0.05)), "q95": float(np.quantile(d, 0.95)), "within_0.02": float((abs(d) < 0.02).mean()), "within_0.05": float((abs(d) < 0.05).mean()),
                                  "median_S": float(np.median(S[q])), "median_s": float(np.median(s[q])), "correlation": float(np.corrcoef(S[q], s[q])[0, 1])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    np.savez_compressed(a.out.with_suffix(".npz"), S=S, s=s, treatment=tr, family=fam, data_id=np.concatenate([[r["data_id"]] * len(r["S"]) for r in R]))
    print(json.dumps(res, indent=1)[:9000])


if __name__ == "__main__":
    main()
