"""EXPLORATORY additions, made after the results of the locked test were known; they change no verdict.
1. Named orders by whether both estimated calibration errors are at most the tolerance.
2. Orders named with simultaneous confidence limits for prevalence and Brier scores (three standard errors, Supplementary Section S1.11) at r = 0 and r = 0.05.
3. Named and contradicted orders by threshold; the other rivals.
"""
import json

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parents[1]
from rule_lib import excludes  # noqa: E402


def limits(u):
    z = np.load(E / "run/main/units" / u / "scores.npz")
    y, P = z["y_report"][:1600].astype(float), z["p_report"][:, :1600]
    keep = np.flatnonzero(P[:, 0] != 65535)
    q = (P[keep] / 10000.0 - y) ** 2
    n = len(y)
    return u, keep, q.mean(1), q.std(1, ddof=1) / np.sqrt(n), y.mean(), n


def main():
    z = np.load(E / "run/main/analysis_1600/cells.npz")
    T, rs, sign, ids, seeds, J, K = (z[k] for k in ("thresholds", "tolerance", "sign", "data_id", "seed", "J", "K"))
    bad = sign > 0
    f = pd.read_csv(E / "run/main/analysis_1600/forecast_table.csv")
    fam = ("logistic_l2", "gaussian_nb", "knn_distance", "random_forest", "extra_trees", "hist_gradient_boosting")
    tr = ("raw", "sigmoid", "isotonic")
    r = {(a, b, 3 * fam.index(c) + tr.index(d)): e for a, b, c, d, e in zip(f.data_id, f.seed, f.family, f.treatment, f.rms_calibration_error)}
    rj = np.array([r[a, b, c] for a, b, c in zip(ids, seeds, J)])
    rk = np.array([r[a, b, c] for a, b, c in zip(ids, seeds, K)])
    out = {"note": "exploratory, after the results of the locked test were known"}
    for rho in (0.0, 0.02, 0.05, 0.10):
        N = rs > rho
        lim = max(rho, 0.0)
        good = (np.maximum(rj, rk) <= lim)[:, None]
        out["tolerance_%.2f" % rho] = {"both_errors_within": [int((N & good & bad).sum()), int((N & good).sum())], "one_error_above": [int((N & ~good & bad).sum()), int((N & ~good).sum())], "better_forecast_within": [int((N & bad & (rj <= lim)[:, None]).sum()), int((N & (rj <= lim)[:, None]).sum())]}
    both = (np.maximum(rj, rk) <= 0.05)[:, None]
    N = rs > 0
    out["tolerance_0_both_errors_at_most_0.05"] = [int((N & both & bad).sum()), int((N & both).sum()), int((N & ~both & bad).sum()), int((N & ~both).sum())]
    # does the tolerance bound hold? named at tolerance above the larger of the two estimated errors
    valid = rs > np.maximum(rj, rk)[:, None]
    out["tolerance_above_both_estimated_errors"] = [int((valid & bad).sum()), int(valid.sum()), len(np.unique(ids[valid.any(1)]))]
    out["named_but_tolerance_below_an_estimated_error"] = [int((N & ~valid & bad).sum()), int((N & ~valid).sum())]
    out["by_threshold_at_0.05"] = {"%.2f" % t: [int((rs[:, i] > 0.05).sum()), int(((rs[:, i] > 0.05) & bad[:, i]).sum())] for i, t in enumerate(T)}
    out["by_threshold_at_0"] = {"%.2f" % t: [int((rs[:, i] > 0).sum()), int(((rs[:, i] > 0) & bad[:, i]).sum())] for i, t in enumerate(T)}
    units = sorted({"d%d_s%d" % (a, b) for a, b in zip(ids, seeds)})
    with ProcessPoolExecutor(6) as p:
        L = {u: (keep, B, se, pi, n) for u, keep, B, se, pi, n in p.map(limits, units)}
    key = np.array(["d%d_s%d" % (a, b) for a, b in zip(ids, seeds)])
    res = {"limits_r0": np.zeros_like(bad), "limits_r005": np.zeros_like(bad)}
    for u in units:
        keep, B, se, pi, n = L[u]
        pos = {k: i for i, k in enumerate(keep)}
        s = np.flatnonzero(key == u)
        j, k = np.array([pos[x] for x in J[s]]), np.array([pos[x] for x in K[s]])
        far = np.clip(pi + np.where(T < 0.5, 3, -3) * np.sqrt(pi * (1 - pi) / n), 1 / n, 1 - 1 / n)[None]
        hi, lo = (B + 3 * se)[:, None], np.maximum(B - 3 * se, 0)[:, None]
        res["limits_r0"][s] = excludes(T[None], far, hi[j], 0.0, lo[k], 0.0)
        res["limits_r005"][s] = excludes(T[None], far, hi[j], np.minimum(0.05, np.sqrt(hi[j])), lo[k], 0.05)
    for k, N in res.items():
        out[k] = {"named": int(N.sum()), "contradicted": int((N & bad).sum()), "share_of_cells": float(N.mean()), "datasets": int(len(np.unique(ids[N.any(1)])))}
    g = E / "run/exploratory"
    g.mkdir(exist_ok=True)
    (g / "exploratory.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
