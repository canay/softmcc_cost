"""Outcome of the synthetic panel for the calibrated pair of Example 1, from the arrays of the run (read only)

Question: in how many of the 200 replicates per sample size are the risk intervals of forecasts A and A' disjoint at t = 0.5 with symmetric unit
costs and prevalence 1/2, (1) with direct threshold-rate bands, (2) with bounds from the exact class means, (3) with confidence-adjusted mean bounds?
Two ways: from the stored rate estimates, and from the stored sampled counts with rates and radii computed again. They have to agree.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("SOFTMCC_WORK", Path(__file__).resolve().parents[2] / "work")).resolve()
U = WORK / "information_resolution/main/units/synthetic/attempt_001"
N, T, TI, M, ALPHA, TOL = [50, 200, 800, 3200, 12800], 0.5, 4, 18, 0.05, 1e-12
pop, est, cnt = (dict(np.load(U / (n + ".npz"))) for n in ("population", "sample_estimates", "sample_counts"))
meta = json.loads((U / "metadata.json").read_text(encoding="utf-8"))
assert meta["columns"][:2] == ["calibrated_two_atom", "calibrated_three_atom"], meta["columns"]
assert np.allclose(0.5 * (pop["fnr"][:2, TI] + pop["fpr"][:2, TI]), [0.2, 0.32]), "errors of the pair"


def band(x, e):
    return np.clip(x - e, 0, 1), np.clip(x + e, 0, 1)


def risk(r1, r0):
    return tuple(0.5 * a + 0.5 * b for a, b in zip(r1, r0))


def disjoint(a, b):
    return (a[1] + TOL < b[0]) | (b[1] + TOL < a[0])


def mean_bounds(a, b):
    r1 = np.maximum(0, 1 - a[1] / T), np.minimum(1, (1 - a[0]) / (1 - T))
    r0 = np.maximum(0, (b[0] - T) / (1 - T)), np.minimum(1, b[1] / T)
    return risk(r1, r0)


out = {}
for i, n in enumerate(N):
    c1, c0 = cnt["c1"][i], cnt["c0"][i]
    n1, n0 = int(c1[0].sum()), int(c0[0].sum())
    assert (c1.sum(1) == n1).all() and (c0.sum(1) == n0).all() and n1 + n0 == n
    e1, e0 = (math.sqrt(math.log(4 * M / ALPHA) / (2 * k)) for k in (n1, n0))
    assert np.allclose(sorted(est["epsilon"][i]), sorted([e1, e0]), atol=1e-12), (est["epsilon"][i], e1, e0)
    way = {}
    for name in ("stored estimates", "sampled counts"):
        if name == "stored estimates":
            fnr, fpr, a, b = est["fnr"][i][:, :2, TI], est["fpr"][i][:, :2, TI], est["a"][i][:, :2], est["b"][i][:, :2]
        else:
            q1, q0 = pop["p1"][:, :2], pop["p0"][:, :2]
            q1, q0 = (q1, q0) if q1.shape[0] == c1.shape[1] else (q1.T, q0.T)
            fnr, fpr = c1 @ (q1 < T) / n1, c0 @ (q0 >= T) / n0
            a, b = c1 @ q1 / n1, c0 @ q0 / n0
        direct = [risk(band(fnr[:, k], e1), band(fpr[:, k], e0)) for k in (0, 1)]
        conf = [mean_bounds(band(a[:, k], e1), band(b[:, k], e0)) for k in (0, 1)]
        plug = [mean_bounds((a[:, k],) * 2, (b[:, k],) * 2) for k in (0, 1)]
        way[name] = (int(disjoint(*direct).sum()), int(disjoint(*conf).sum()), int(disjoint(*plug).sum()), float(np.mean(direct[0][1] - direct[0][0])))
    assert way["stored estimates"][:3] == way["sampled counts"][:3], way
    out[n] = way["sampled counts"]
exact = [mean_bounds((np.array([pop["a"][k]]),) * 2, (np.array([pop["b"][k]]),) * 2) for k in (0, 1)]
print("exact class means: intervals", [tuple(round(float(v[0]), 4) for v in e) for e in exact], "disjoint:", bool(disjoint(*exact)[0]))
for n, (d, c, s, w) in out.items():
    print("n = %6d: direct bands separate the pair in %3d of 200 replicates, confidence-adjusted mean bounds in %d, plug-in bounds in %d; mean direct width of A %.4f" % (n, d, c, s, w))
