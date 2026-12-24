"""Exact recount of the AUC near-matches (Supplementary Section S4, text after Table S5).

Compares two memberships of |AUC_i - AUC_j| <= tolerance on the saved forecasts:
  locked  floating-point rank formula of near_match_gaps.py (re-typed here from its definition);
  exact   integer arithmetic: 2*wins + ties, compared as rational numbers, inclusive at the tolerance.
For both it recomputes pair counts, dataset medians, median of dataset medians and percentile intervals
(2,000 dataset draws, datasets in ascending OpenML order, generator reset to seed 4092026 per cell).
Read only; no fit, no new sampling. Output: work/descriptive_counts_20261223/auc_exact_recount.json.
"""
import json
import os
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("SOFTMCC_WORK", Path(__file__).resolve().parents[1] / "work")).resolve()
PRED = WORK / "main_run/run/aggregate/predictions.csv"
OUT = WORK / "descriptive_counts_20261223"
OUT.mkdir(parents=True, exist_ok=True)
f = pd.read_csv(PRED, usecols=["control_kind", "data_id", "seed", "model", "calibration", "y", "p"],
                dtype={"control_kind": "category", "model": "category", "calibration": "category"})
f = f[f["control_kind"] == "main"]
T9 = np.round(np.arange(1, 10) / 10, 1)
rows, err = [], []
for key, g in f.groupby(["data_id", "seed", "model", "calibration"], observed=True):
    y, p = g["y"].to_numpy(), g["p"].to_numpy(float)
    p1, p0 = p[y == 1], p[y == 0]
    n1, n0 = len(p1), len(p0)
    s0 = np.sort(p0, kind="stable")
    lo, hi = np.searchsorted(s0, p1, "left"), np.searchsorted(s0, p1, "right")
    U2 = int(lo.sum() + hi.sum())
    w1, w0 = np.full(n1, 1 / n1), np.full(n0, 1 / n0)
    cum = np.concatenate(([0.0], np.cumsum(w0)))
    locked = float(np.dot(w1, cum[lo] + 0.5 * (cum[hi] - cum[lo])))
    rows.append((key[0], key[1], str(key[2]), n1, n0, U2, locked))
    err.append([(p1 < t).sum() + (p0 >= t).sum() for t in T9])
m = pd.DataFrame(rows, columns=["d", "s", "model", "n1", "n0", "U2", "locked"])
E = np.array(err, int)
bank = []
for (d, s), idx in m.groupby(["d", "s"]).indices.items():
    i, j = np.triu_indices(len(idx), 1)
    i, j = idx[i], idx[j]
    n1, n0 = int(m["n1"].iloc[idx[0]]), int(m["n0"].iloc[idx[0]])
    U, L, mod = m["U2"].to_numpy(), m["locked"].to_numpy(), m["model"].to_numpy(object)
    bank.append(pd.DataFrame({"d": d, "same": mod[i] == mod[j], "du": np.abs(U[i] - U[j]), "den": 2 * n1 * n0,
                              "dl": np.abs(L[i] - L[j]), **{"g%.1f" % t: np.abs(E[i, k] - E[j, k]) / (n1 + n0) for k, t in enumerate(T9)}}))
q = pd.concat(bank, ignore_index=True)
assert len(q) == 17924


def summary(z, col):
    md = z.groupby("d")[col].median()          # ascending OpenML identifier
    v = md.to_numpy()
    idx = np.random.default_rng(4092026).integers(0, len(v), size=(2000, len(v)))
    lo, hi = np.quantile(np.median(v[idx], axis=1), [.025, .975])
    return dict(pairs=int(len(z)), datasets=int(len(v)), median=round(float(np.median(v)), 5), interval=[round(float(lo), 5), round(float(hi), 5)])


out, moved = {}, []
for tol in ("0.0025", "0.005", "0.010"):
    T = Fraction(tol)
    ex = np.array([Fraction(int(a), int(b)) <= T for a, b in zip(q["du"], q["den"])])
    lk = (q["dl"] <= float(tol)).to_numpy()
    sm = q["same"].to_numpy()
    cell = {"membership_changed": int((ex != lk).sum()), "only_exact": int((ex & ~lk).sum()), "only_locked": int((~ex & lk).sum()),
            "pairs_exactly_on_tolerance": int(sum(Fraction(int(a), int(b)) == T for a, b in zip(q["du"], q["den"])))}
    for name, mask in (("pooled", np.ones(len(q), bool)), ("same", sm), ("different", ~sm)):
        a, b = summary(q[lk & mask], "g0.5"), summary(q[ex & mask], "g0.5")
        cell[name] = {"locked": a, "exact": b, "medians_and_intervals_equal": a["median"] == b["median"] and a["interval"] == b["interval"]}
    if tol == "0.005":
        th = {}
        for t in T9:
            a, b = summary(q[lk], "g%.1f" % t), summary(q[ex], "g%.1f" % t)
            th["%.1f" % t] = {"locked": [a["median"], a["interval"]], "exact": [b["median"], b["interval"]], "equal": a["median"] == b["median"] and a["interval"] == b["interval"]}
        cell["thresholds"] = th
    out[tol] = cell
out["created_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
json.dump(out, open(OUT / "auc_exact_recount.json", "w", encoding="utf-8"), indent=1)
for k, v in out.items():
    print(k, json.dumps(v))
