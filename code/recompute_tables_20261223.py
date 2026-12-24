"""Independent recomputation of printed numbers from the saved predictions of the main run.

Written from the definitions in the article, without importing the analysis code. Covers Tables 4 and 5, the ranges over
the q grid, Supplementary Tables S1, S2, S5 and S6 (point values), the pairs available for matching and the near-match
gap in evaluation observations. No model fit. Output: work/descriptive_counts_20261223/recompute_tables.json.
"""
import json
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WORK = Path(os.environ.get("SOFTMCC_WORK", Path(__file__).resolve().parents[1] / "work")).resolve()
PRED = WORK / "main_run/run/aggregate/predictions.csv"
OUT = WORK / "descriptive_counts_20261223/recompute_tables.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
res = OrderedDict()


def say(k, v):
    res[k] = v
    print("%6.1fs  %s = %s" % (time.time() - t0, k, v), flush=True)


def med_iqr(x):
    x = np.asarray(x, float)
    return [float(np.median(x)), float(np.quantile(x, .25)), float(np.quantile(x, .75))]


f = pd.read_csv(PRED, usecols=["control_kind", "data_id", "seed", "model", "calibration", "eval_row", "y", "p"],
                dtype={"control_kind": "category", "model": "category", "calibration": "category"})
f = f[f["control_kind"] == "main"]
rows = []
T9 = np.round(np.arange(1, 10) / 10, 1)
for key, g in f.groupby(["data_id", "seed", "model", "calibration"], observed=True):
    y = g["y"].to_numpy()
    p = g["p"].to_numpy(float)
    p1, p0 = p[y == 1], p[y == 0]
    n1, n0 = len(p1), len(p0)
    a, b = p1.mean(), p0.mean()
    r = stats.rankdata(np.concatenate([p1, p0]))
    auc = (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    row = dict(data_id=key[0], seed=key[1], model=key[2], cal=key[3], n1=n1, n0=n0, n=n1 + n0,
               pi=n1 / (n1 + n0), a=a, b=b, B=float(np.mean((p - y) ** 2)), auc=float(auc),
               d0=float(np.mean(p - y)), d1=float(np.mean(p * (p - y))))
    for t in T9:
        row["fnr%.1f" % t] = float(np.mean(p1 < t))
        row["fpr%.1f" % t] = float(np.mean(p0 >= t))
    rows.append(row)
m = pd.DataFrame(rows)
say("cells", int(len(m)))
assert len(m) == 2134
say("cells_by_calibration", {str(k): int(v) for k, v in m["cal"].value_counts().items()})
Q = np.round(np.arange(1, 100) / 100, 2)
A, B_ = m["a"].to_numpy(), m["b"].to_numpy()


def S(a, b, q):
    mq = q * a + (1 - q) * b
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) * np.sqrt(q * (1 - q) / (mq * (1 - mq)))


prof = np.stack([S(A, B_, q) for q in Q], axis=1)
say("orientation_all_positive", bool((A > B_).all()))
u, v = np.sqrt(B_ * (1 - B_)), np.sqrt(A * (1 - A))
sup = np.abs(A - B_) / np.sqrt(A + B_ - 2 * A * B_ + 2 * u * v)
say("boundary_or_degenerate_cells", int(((u == 0) | (v == 0)).sum()))
say("constant_perfect_cells", int(((u == 0) & (v == 0)).sum()))
m["S_pi"] = [float(S(x.a, x.b, x.pi)) for x in m.itertuples()]
m["sup"] = sup
m["inc"] = m["sup"] - m["S_pi"].abs()
m["width"] = (m["pi"] * (np.minimum(1, (1 - m["a"]) / .5) - np.maximum(0, 1 - m["a"] / .5))
              + (1 - m["pi"]) * (np.minimum(1, m["b"] / .5) - np.maximum(0, (m["b"] - .5) / .5)))
m["err"] = m["pi"] * m["fnr0.5"] + (1 - m["pi"]) * m["fpr0.5"]


def tau_table(frame, prof_, val="B"):
    """dataset-level mean tau_b between S_q and -val: average over q, then over splits."""
    out = {}
    for (d, s, c), idx in frame.groupby(["data_id", "seed", "cal"], observed=True).indices.items():
        z = -frame[val].to_numpy()[idx]
        taus = [stats.kendalltau(np.round(prof_[idx, j], 14), np.round(z, 14)).statistic for j in range(prof_.shape[1])]
        out[(d, s, c)] = np.array(taus, float)
    return out


tt = tau_table(m, prof)
spl = pd.Series({k: np.nanmean(v_) for k, v_ in tt.items()})
ds = spl.groupby(level=[0, 2]).mean().unstack()
for c in ("raw", "sigmoid", "isotonic"):
    say("T4_tau_" + c, [round(x, 4) for x in med_iqr(ds[c])])
inc = m.groupby(["data_id", "cal"], observed=True)["inc"].median().unstack()
wid = m.groupby(["data_id", "cal"], observed=True)["width"].median().unstack()
for c in ("raw", "sigmoid", "isotonic"):
    say("T4_increase_" + c, [round(x, 4) for x in med_iqr(inc[c])])
    say("T4_width_" + c, [round(x, 4) for x in med_iqr(wid[c])])


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    r = p[o] * len(p) / (np.arange(len(p)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty_like(r)
    q[o] = np.minimum(r, 1)
    return q


def contrasts(tab, pairs, name):
    p, d = [], []
    for x, y_ in pairs:
        diff = (tab[x] - tab[y_]).to_numpy()
        d.append(float(np.median(diff)))
        p.append(float(stats.wilcoxon(diff, alternative="two-sided", method="exact").pvalue))
    say(name, [dict(contrast="%s-%s" % k, diff=round(d_, 5), p=float("%.4g" % p_), bh=float("%.4g" % q_))
               for k, d_, p_, q_ in zip(pairs, d, p, bh(p))])


PR = [("sigmoid", "raw"), ("isotonic", "raw")]
contrasts(ds, PR, "T5_rank")
contrasts(inc, PR, "T5_increase")
contrasts(wid, PR, "T5_width")
# q-level dataset medians and their range across the grid
for c in ("raw", "sigmoid", "isotonic"):
    per_q = pd.DataFrame({k: v_ for k, v_ in tt.items() if k[2] == c}).T
    per_ds = per_q.groupby(level=0).mean()
    mq = per_ds.median(axis=0)
    say("tau_grid_range_" + c, [round(float(mq.min()), 3), round(float(mq.max()), 3)])
# common-model set
key3 = m.groupby(["data_id", "seed", "model"], observed=True)["cal"].transform("count")
cm = m[key3 == 3].reset_index(drop=True)
nmod = cm[cm["cal"] == "raw"].groupby(["data_id", "seed"]).size()
say("common_set_below_six", [int((nmod < 6).sum()), int(len(nmod)), int(nmod.min())])
prof_c = np.stack([S(cm["a"].to_numpy(), cm["b"].to_numpy(), q) for q in Q], axis=1)
tc = tau_table(cm, prof_c)
dc = pd.Series({k: np.nanmean(v_) for k, v_ in tc.items()}).groupby(level=[0, 2]).mean().unstack()
# shrinkage comparators on raw scores of the common set
raw_c = cm[cm["cal"] == "raw"].reset_index(drop=True)
for lam in (.50, .75):
    s_ = raw_c.copy()
    pi_ = s_["pi"].to_numpy()
    s_["a"], s_["b"] = pi_ + lam * (raw_c["a"] - pi_), pi_ + lam * (raw_c["b"] - pi_)
    # E(P_l - Y)^2 from stored moments: E P^2 = d1 + E(PY) = d1 + pi a ; E P = pi + d0
    EP2, EP = raw_c["d1"] + pi_ * raw_c["a"], pi_ + raw_c["d0"]
    EPl2 = pi_ ** 2 * (1 - lam) ** 2 + 2 * lam * (1 - lam) * pi_ * EP + lam ** 2 * EP2
    s_["B"] = EPl2 - 2 * pi_ * s_["a"] + pi_
    pr = np.stack([S(s_["a"].to_numpy(), s_["b"].to_numpy(), q) for q in Q], axis=1)
    ts = tau_table(s_, pr)
    dc["shrink%.2f" % lam] = pd.Series({k: np.nanmean(v_) for k, v_ in ts.items()}).groupby(level=0).mean()
contrasts(dc, PR, "T5_common")
say("T5_common_minima", [round(float((dc[c] - dc["raw"]).min()), 3) for c in ("sigmoid", "isotonic")])
contrasts(dc, [("shrink0.50", "raw"), ("shrink0.75", "raw")], "T5_shrink_raw")
contrasts(dc, [("sigmoid", "shrink0.50"), ("isotonic", "shrink0.50"), ("sigmoid", "shrink0.75"), ("isotonic", "shrink0.75")],
          "T5_cal_shrink")
# departure association: per dataset Spearman over split/treatment/q cells
rho = []
for d, g in m.groupby("data_id"):
    x, y_ = [], []
    for (s, c), idx in g.groupby(["seed", "cal"], observed=True).indices.items():
        gg = g.iloc[idx]
        dep = float(np.sqrt(gg["d0"] ** 2 + gg["d1"] ** 2).mean())
        x += [dep] * len(Q)
        y_ += list(1 - tt[(d, s, c)])
    x, y_ = np.array(x), np.array(y_)
    ok = ~np.isnan(y_)
    rho.append(float(stats.spearmanr(x[ok], y_[ok]).statistic))
say("departure_spearman_median", round(float(np.median(rho)), 3))
# top model change under the supremum
chg = tot = 0
for k, g in m.groupby(["data_id", "seed", "cal"], observed=True):
    tot += 1
    chg += int(g["model"].iloc[int(np.argmax(g["S_pi"].abs().to_numpy()))] != g["model"].iloc[int(np.argmax(g["sup"].to_numpy()))])
say("top_model_changed", [chg, tot])
# near matches
panels = {k: g.reset_index(drop=True) for k, g in m.groupby(["data_id", "seed"])}
tot_pairs = same_pairs = 0
rec = []
for (d, s), g in panels.items():
    i, j = np.triu_indices(len(g), 1)
    same = (g["model"].to_numpy(object)[i] == g["model"].to_numpy(object)[j])
    tot_pairs += len(i)
    same_pairs += int(same.sum())
    ab = np.hypot(g["a"].to_numpy()[i] - g["a"].to_numpy()[j], g["b"].to_numpy()[i] - g["b"].to_numpy()[j])
    db = np.abs(g["B"].to_numpy()[i] - g["B"].to_numpy()[j])
    du = np.abs(g["auc"].to_numpy()[i] - g["auc"].to_numpy()[j])
    gaps = {}
    for t in T9:
        e = (g["pi"] * g["fnr%.1f" % t] + (1 - g["pi"]) * g["fpr%.1f" % t]).to_numpy()
        gaps[t] = np.abs(e[i] - e[j])
    rec.append(pd.DataFrame({"d": d, "same": same, "ab": ab, "brier": db, "auc": du, "n": g["n"].iloc[0],
                             **{"g%.1f" % t: gaps[t] for t in T9}}))
pr = pd.concat(rec, ignore_index=True)
say("pairs_available_same", [tot_pairs, same_pairs])
nm = {}
for crit in ("ab", "brier", "auc"):
    for tol in (.0025, .005, .010):
        z = pr[pr[crit] <= tol]
        out = {}
        for st, zz in (("pooled", z), ("same", z[z["same"]]), ("different", z[~z["same"]])):
            md = zz.groupby("d")["g0.5"].median()
            out[st] = [int(len(zz)), int(len(md)), round(float(md.median()), 5)]
        nm["%s_%.4f" % (crit, tol)] = out
        if crit == "ab":
            mx = z.groupby("d")["g0.5"].max()
            out["max"] = [round(float(mx.median()), 4), round(float(mx.max()), 4), int((z.groupby("d").size() < 5).sum())]
say("near_match", nm)
say("near_match_thresholds_0.005", {c: [round(float(pr[pr[c] <= .005].groupby("d")["g%.1f" % t].median().median()), 5) for t in T9]
                                    for c in ("ab", "brier", "auc")})
z = pr[pr["ab"] <= .005]
neval = z.groupby("d").apply(lambda q_: float(np.median(q_["g0.5"]) * q_["n"].iloc[0]), include_groups=False)
say("near_match_in_observations", [round(float(neval.min()), 2), round(float(neval.max()), 2), round(float(neval.median()), 2)])
inside = (m["b"] <= .5) & (.5 <= m["a"])
say("count_sentence", dict(forecasts=int(inside.sum()), panels=int(inside.groupby([m["data_id"], m["seed"]]).all().sum()),
                           of=[int(len(m)), int(len(panels))]))
which = inside.groupby([m["data_id"], m["seed"]]).all().groupby(level=0).sum()
say("count_panels_by_dataset", {int(k): int(v_) for k, v_ in which.items()})
wrong_a, wrong_b = m["a"] < .5, m["b"] > .5
say("wrong_side", dict(a_below=int(wrong_a.sum()), b_above=int(wrong_b.sum()), both=int((wrong_a & wrong_b).sum())))
mf = pd.Series({int(k): str(v_) for k, v_ in zip([31, 37, 44, 1462, 1489, 1494, 1480, 1510, 1068, 1067, 310, 40701],
                                                 ["credit-g", "diabetes", "spambase", "banknote", "phoneme", "qsar", "ilpd", "wdbc", "pc1",
                                                  "kc1", "mammography", "churn"])})
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
