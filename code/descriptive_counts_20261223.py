"""Counts on class means, supremum locations and the retraining control (Sections 5.4 to 5.6, Supplementary Section S8).

Route 1 reads the saved predictions of the main run and works in exact rational arithmetic (every float64 is a dyadic
rational), so that comparisons at the threshold and ties between interval ends are decided without rounding.
Route 2 uses other records: the class-wise scores of the resampling experiment (float arithmetic, tolerance 1e-12 of the
experiment), the completed displacement for the supremum locations, and the control summary for the range of S_pi.
No fit, no sampling. Output: work/descriptive_counts_20261223/descriptive_counts.json.
"""
import csv
import json
import os
import time
from collections import OrderedDict
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("SOFTMCC_WORK", Path(__file__).resolve().parents[1] / "work")).resolve()
RUN = WORK / "main_run"
OUT = WORK / "descriptive_counts_20261223"
OUT.mkdir(parents=True, exist_ok=True)
PRED = RUN / "run/aggregate/predictions.csv"
UNITS = WORK / "information_resolution/stored/main/units"
DISP = Path(__file__).resolve().parents[1] / "displacement/results/dataset_medians.csv"
CTRL = RUN / "controls/aggregate"
t0 = time.time()
res = OrderedDict()


def say(k, v):
    res[k] = v
    print("%6.1fs  %s = %s" % (time.time() - t0, k, v), flush=True)


f = pd.read_csv(PRED, usecols=["control_kind", "data_id", "seed", "model", "calibration", "y", "p"],
                dtype={"control_kind": "category", "model": "category", "calibration": "category"})
f = f[f["control_kind"] == "main"]
say("rows_main", int(len(f)))

# ------------------------------------------------------------------ route 1: exact sums
SCALE = 1 << 1074                       # every finite float64 is an integer multiple of 2**-1074


def exact_sum(x):
    s = 0
    for v in x:
        n, d = float(v).as_integer_ratio()
        s += n * (SCALE // d)
    return Fraction(s, SCALE)


cells = {}
for (d, s, m, c, y), g in f.groupby(["data_id", "seed", "model", "calibration", "y"], observed=True)["p"]:
    cells.setdefault((int(d), int(s)), {}).setdefault((str(m), str(c)), {})[int(y)] = (exact_sum(g.to_numpy()), int(len(g)))
say("panels", len(cells))
n_forecasts = sum(len(v) for v in cells.values())
say("forecasts", n_forecasts)
assert len(cells) == 120 and n_forecasts == 2134

inside = wrong_a = wrong_b = both = excluded = ties = tie_exc = 0
pairs = certified = 0
margins, all_in_panels, regret_ok = [], 0, True
wrong_by_dataset, forecasts_by_dataset = {}, {}
for key, panel in cells.items():
    L, U, inn, att_l, att_u = [], [], [], [], []
    for (S0, n0), (S1, n1) in ((v[0], v[1]) for v in panel.values()):
        n = n0 + n1
        a, b = S1 / n1, S0 / n0
        half = Fraction(1, 2)
        L.append((max(Fraction(0), n1 - 2 * S1) + max(Fraction(0), 2 * S0 - n0)) / n)
        U.append((min(Fraction(n1), 2 * (n1 - S1)) + min(Fraction(n0), 2 * S0)) / n)
        ok = b <= half <= a
        inn.append(ok)
        assert (L[-1] == 0) == ok and 0 <= L[-1] <= U[-1] <= 1
        att_l.append(not (half <= b < 1))      # is the lower end attained under the exact means?
        att_u.append(not (half <= a < 1))      # is the upper end attained under the exact means?
        inside += ok
        wrong_a += a < half
        wrong_b += b > half
        both += (a < half) and (b > half)
        forecasts_by_dataset[key[0]] = forecasts_by_dataset.get(key[0], 0) + 1
        wrong_by_dataset[key[0]] = wrong_by_dataset.get(key[0], 0) + (not ok)
    k = len(L)
    all_in_panels += all(inn)
    for i in range(k):
        others = [j for j in range(k) if j != i]
        mu = min(U[j] for j in others)
        excluded += mu < L[i]
        if mu == L[i]:
            ties += 1
            tie_exc += (not att_l[i]) or any(U[j] == L[i] and not att_u[j] for j in others)
        if not inn[i]:
            margins.append(float(mu - L[i]))
        pairs += len([j for j in others if j > i])
        certified += sum(1 for j in others if j > i and (U[i] < L[j] or U[j] < L[i]))
say("exact_inside", inside)
say("exact_wrong_side", dict(total=n_forecasts - inside, a_below=wrong_a, b_above=wrong_b, both=both))
say("exact_panels_all_inside", all_in_panels)
say("exact_excluded_forecasts", excluded)
say("exact_ties_min_upper_equals_lower", dict(ties=ties, ties_that_exclude_under_E_admissibility=tie_exc))
say("exact_pairs_and_disjoint_pairs", [pairs, certified])
say("exact_smallest_margin_minU_minus_L_wrong_side", dict(min=min(margins), median=float(np.median(margins)), count=len(margins)))
say("wrong_side_by_dataset", {str(k): [wrong_by_dataset[k], forecasts_by_dataset[k]] for k in sorted(wrong_by_dataset)})
assert inside + (wrong_a + wrong_b - both) == n_forecasts

# ------------------------------------------------------------------ route 2: saved populations, float arithmetic
r2 = dict(units=0, forecasts=0, wrong=0, a_below=0, b_above=0, pairs=0, disjoint_1e12=0, disjoint_strict=0, excluded_1e12=0, near_ties=0, largest_float_mean=0.0)
for name in sorted(os.listdir(UNITS)):
    if name == "synthetic":
        continue
    z = np.load(UNITS / name / "attempt_001" / "population.npz")
    a, b, n1, n0 = z["a"], z["b"], z["p1"].shape[0], z["p0"].shape[0]
    assert np.allclose(z["p1"].mean(0), a, atol=1e-12) and np.allclose(z["p0"].mean(0), b, atol=1e-12)
    pi, t = n1 / (n1 + n0), .5
    lo = pi * np.maximum(0, 1 - a / t) + (1 - pi) * np.maximum(0, (b - t) / (1 - t))
    hi = pi * np.minimum(1, (1 - a) / (1 - t)) + (1 - pi) * np.minimum(1, b / t)
    iu = np.triu_indices(len(a), 1)
    r2["units"] += 1
    r2["largest_float_mean"] = max(r2["largest_float_mean"], float(a.max()))
    r2["forecasts"] += len(a)
    r2["wrong"] += int(((a < t) | (b > t)).sum())
    r2["a_below"] += int((a < t).sum())
    r2["b_above"] += int((b > t).sum())
    r2["pairs"] += len(iu[0])
    r2["disjoint_1e12"] += int(((hi[iu[0]] + 1e-12 < lo[iu[1]]) | (hi[iu[1]] + 1e-12 < lo[iu[0]])).sum())
    r2["disjoint_strict"] += int(((hi[iu[0]] < lo[iu[1]]) | (hi[iu[1]] < lo[iu[0]])).sum())
    for i in range(len(a)):
        mu = np.delete(hi, i).min()
        r2["excluded_1e12"] += int(mu + 1e-12 < lo[i])
        r2["near_ties"] += int(abs(mu - lo[i]) <= 1e-9)
say("populations_route", r2)
# strict float comparisons are not evidence here: a stored mean of a perfect forecast can round to just above 1, which gives an upper end
# just below 0; the experiment therefore uses the tolerance 1e-12, and route 1 has no rounding at all
assert r2["wrong"] == n_forecasts - inside and r2["disjoint_1e12"] == certified == 0 and r2["excluded_1e12"] == excluded == 0
assert r2["near_ties"] == ties and tie_exc == 0

# ------------------------------------------------------------------ displacement signs
rows = []
for (d, s), panel in cells.items():
    for (m, c), v in panel.items():
        (S0, n0), (S1, n1) = v[0], v[1]
        a, b, pi = S1 / n1, S0 / n0, n1 / (n1 + n0)
        u, w = float(b * (1 - b)) ** .5, float(a * (1 - a)) ** .5
        if u == 0 and w == 0:
            continue
        rows.append((d, c, u / (u + w) - pi, u == 0 or w == 0))
e = pd.DataFrame(rows, columns=["d", "c", "disp", "boundary"])
med = e.groupby(["d", "c"])["disp"].median()
say("displacement_rows", dict(rows=int(len(e)), positive=int((e["disp"] > 0).sum()), zero=int((e["disp"] == 0).sum()), share_positive=round(float((e["disp"] > 0).mean()), 4),
                              boundary=int(e["boundary"].sum())))
say("displacement_dataset_medians", dict(count=int(len(med)), positive=int((med > 0).sum()), min=round(float(med.min()), 4), max=round(float(med.max()), 4)))
st = pd.read_csv(DISP)
say("displacement_stored_medians", dict(count=int(len(st)), positive=int((st["median_displacement"] > 0).sum()), min=round(float(st["median_displacement"].min()), 4),
                                        max=round(float(st["median_displacement"].max()), 4)))
j = st.set_index(["data_id", "calibration"])["median_displacement"]
say("displacement_max_difference_between_routes", float(max(abs(med[k] - j[k]) for k in med.index)))
neg = e[e["disp"] <= 0]
say("displacement_nonpositive_rows_by_dataset", {str(k): int(v) for k, v in neg.groupby("d").size().items()})

# ------------------------------------------------------------------ range of S_pi in the retraining control
va = pd.read_csv(CTRL / "resample_retrain_variation.csv")
say("control_range_stored", dict(rows=int(len(va)), max=float(va["range_softmcc_at_pi"].max()), max_a=float(va["range_a_across_training_prevalence"].max()),
                        max_b=float(va["range_b_across_training_prevalence"].max())))
cf = pd.read_csv(CTRL / "control_forecasts.csv")
say("control_kinds", {str(k): int(v) for k, v in cf["control_kind"].value_counts().items()})
g = cf[cf["control_kind"].str.contains("resample")].copy()
mq = g["pi_eval"] * g["a"] + (1 - g["pi_eval"]) * g["b"]
g["S"] = (g["a"] - g["b"]) * np.sqrt(g["pi_eval"] * (1 - g["pi_eval"]) / (mq * (1 - mq)))
out = {}
for how in ("mean", "median"):
    x = g.groupby(["data_id", "model", "calibration", "control_q"])["S"].agg(how)
    r = x.groupby(level=[0, 1, 2]).agg(lambda q: q.max() - q.min())
    out[how] = [int(len(r)), round(float(r.max()), 5)]
say("control_range_recomputed_from_forecasts", out)
say("control_range_upper_bound_three_decimals", float(np.ceil(va["range_softmcc_at_pi"].max() * 1000) / 1000))

res["created_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
(OUT / "descriptive_counts.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
