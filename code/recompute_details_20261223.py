"""Second set of recomputations: signed displacement, the exact-means row of the regime map, sizes of the
evaluation blocks and the failed calibrations. No fit. Output: work/descriptive_counts_20261223/recompute_details.json."""
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("SOFTMCC_WORK", Path(__file__).resolve().parents[1] / "work")).resolve()
RUN = WORK / "main_run"
PRED = RUN / "run/aggregate/predictions.csv"
UNITS = WORK / "information_resolution/stored/main/units"
OUT = WORK / "descriptive_counts_20261223"
OUT.mkdir(parents=True, exist_ok=True)
res = OrderedDict()


def say(k, v):
    res[k] = v
    print(k, "=", v, flush=True)


f = pd.read_csv(PRED, usecols=["control_kind", "data_id", "seed", "model", "calibration", "y", "p"],
                dtype={"control_kind": "category", "model": "category", "calibration": "category"})
say("control_kinds", {str(k): int(v) for k, v in f["control_kind"].value_counts().items()})
f = f[f["control_kind"] == "main"]
g = f.groupby(["data_id", "seed", "model", "calibration", "y"], observed=True)["p"].agg(["mean", "size"]).unstack("y")
m = pd.DataFrame({"b": g[("mean", 0)], "a": g[("mean", 1)], "n0": g[("size", 0)], "n1": g[("size", 1)]}).reset_index()
m["pi"] = m["n1"] / (m["n0"] + m["n1"])
u, v = np.sqrt(m["b"] * (1 - m["b"])), np.sqrt(m["a"] * (1 - m["a"]))
m["cat"] = np.where((u == 0) & (v == 0), "perfect", np.where((u == 0) | (v == 0), "boundary", "interior"))
with np.errstate(divide="ignore", invalid="ignore"):
    m["q"] = u / (u + v)            # one zero factor gives the limiting location 0 or 1
e = m[m["cat"] != "perfect"].copy()
e["disp"] = e["q"] - e["pi"]
tab = e.groupby(["data_id", "calibration"], observed=True)["disp"].median().unstack()
for c in ("raw", "sigmoid", "isotonic"):
    x = tab[c]
    idx = np.random.default_rng(26082026).integers(0, 12, size=(2000, 12))
    lo, hi = np.quantile(np.median(x.to_numpy()[idx], axis=1), [.025, .975])
    say("displacement_" + c, [int((e["calibration"] == c).sum()), int(((e["calibration"] == c) & (e["cat"] == "boundary")).sum())]
        + [round(float(z), 4) for z in (x.median(), x.quantile(.25), x.quantile(.75), lo, hi)])
bn = m[(m["data_id"] == 1462) & (m["calibration"] == "isotonic")]["cat"].value_counts().to_dict()
say("banknote_isotonic", {str(k): int(v_) for k, v_ in bn.items()})
say("boundary_elsewhere", m[(m["cat"] == "boundary") & ~((m["data_id"] == 1462) & (m["calibration"] == "isotonic"))][["data_id", "calibration"]].astype(str).values.tolist())
sizes = (m["n0"] + m["n1"]).groupby(m["data_id"]).agg(["min", "max"])
say("evaluation_block_sizes", {int(k): [int(r["min"]), int(r["max"])] for k, r in sizes.iterrows()})
# exact-means row of the regime map: every unit has its population file
T9 = np.round(np.arange(1, 10) / 10, 1)
acc = {}
for name in sorted(os.listdir(UNITS)):
    if name == "synthetic":
        continue
    z = np.load(os.path.join(UNITS, name, "attempt_001", "population.npz"))
    a, b, n1, n0 = z["a"], z["b"], z["p1"].shape[0], z["p0"].shape[0]
    pi, k = n1 / (n1 + n0), len(a)
    iu = np.triu_indices(k, 1)
    d = int(name.split("_")[0][1:])
    for pv in ("source", .05, .20, .50):
        w = pi if pv == "source" else pv
        for co in ("unit", "aligned"):
            for ti, t in enumerate(T9):
                w1, w0 = (w, 1 - w) if co == "unit" else (w * (1 - t), (1 - w) * t)
                lo = w1 * np.maximum(0, 1 - a / t) + w0 * np.maximum(0, (b - t) / (1 - t))
                hi = w1 * np.minimum(1, (1 - a) / (1 - t)) + w0 * np.minimum(1, b / t)
                sep = ((hi[iu[0]] + 1e-12 < lo[iu[1]]) | (hi[iu[1]] + 1e-12 < lo[iu[0]])).mean()
                acc.setdefault((pv, co, ti), {}).setdefault(d, []).append(((hi - lo).mean() / (w1 + w0), sep, (hi - lo).mean()))
W = {k_: np.mean([np.mean([x[0] for x in v_]) for v_ in dd.values()]) for k_, dd in acc.items()}
C = {k_: np.mean([np.mean([x[1] for x in v_]) for v_ in dd.values()]) for k_, dd in acc.items()}
say("regime_exact_means", [len(W), round(min(W.values()), 6), round(max(W.values()), 6), round(max(W.values()) / min(W.values()), 3), round(min(C.values()), 6), round(max(C.values()), 6)])
pr = acc[("source", "unit", 4)]
say("primary_exact_width_by_dataset", {k_: round(float(np.mean([x[2] for x in v_])), 4) for k_, v_ in pr.items()})
say("primary_exact_width", round(float(np.mean([np.mean([x[2] for x in v_]) for v_ in pr.values()])), 4))
# failures and controls
cf = pd.read_csv(RUN / "run/aggregate/calibration_failures.csv")
say("failure_columns", list(cf.columns))
for c in ("dataset", "model", "calibration"):
    if c in cf.columns:
        say("failures_by_" + c, {str(k_): int(v_) for k_, v_ in cf[c].value_counts().items()})
json.dump(res, open(OUT / "recompute_details.json", "w", encoding="utf-8"), indent=1)
