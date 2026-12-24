"""Ranges of a, b and S_pi over the training prevalences of the resample-and-retrain control (Section 5.6).

Reads controls/aggregate/control_forecasts.csv (36 resample-and-retrain units: 2 datasets x 2 models x 3 seeds x 3 training prevalences,
three treatments each). Two routes that share no code:
  A  pandas, stored column softmcc_at_pi, stored a and b;
  B  csv module, S_pi computed again from a, b and pi_eval, exact fractions for the means of a and b.
Ranges over the three training prevalences: of the three-seed means (12 rows), within one seed (36 cells), over all nine units of a row.
Every printed bound of the text is checked as an upper bound that is tight to its last digit. Writes
work/descriptive_counts_20261223/control_ranges.json.
"""
import csv
import datetime
import json
import math
import os
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import pandas as pd

WORK = Path(os.environ.get("SOFTMCC_WORK", Path(__file__).resolve().parents[1] / "work")).resolve()
F = WORK / "main_run/controls/aggregate/control_forecasts.csv"
OUT = WORK / "descriptive_counts_20261223"
OUT.mkdir(parents=True, exist_ok=True)
ROW, SEED, Q = ["dataset", "model", "calibration"], "seed", "control_q"

# route A
d = pd.read_csv(F)
kinds = sorted(d.control_kind.unique())
kind = [k for k in kinds if "retrain" in k]
assert len(kind) == 1, kinds
d = d[d.control_kind == kind[0]]
assert len(d) == 108 and d[Q].nunique() == 3 and d[SEED].nunique() == 3 and d.groupby(ROW).ngroups == 12, (len(d), d[Q].nunique(), d[SEED].nunique())
A = {}
for c, name in (("softmcc_at_pi", "S"), ("a", "a"), ("b", "b")):
    m = d.groupby(ROW + [Q])[c].mean().groupby(ROW)
    s = d.groupby(ROW + [SEED])[c]
    n = d.groupby(ROW)[c]
    A[name] = {"seed_mean": m.max() - m.min(), "one_seed": s.max() - s.min(), "nine_units": n.max() - n.min()}
raw = {name: A[name]["seed_mean"].xs("raw", level="calibration").max() for name in ("a", "b")}

# route B
rows = [r for r in csv.DictReader(open(F, encoding="utf-8-sig", newline="")) if r["control_kind"] == kind[0]]
cell = defaultdict(dict)
for r in rows:
    a, b, p = Fraction(r["a"]), Fraction(r["b"]), Fraction(r["pi_eval"])
    mean = p * a + (1 - p) * b
    s = float(a - b) * math.sqrt(float(p * (1 - p)) / float(mean * (1 - mean)))
    cell[tuple(r[k] for k in ROW)][(r[SEED], r[Q])] = (s, a, b)
assert len(cell) == 12 and all(len(v) == 9 for v in cell.values())


def spread(values):
    values = list(values)
    return float(max(values) - min(values))


B = {"S": {"seed_mean": {}, "one_seed": {}, "nine_units": {}}, "a": {"seed_mean": {}}, "b": {"seed_mean": {}}}
for key, v in cell.items():
    seeds, qs = sorted({k[0] for k in v}), sorted({k[1] for k in v})
    for j, name in enumerate(("S", "a", "b")):
        B[name]["seed_mean"][key] = spread(sum(v[(s, q)][j] for s in seeds) / 3 for q in qs)
    for s in seeds:
        B["S"]["one_seed"][key + (s,)] = spread(v[(s, q)][0] for q in qs)
    B["S"]["nine_units"][key] = spread(x[0] for x in v.values())
got = {
    "S_pi, three-seed mean": (float(A["S"]["seed_mean"].max()), max(B["S"]["seed_mean"].values())),
    "S_pi, within one seed": (float(A["S"]["one_seed"].max()), max(B["S"]["one_seed"].values())),
    "S_pi, nine units of a row": (float(A["S"]["nine_units"].max()), max(B["S"]["nine_units"].values())),
    "a, three-seed mean, raw": (float(raw["a"]), max(x for k, x in B["a"]["seed_mean"].items() if k[2] == "raw")),
    "b, three-seed mean, raw": (float(raw["b"]), max(x for k, x in B["b"]["seed_mean"].items() if k[2] == "raw")),
}
printed = {"S_pi, three-seed mean": 0.054, "S_pi, within one seed": 0.113, "a, three-seed mean, raw": 0.494, "b, three-seed mean, raw": 0.403}
ok = True
for k, (x, y) in got.items():
    agree = abs(x - y) < 1e-12
    text = ""
    if k in printed:
        # "at most": the printed bound is not below the value and less than one unit of the last digit above it;
        # "by as much as": the printed value is the value rounded to three decimals
        good = (0 <= printed[k] - x < 0.001) if k.startswith("S_pi") else round(x, 3) == printed[k]
        text = "printed %.3f %s" % (printed[k], "ok" if good else "WRONG")
        ok &= good
    ok &= agree
    print("%-28s A %.9f | B %.9f | %s | %s" % (k, x, y, "agree" if agree else "DISAGREE", text))
worst = max(B["S"]["one_seed"], key=B["S"]["one_seed"].get)
overall = {"a, three-seed mean, all treatments": float(A["a"]["seed_mean"].max()), "b, three-seed mean, all treatments": float(A["b"]["seed_mean"].max())}
print("largest single-seed range at", worst, "| cells above 0.054:", sum(x > 0.054 for x in B["S"]["one_seed"].values()), "of", len(B["S"]["one_seed"]), "|", overall)
(OUT / "control_ranges.json").write_text(json.dumps({
    "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "source": F.relative_to(WORK).as_posix(), "control_kind": kind[0],
    "ranges_over_the_training_prevalences": {k: {"route_A": x, "route_B": y, "printed": printed.get(k)} for k, (x, y) in got.items()},
    "largest_single_seed_range_at": list(worst), "all_treatments": overall, "all_ok": bool(ok)}, indent=1) + "\n", encoding="utf-8", newline="\n")
sys.exit(0 if ok else 1)
