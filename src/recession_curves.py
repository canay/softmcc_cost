"""Second published comparison: probabilities of a decline in US real GDP from the Survey of Professional Forecasters against the intervals that their scores imply.

python recession_curves.py --data <folder with spf.gdp.long.rda> --out <folder>

Data: replication package of Dimitriadis, Gneiting, Jordan and Vogel (2024), github.com/TimoDimi/replication_triptych, file data/spf.gdp.long.rda.
Cases follow the script of their Table 3: target quarters from 1971-04-01 on for which the survey average (ID 0) and forecaster 65 both have forecasts one, two and four quarters ahead.
The six rows of the published Table 3 have to be reproduced first. The reading is the one of flare_curves.py and published_example.py, applied without a change.
"""
import argparse
import bz2
import json
from pathlib import Path

import numpy as np

from flare_curves import Reader, cost, isotonic
from rule_lib import constant_risk, excludes, lower, tolerance, upper, width_calibrated

HORIZONS = (1, 2, 4)
PUBLISHED = {("average", 1): (0.118, 0.045, 0.104, 0.177), ("forecaster 65", 1): (0.143, 0.019, 0.053, 0.177), ("average", 2): (0.144, 0.043, 0.075, 0.177),
             ("forecaster 65", 2): (0.207, 0.043, 0.013, 0.177), ("average", 4): (0.177, 0.018, 0.018, 0.177), ("forecaster 65", 4): (0.212, 0.036, 0.001, 0.177)}   # Brier score, MCB, DSC, UNC
DAY0 = np.datetime64("1970-01-01")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    d = Reader(bz2.decompress((a.data / "spf.gdp.long.rda").read_bytes())).file()["spf.gdp.long"]
    col = {k: np.asarray(d[k], float) for k in ("DATE.issued", "DATE.FC.due", "FC.Horizon", "ID", "Prob.Forecast", "gdp.first.recess")}
    start = float((np.datetime64("1971-04-01") - DAY0).astype(int))
    table = {}
    for who, number in (("average", 0), ("forecaster 65", 65)):
        for h in HORIZONS:
            m = (col["ID"] == number) & (col["FC.Horizon"] == h) & (col["DATE.FC.due"] >= start)
            v = {}
            for due, issued, p, y in zip(col["DATE.FC.due"][m], col["DATE.issued"][m], col["Prob.Forecast"][m], col["gdp.first.recess"][m]):
                assert due not in v, "one forecast per target quarter and horizon"
                if not np.isnan([due, issued, p, y]).any():
                    v[due] = (p, y)
            table[who, h] = v
    due = sorted(set.intersection(*(set(v) for v in table.values())))
    y = np.array([table["average", 1][q][1] for q in due])
    X = {k: np.array([v[q][0] for q in due]) for k, v in table.items()}
    assert all((np.array([v[q][1] for q in due]) == y).all() for v in table.values()) and set(np.unique(y)) == {0.0, 1.0}
    assert all((x >= 0).all() and (x <= 1).all() for x in X.values())
    pi, V = float(y.mean()), float(y.mean() * (1 - y.mean()))
    t = np.linspace(0.001, 0.999, 999)
    first, last = (str(DAY0 + np.timedelta64(int(q), "D")) for q in (due[0], due[-1]))
    out = {"quarters": len(due), "first_target": first, "last_target": last, "events": int(y.sum()), "event_rate": pi, "V": V, "constant_cost_at_half": float(constant_risk(np.array([0.5]), pi)[0]), "forecasts": {}, "pairs": {}}
    curves = {"t": t, "constant": constant_risk(t, pi)}
    for k, x in X.items():
        name = "%s, %d" % k
        B = float(((x - y) ** 2).mean())
        g = isotonic(x, y)
        recal = float(((g - y) ** 2).mean())
        mcb, dsc = B - recal, V - recal
        assert all(abs(u - v) < 5.01e-4 for u, v in zip((B, mcb, dsc, V), PUBLISHED[k])), (name, B, mcb, dsc, V)
        r = float(np.sqrt(mcb))
        R = cost(t, x, y)
        c = constant_risk(t, pi)
        lo0, hi0 = lower(t, pi, min(B, V), 0.0), np.minimum(B, c)
        lo1, hi1 = lower(t, pi, B, r), upper(t, B, r)
        half = np.array([0.5])
        out["forecasts"][name] = {"brier": B, "mcb": mcb, "calibration_error": r, "skill": 1 - B / V, "least_calibration_error": float(np.sqrt(max(B - V, 0))), "cost_at_half": float(cost(half, x, y)[0]),
                                  "interval_if_calibrated_at_half": [float(lower(half, pi, min(B, V), 0.0)[0]), float(min(B, 0.5 * min(pi, 1 - pi)))], "interval_with_error_at_half": [float(lower(half, pi, B, r)[0]), float(upper(half, B, r)[0])],
                                  "outside_calibrated_interval": float(((R < lo0 - 1e-12) | (R > hi0 + 1e-12)).mean()), "outside_interval_with_error": float(((R < lo1 - 1e-12) | (R > hi1 + 1e-12)).mean()),
                                  "useful_range_if_calibrated": [B / (1 - pi), 1 - B / pi], "largest_loss_if_calibrated": float(np.max(width_calibrated(t, pi, B))) if B < V else None}
        curves.update({name: R, name + "_lo0": lo0, name + "_hi0": hi0, name + "_lo1": lo1, name + "_hi1": hi1})
    names = sorted(out["forecasts"], key=lambda k: out["forecasts"][k]["brier"])
    for i, j in enumerate(names):
        for k in names[i + 1:]:
            f, h = out["forecasts"][j], out["forecasts"][k]
            Bj, Bk = f["brier"], h["brier"]
            e = excludes(t, pi, Bj, 0.0, min(Bk, V), 0.0)
            z = excludes(t, pi, Bj, f["calibration_error"], Bk, h["calibration_error"])
            tol = tolerance(t, pi, np.full_like(t, Bj), np.full_like(t, min(Bk, V)), 40)
            out["pairs"][j + " and " + k] = {"settled_if_calibrated": [float(t[e].min()), float(t[e].max())] if e.any() else None, "largest_tolerance": float(np.nanmax(np.where(e, tol, 0))), "settled_with_reported_errors": [float(t[z].min()), float(t[z].max())] if z.any() else None,
                                             "smaller_where_settled": float((curves[j][e] < curves[k][e] - 1e-12).mean()) if e.any() else None, "larger_where_settled": float((curves[j][e] > curves[k][e] + 1e-12).mean()) if e.any() else None,
                                             "first_has_smaller_cost": float((curves[j] < curves[k] - 1e-12).mean()), "first_has_larger_cost": float((curves[j] > curves[k] + 1e-12).mean())}
    best = np.minimum.reduce([curves[k] for k in names] + [curves["constant"]])
    out["choice_of_smallest_score"] = {"forecast": names[0], "largest_loss": float((curves[names[0]] - best).max()), "at_threshold": float(t[np.argmax(curves[names[0]] - best)])}
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "recession_curves.npz", **curves)
    (a.out / "recession_curves.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
