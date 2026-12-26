"""Reads two published sets of forecasts with the theorems. Input: Tables 1 to 3 of Dimitriadis, Gneiting, Jordan and Vogel (2024), International Journal of Forecasting 40, 1101-1122.

python published_example.py --out <folder>

Flares: published are the mean Brier score, its miscalibration component (MCB), the uncertainty component 0.211 and the misclassification rates; the misclassification rate of the constant forecast, 0.303, is the event rate.
GDP: published are the mean Brier score, MCB and the uncertainty component 0.177; the event rate is 14 of 61 quarters (recession_curves.py). A score above V cannot belong to a calibrated forecast and gives the lower limit sqrt(B - V) of its calibration error.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from rule_lib import excludes, lower, tolerance, upper, width_calibrated

FLARES = {"NOAA": (0.144, 0.006, 0.205), "SIDC": (0.172, 0.014, 0.263), "ASSA": (0.184, 0.007, 0.273), "MCSTAT": (0.193, 0.034, 0.275)}   # Brier score, MCB, misclassification rate
GDP = {"average, 1": (0.118, 0.045), "average, 2": (0.144, 0.043), "average, 4": (0.177, 0.018), "forecaster 65, 1": (0.143, 0.019), "forecaster 65, 2": (0.207, 0.043), "forecaster 65, 4": (0.212, 0.036)}


def read(pi, F, uncertainty):
    V, h = pi * (1 - pi), np.array(0.5)
    assert abs(V - uncertainty) < 5e-4, "event rate and uncertainty component"
    phi = float(min(0.5 * pi, 0.5 * (1 - pi)))
    out = {"prevalence": pi, "V": V, "constant_cost_at_half": phi, "forecasts": {}, "pairs": {}}
    for k, v in F.items():
        B, r = v[0], float(np.sqrt(v[1]))
        possible = B <= V
        calibrated = (float(lower(h, pi, B, 0.0)), min(B, phi)) if possible else None
        known = (float(lower(h, pi, B, r)), float(upper(h, B, r)))
        row = {"brier": B, "skill": 1 - B / V, "calibration_error": r, "interval_if_calibrated": calibrated, "interval_with_reported_mcb": known, "least_calibration_error": 0.0 if possible else float(np.sqrt(B - V))}
        if possible:
            row.update({"mean_given_event": 1 - B / pi, "mean_given_no_event": B / (1 - pi)})
        if len(v) > 2:
            row["cost_at_half"] = v[2] / 2
            assert calibrated[0] <= v[2] / 2 <= calibrated[1] and known[0] <= v[2] / 2 <= known[1], k
        out["forecasts"][k] = row
    t = np.linspace(0.001, 0.999, 9981)
    names = sorted(F, key=lambda k: F[k][0])
    for i, j in enumerate(names):
        for k in names[i + 1:]:
            Bj, Bk = F[j][0], F[k][0]
            rj, rk = np.sqrt(F[j][1]), np.sqrt(F[k][1])
            with_mcb = excludes(t, pi, Bj, rj, Bk, rk)
            row = {"settled_with_reported_mcb": bool(with_mcb.any())}
            if Bk <= V:
                exact = excludes(t, pi, Bj, 0.0, Bk, 0.0)
                tol = tolerance(t, pi, np.full_like(t, Bj), np.full_like(t, Bk), 40)
                sj, sk = 1 - Bj / V, 1 - Bk / V
                row.update({"skill_squared_of_better": sj ** 2, "skill_of_other": sk, "settled_if_calibrated": bool(exact.any()), "thresholds": [float(t[exact].min()), float(t[exact].max())] if exact.any() else None,
                            "largest_tolerance": float(np.nanmax(np.where(exact, tol, 0)))})
                assert bool(exact.any()) == (sk < sj ** 2)
            else:
                row["settled_if_calibrated"] = None
            out["pairs"][j + " and " + k] = row
    g = np.linspace(0.001, 0.999, 9981)
    out["choice_of_smallest_score"] = {"forecast": names[0], "largest_loss_if_calibrated": float(np.max(width_calibrated(g, pi, F[names[0]][0])))}
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    out = read(0.303, FLARES, 0.211)
    out["gdp"] = read(0.230, GDP, 0.177)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "published_example.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
