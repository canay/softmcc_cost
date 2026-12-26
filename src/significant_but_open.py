"""Exploratory, after the results of the test were known: does a clear difference of two reported Brier scores settle which classifier costs less?

python significant_but_open.py [--jobs 8]     writes run/exploratory/significant_but_open.json

For every pair, the paired difference of the squared errors on the 1,600 reported rows is compared with 2.3263 of its standard errors, the 99% quantile of the
standard normal distribution that the test uses for clear differences in cost. A pair is open if its tolerance is not positive at any of the eleven thresholds, that is, if the scores settle nothing even under
exact calibration. The formulas of the article are also checked: the cheapest competitor at the center of the settled interval and the effect of stretched predictions.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rule_lib import lower

E = Path(__file__).resolve().parents[1]


def unit(d):
    z = np.load(d / "scores.npz")
    y = z["y_report"][:1600].astype(float)
    P = z["p_report"][:, :1600] / 10000.0
    keep = np.flatnonzero((z["p_report"][:, 0] != 65535) & (z["p_decision"][:, 0] != 65535))
    q = (P - y) ** 2
    out = {}
    for a, i in enumerate(keep):
        for k in keep[a + 1:]:
            w = q[i] - q[k]
            se = w.std(ddof=1) / np.sqrt(len(w))
            out[int(i), int(k)] = abs(w.mean()) / se if se > 0 else 0.0
    return d.name, out


def formulas(n=20000, seed=3):
    g = np.random.default_rng(seed)
    pi, s = g.uniform(0.02, 0.98, n), g.uniform(0.02, 0.98, n)
    V = pi * (1 - pi)
    a, b = pi + (1 - pi) * s, pi - pi * s
    c = (a + b) / 2
    low = lower(c, pi, V * (1 - s * s), 0.0)                       # competitor with skill s^2 at the center: costs exactly B_j
    two = pi * (a - pi) ** 2 + (1 - pi) * (b - pi) ** 2            # variance of the distribution on a and b with mean pi
    p, y = g.beta(2, 3, 5000), None
    y = (g.random(5000) < p).astype(float)
    m = p.mean()
    soft = lambda x: np.cov(y, x, bias=True)[0, 1] / np.sqrt(y.mean() * (1 - y.mean()) * x.mean() * (1 - x.mean()))  # noqa: E731
    lam = min(m / (m - p.min()), (1 - m) / (p.max() - m))
    return {"center_cost_minus_Bj": float(abs(low - V * (1 - s)).max()), "two_point_variance_minus_Vs2": float(abs(two - V * s * s).max()),
            "stretched_SoftMCC_ratio_minus_lambda": float(abs(soft(m + lam * (p - m)) / soft(p) - lam)), "lambda": float(lam)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=8)
    a = a.parse_args()
    z = np.load(E / "run/main/analysis_1600/cells.npz")
    dirs = sorted(x for x in (E / "run/main/units").iterdir() if (x / "scores.npz").exists())
    with ProcessPoolExecutor(a.jobs) as ex:
        R = dict(ex.map(unit, dirs, chunksize=2))
    v = np.array([R["d%d_s%d" % (i, s)][min(j, k), max(j, k)] for i, s, j, k in zip(z["data_id"], z["seed"], z["J"], z["K"])])
    rs = z["tolerance"]
    clear, never, never05 = v > 2.3263478740408408, ~(rs > 0).any(1), ~(rs > 0.05).any(1)
    skill = z["Bk"] <= z["pi"] * (1 - z["pi"])
    out = {"note": "exploratory, after the results of the test were known", "pairs": int(len(v)), "clear_score_difference": int(clear.sum()), "clear_and_open_everywhere_if_calibrated": int((clear & never).sum()),
           "clear_and_open_everywhere_at_0.05": int((clear & never05).sum()), "clear_with_positive_skill": int((clear & skill).sum()), "clear_with_positive_skill_open_if_calibrated": int((clear & skill & never).sum()),
           "pairs_settled_somewhere": [int((~never).sum()), int((~never05).sum())], "formulas": formulas()}
    for k in ("clear_and_open_everywhere_if_calibrated", "clear_and_open_everywhere_at_0.05"):
        out[k + "_share"] = out[k] / out["clear_score_difference"]
    (E / "run/exploratory/significant_but_open.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
