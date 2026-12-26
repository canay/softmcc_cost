"""Checks compare_scores.py against the numbers of the article, against a search over thresholds with random scores, and with random classifiers whose costs are known.

python check_compare_scores.py <published_example.json>
"""
import json
import sys

import numpy as np

from compare_scores import compare, settled_interval, soft_range
from rule_lib import constant_risk, excludes, lower


def brier(*rows):
    return [{"name": n, "brier": B, **({} if r is None else {"calibration_error": r})} for n, B, r in rows]


# example of the introduction, competitor without skill, score that excludes calibration, border case
x = settled_interval(0.3, 0.063, 0.126)
assert ["%.2f" % v for v in x] == ["0.29", "0.59"] and settled_interval(0.3, 0.063, 0.21 * 0.5) is None
assert np.allclose(settled_interval(0.3, 0.063, 0.21), (0.09, 0.79)) and settled_interval(0.3, 0.063, 0.25) is None and compare(brier(("j", 0.063, None), ("k", 0.25, None)), 0.3, 0.45)[1][0]["tolerance"] is None and settled_interval(0.5, 0.05, 0.09) is None

# published flare predictions: one pair is settled under exact calibration, with a tolerance of at most 0.010
P = json.load(open(sys.argv[1], encoding="utf-8"))["forecasts"]
rows = brier(*[(k, v["brier"], None) for k, v in P.items()])
best, out = compare(rows, 0.303, 0.4)
span = {r["name"]: r["settled_from"] and ("%.2f" % r["settled_from"], "%.2f" % r["settled_to"]) for r in out}
assert best["best"] == "NOAA" and span == {"SIDC": None, "ASSA": None, "MCSTAT": ("0.30", "0.43")}, span
assert max(r["tolerance"] or 0 for t in np.linspace(0.31, 0.42, 111) for r in compare(rows, 0.303, t)[1]) <= 0.0100001

# table of scores that a competitor has to exceed at one half
for B1, need in ((0.05, (0.090, 0.098, 0.110, 0.134)), (0.10, (0.160, 0.168, 0.181, 0.204)), (0.15, (0.210, 0.217, 0.227, 0.245))):
    for r, v in zip((0.0, 0.02, 0.05, 0.10), need):
        a, b = (compare(brier(("j", B1, r), ("k", v + d, r)), 0.5, 0.5)[1][0]["discarded"] for d in (0.0005, -0.0015))
        assert a and not b, (B1, r, v)

# a score above pi (1 - pi) needs a bound of at least sqrt(B - pi (1 - pi)); without positive skill no loss is given
assert compare(brier(("j", 0.05, 0.05), ("k", 0.30, 0.05)), 0.5, 0.5)[1][0]["discarded"] is None and compare(brier(("j", 0.05, 0.05), ("k", 0.30, 0.25)), 0.5, 0.5)[1][0]["discarded"]
assert compare(brier(("j", 0.22, None), ("k", 0.25, None)), 0.3, 0.5)[0]["loss"] is None

# SoftMCC with a bound: the range of Brier scores decides, and without the mean prediction there is no decision
assert ["%.3f" % v for v in soft_range(0.7, 0.3, 0.3, 0.05)] == ["0.045", "0.083"]
soft = [{"name": "A", "softmcc": 0.7, "calibration_error": 0.05, "mean_prediction": 0.3}, {"name": "B", "softmcc": 0.25, "calibration_error": 0.05, "mean_prediction": 0.3}]
assert compare(soft, 0.3, 0.45)[1][0]["discarded"] is False and compare([{k: v for k, v in x.items() if k != "mean_prediction"} for x in soft], 0.3, 0.45)[1][0]["discarded"] is None

# random pairs: the interval agrees with a search over 2,001 thresholds, the tolerance separates settled from open, the loss is the width of the cost interval
rng, t, seen = np.random.default_rng(7), np.linspace(0.0005, 0.9995, 2001), [0, 0]
for _ in range(600):
    pi = rng.uniform(0.02, 0.98)
    V = pi * (1 - pi)
    s = np.sort(rng.uniform(0, 1, 2) ** rng.choice([0.4, 1, 2]))[::-1]
    Bj, Bk = V * (1 - s)
    if s[0] - s[1] < 1e-6 or abs(s[1] - s[0] ** 2) < 1e-9:
        continue
    span, e = settled_interval(pi, Bj, Bk), excludes(t, pi, Bj, 0.0, Bk, 0.0)
    inside = np.zeros_like(e) if span is None else (t > span[0] + 1e-6) & (t < span[1] - 1e-6)
    outside = np.ones_like(e) if span is None else (t < span[0] - 1e-6) | (t > span[1] + 1e-6)
    assert e[inside].all() and not e[outside].any(), (pi, s, span)
    seen[span is not None] += 1
    u = float(rng.uniform(0.02, 0.98))
    b, o = compare(brier(("j", Bj, None), ("k", Bk, None)), pi, u)
    assert abs(b["loss"] - float(min(Bj, constant_risk(u, pi)) - lower(u, pi, Bj, 0.0))) < 1e-12
    if o[0]["tolerance"]:
        r = o[0]["tolerance"]
        assert compare(brier(("j", Bj, None), ("k", Bk, None)), pi, u, r * 0.999)[1][0]["discarded"] and not compare(brier(("j", Bj, None), ("k", Bk, None)), pi, u, r * 1.001 + 1e-9)[1][0]["discarded"]


# random classifiers with known costs: a discarded competitor always costs more, for Brier and for SoftMCC input, and the loss stays within its bound
def classifier(pi, sharp, noise):
    w, v = rng.dirichlet(np.ones(5)), rng.beta(sharp, sharp, 5)
    m = w @ v
    eta = v * pi / m if m > pi else 1 - (1 - v) * (1 - pi) / (1 - m)
    p = np.clip(eta + rng.normal(0, noise, 5), 0, 1)
    V, mu = pi * (1 - pi), w @ p
    return {"w": w, "eta": eta, "p": p, "brier": w @ (eta * (1 - p) ** 2 + (1 - eta) * p ** 2), "error": np.sqrt(w @ (p - eta) ** 2), "mean": mu, "soft": (w @ (p * eta) - mu * pi) / np.sqrt(V * mu * (1 - mu)) if 0 < mu < 1 else 0.0}


def cost(c, t):
    return float(c["w"] @ np.where(c["p"] >= t, t * (1 - c["eta"]), (1 - t) * c["eta"]))


hits = {"brier": 0, "softmcc": 0}
for _ in range(3000):
    pi, u, noise = rng.uniform(0.1, 0.9), float(rng.uniform(0.1, 0.9)), rng.choice([0.01, 0.05, 0.1])
    c = {"a": classifier(pi, 0.15, noise), "b": classifier(pi, 4.0, noise)}
    slack = 1 + rng.uniform(0, 0.3)
    for kind in hits:
        rows = [{"name": n, "calibration_error": x["error"] * slack, **({"brier": x["brier"]} if kind == "brier" else {"softmcc": x["soft"], "mean_prediction": x["mean"]})} for n, x in c.items()]
        b, o = compare(rows, pi, u)
        if o[0]["discarded"]:
            hits[kind] += 1
            assert cost(c[b["best"]], u) < cost(c[o[0]["name"]], u), (kind, pi, u)
        if b["loss"] is not None:
            assert cost(c[b["best"]], u) - min(cost(c["a"], u), cost(c["b"], u), float(constant_risk(u, pi))) <= b["loss"] + 1e-9, (kind, pi, u)
assert min(hits.values()) > 80, hits
print("all checks passed; random pairs open / settled at some threshold:", seen, "; discarded competitors with known costs:", hits)
