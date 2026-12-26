"""Exclusion rule on forecasts with known laws, so that every named order can be compared with the true order of the risks.

python simulate.py --out <folder> [--panels 400] [--seed 20261225]

A panel holds eight forecasts of one outcome and one threshold set. Given the outcome, the scores are independent or, in a second coupling, driven by one common uniform
variable, which changes the sampling errors but not the laws of the single forecasts. Two designs:
  smooth       E(Y | P) follows a Beta law with prevalence pi and skill s; the score is a logit-linear distortion of it, so its calibration error is known.
  adversarial  half of the forecasts have the law with the largest risk at one threshold for their Brier score and calibration error, half the law with the smallest risk there
               (the extremal laws of the theorem); the skill scores are drawn so that many pairs lie near the border of an exclusion.
The rule is read from a report sample of size n. Readings: true numbers; reported numbers with r = 0; reported numbers at tolerance 0.05; simultaneous limits
(prevalence and Brier scores moved by three standard errors in the unfavourable direction) with the true calibration errors, and with r = 0.
Reported per reading: named orders as a share of the true strict orders, false orders, and panels with at least one false order. The file simulation.json also gives the
share of reversed orders among the pairs and thresholds that the rule with the true numbers leaves open.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import beta

from rule_lib import constant_risk, excludes, lower, tolerance, upper

COUPLINGS = ("independent", "common")

T = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
SIZES = (400, 1600, 6400)


class Law:
    """Finite law of (eta, P): eta, score and mass of the atoms."""

    def __init__(self, eta, p, w):
        self.eta, self.p, self.w = np.asarray(eta, float), np.asarray(p, float), np.asarray(w, float) / np.sum(w)
        self.pi = float(self.w @ self.eta)
        self.r = float(np.sqrt(self.w @ (self.p - self.eta) ** 2))
        self.B = float(self.w @ ((self.p - self.eta) ** 2 + self.eta * (1 - self.eta)))
        self.risk = np.array([self.w @ np.where(self.p >= t, t * (1 - self.eta), (1 - t) * self.eta) for t in T])
        self.c1, self.c0 = np.cumsum(self.w * self.eta), np.cumsum(self.w * (1 - self.eta))
        self.c1, self.c0 = self.c1 / self.c1[-1], self.c0 / self.c0[-1]

    def draw(self, y, u):
        i = np.where(y == 1, np.searchsorted(self.c1, u), np.searchsorted(self.c0, u))
        return self.p[np.minimum(i, len(self.p) - 1)]


def smooth(pi, s, shift, slope, n=2000):
    k = 1 / s - 1
    e = np.clip(beta.ppf((np.arange(n) + 0.5) / n, pi * k, (1 - pi) * k), 1e-9, 1 - 1e-9)
    return Law(e, expit(shift + slope * logit(e)), np.ones(n))


def largest(t, pi, b, r):
    """Law with the largest risk at t for E eta (1 - eta) = b and calibration error r: atoms 0, t -+ d (scored at t or just below it) and 1; None if it does not exist."""
    B = b + r * r
    u = 1 - 2 * min(t, 1 - t)
    d = 0.0 if r == 0 else (-r * r * u + np.sqrt((r * r * u) ** 2 + 4 * B * r * r * t * (1 - t))) / (2 * B)
    e = t - d if t <= 0.5 else t + d
    m = b / (e * (1 - e))
    p1 = pi - m * e
    p0 = 1 - m - p1
    if min(m, p0, p1) < 0:
        return None
    return Law([0.0, e, 1.0], [0.0, t if t <= 0.5 else t - 1e-6, 1.0], [p0, m, p1])


def smallest(t, pi, s, r):
    """Two-point law with the smallest risk at t for skill s of the recalibrated score; the scores are moved towards t so that the calibration error is r."""
    d = np.sqrt((t - pi) ** 2 + pi * (1 - pi) * s)
    if t - d < 0 or t + d > 1:
        return None
    w = (pi - t + d) / (2 * d)
    k = min(r / d, 0.999)
    return Law([t - d, t + d], [t - d + k * d, t + d - k * d], [1 - w, w])


def panel(design, g):
    while True:
        pi = g.choice([0.05, 0.1, 0.2, 0.35, 0.5])
        if design == "smooth":
            return pi, [smooth(pi, s, g.normal(0, 0.25), np.exp(g.normal(0, 0.25))) for s in g.uniform(0.05, 0.9, 8)]
        t = g.choice(T)
        V, L = pi * (1 - pi), []
        for _ in range(200):
            s, r = g.uniform(0.3, 0.95), g.uniform(0, 0.08)
            b = V * (1 - s)
            j = largest(t, pi, b, r)
            if j is None or upper(t, b + r * r, r) > constant_risk(t, pi):
                continue
            # skill of the other forecast on both sides of the border of the exclusion
            x = np.linspace(0, s, 400)
            gap = lower(t, pi, V * (1 - x), 0.0) - upper(t, b + r * r, r)
            if gap[0] <= 0:
                continue
            edge = x[np.flatnonzero(gap > 0)[-1]]
            k = smallest(t, pi, np.clip(edge + g.normal(0, 0.05), 0.005, 0.99), g.uniform(0, 0.08))
            if k is not None:
                L += [j, k]
            if len(L) == 8:
                return pi, L


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--panels", type=int, default=400)
    a.add_argument("--seed", type=int, default=20261225)
    a = a.parse_args()
    J, K = map(np.array, zip(*[(i, k) for i in range(8) for k in range(8) if i != k]))
    c = lambda v: np.asarray(v)[:, None]  # noqa: E731
    rows, info = [], {}
    cap = lambda r, B: np.minimum(r, np.sqrt(B))  # noqa: E731 - the calibration error is at most the root of the Brier score
    for design in ("smooth", "adversarial"):
        g = np.random.default_rng([a.seed, len(design)])
        P = [panel(design, g) for _ in range(a.panels)]
        open_cells = reversed_cells = 0
        for pi, L in P:
            B, r, R = np.array([l.B for l in L]), np.array([l.r for l in L]), np.array([l.risk for l in L])
            better = (B[J] < B[K] - 1e-12)[:, None]
            free = better & ~excludes(T, pi, c(B[J]), c(r[J]), c(B[K]), c(r[K]))
            open_cells += int(free.sum())
            reversed_cells += int((free & (R[J] > R[K] + 1e-12)).sum())
        info[design] = {"calibration_error_median_q90_max": np.quantile([l.r for _, L in P for l in L], (0.5, 0.9, 1.0)).round(4).tolist(), "open_cells_with_true_numbers": open_cells, "reversed_among_open": reversed_cells / open_cells}
        for coupling in COUPLINGS:
            for n in SIZES:
                stat = {}
                true_orders = 0
                for pi, L in P:
                    B, r, R = np.array([l.B for l in L]), np.array([l.r for l in L]), np.array([l.risk for l in L])
                    assert all(abs(l.pi - pi) < 2e-3 for l in L)
                    order = R[J] < R[K] - 1e-12
                    true_orders += int(order.sum())
                    y = (g.uniform(size=n) < pi).astype(float)
                    if not 0 < y.mean() < 1:
                        continue
                    u = g.uniform(size=n)
                    q = np.array([(l.draw(y, u if coupling == "common" else g.uniform(size=n)) - y) ** 2 for l in L])
                    b, se, ph = q.mean(1), q.std(1, ddof=1) / np.sqrt(n), y.mean()
                    far = np.clip(ph + np.where(T < 0.5, 3, -3) * np.sqrt(ph * (1 - ph) / n), 1 / n, 1 - 1 / n)
                    hi, lo = b + 3 * se, np.maximum(b - 3 * se, 0)
                    read = {"true numbers": excludes(T, pi, c(B[J]), c(r[J]), c(B[K]), c(r[K])), "true Brier scores, r = 0": excludes(T, pi, c(B[J]), 0.0, c(B[K]), 0.0), "reported, r = 0": excludes(T, ph, c(b[J]), 0.0, c(b[K]), 0.0),
                            "reported, tolerance 0.05": tolerance(T, ph, c(b[J]), c(b[K])) > 0.05, "limits, r = 0": excludes(T, far, c(hi[J]), 0.0, c(lo[K]), 0.0), "limits, true r": excludes(T, far, c(hi[J]), c(cap(r[J], hi[J])), c(lo[K]), c(r[K])),
                            "limits, r = 0.08": excludes(T, far, c(hi[J]), c(cap(0.08, hi[J])), c(lo[K]), 0.08)}
                    for name, N in read.items():
                        s = stat.setdefault(name, [0, 0, 0])
                        f = int((N & ~order).sum())
                        s[0] += int(N.sum())
                        s[1] += f
                        s[2] += f > 0
                for name, (named, false, fam) in stat.items():
                    rows.append({"design": design, "coupling": coupling, "report_size": n, "reading": name, "true_orders": true_orders, "named": named, "yield": (named - false) / true_orders, "false": false, "false_share": false / max(1, named), "panels_with_false": fam / a.panels})
    d = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out / "simulation.csv", index=False, float_format="%.8g", lineterminator="\n")
    (a.out / "simulation.json").write_text(json.dumps({"panels": a.panels, "seed": a.seed, "thresholds": T.tolist(), "designs": info}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(info))
    print(d.to_string(index=False, float_format=lambda x: "%.4f" % x))


if __name__ == "__main__":
    main()
