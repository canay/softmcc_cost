"""Formulas of the exclusion rule. Costs 1-t for a false negative and t for a false positive; the score acts as positive if it is at least t.

upper(t, B, r)        largest cost risk from the Brier score B and the root-mean-square calibration error r (Theorem on imperfect calibration, part i)
lower(t, pi, B, r)    smallest cost risk from the prevalence, the Brier score and r (part ii)
tolerance(t, pi, Bj, Bk)  r* of the exclusion of k by j: with calibration errors up to r it holds if and only if r < r*; -1 if it fails for r = 0
The squared calibration error is a part of the Brier score, so that of forecast j is at most sqrt(Bj) whatever the common bound r says.
"""
import numpy as np

EPS = 1e-12


def upper(t, B, r):
    h = (np.maximum((1 - t) / t, t / (1 - t)) - 1) / 2
    return B + h * r * r + r * np.sqrt((2 * h + 1) * B + (h * r) ** 2)


def lower(t, pi, B, r):
    V = pi * (1 - pi)
    b = np.clip(B - r * r, 0.0, V)
    s = 1 - b / V
    a1, b0 = pi + (1 - pi) * s, pi - pi * s
    mid = 0.5 * ((1 - t) * pi + t * (1 - pi) - np.sqrt((t - pi) ** 2 + V * s))
    return np.where(t <= a1 / 2, t * b / np.maximum(a1, EPS), np.where(t >= (1 + b0) / 2, (1 - t) * b / np.maximum(1 - b0, EPS), mid))


def constant_risk(t, pi):
    return np.minimum((1 - t) * pi, t * (1 - pi))


def excludes(t, pi, Bj, rj, Bk, rk):
    return upper(t, Bj, rj) < lower(t, pi, Bk, rk) - EPS


def tolerance(t, pi, Bj, Bk, steps=30):
    t, pi, Bj, Bk = np.broadcast_arrays(*[np.asarray(x, float) for x in (t, pi, Bj, Bk)])
    ok = excludes(t, pi, Bj, 0.0, Bk, 0.0)
    lo, hi, cap = np.zeros(t.shape), np.sqrt(np.maximum(Bk, 0.0)), np.sqrt(np.maximum(Bj, 0.0))        # at r^2 = Bk the lower end is zero, so the exclusion has ended
    for _ in range(steps):
        m = (lo + hi) / 2
        e = excludes(t, pi, Bj, np.minimum(m, cap), Bk, m)
        lo, hi = np.where(e, m, lo), np.where(e, hi, m)
    return np.where(ok, lo, -1.0)


def tolerance_half(Bj, Bk):
    """Closed form at t = 1/2 where forecast j excludes forecast k for r = 0, that is, for Bk > 2 Bj (1 - 2 Bj)."""
    first = Bk <= 5 * Bj - 16 * Bj ** 2
    return np.where(first, np.sqrt(np.maximum(Bk - Bj, 0) / np.maximum(1 - 4 * Bj, EPS)) - np.sqrt(Bj), np.sqrt(np.maximum(Bk - 4 * Bj * (1 - 4 * Bj), 0)))


def width_calibrated(t, pi, B):
    """Width of the risk interval of a calibrated forecast, the largest regret of choosing it when it has the smallest Brier score."""
    return np.minimum(B, constant_risk(t, pi)) - lower(t, pi, B, 0.0)


def matched_contradictions(value, bad, q):
    """Expected number of bad cells among the q cells with the largest value; cells tied at the cut enter with their share of bad cells."""
    if q == 0:
        return 0.0
    o = np.argsort(-value, kind="stable")
    v, b = value[o], bad[o]
    cut = v[q - 1]
    above, tie = v > cut, v == cut
    return float(b[above].sum() + b[tie].mean() * (q - above.sum()))
