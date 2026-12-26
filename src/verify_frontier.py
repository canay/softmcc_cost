"""Tolerance frontier with separate bounds: forecast k is excluded iff r_k^2 < B_k - beta_t(w), w = w_t(B_j, r_j), where beta_t is the inverse of the lower end in beta."""


import numpy as np

from rule_lib import constant_risk, lower, tolerance, upper  # noqa: E402

G = np.random.default_rng(5)
n = 3000000
t, pi = G.uniform(0.01, 0.99, (2, n))
V = pi * (1 - pi)
Bj, Bk = V * G.uniform(0, 1, n), V * G.uniform(0, 1, n)
rj, rk = np.sqrt(Bj) * G.uniform(0, 1, n), np.sqrt(Bk) * G.uniform(0, 1, n)


def beta_inverse(t, pi, w):
    """Smallest value of E eta(1-eta) at which the lower end of the risk reaches w < phi_t(pi)."""
    V, c0 = pi * (1 - pi), (1 - t) * pi + t * (1 - pi)
    mid = V + (t - pi) ** 2 - (c0 - 2 * w) ** 2
    low = w * pi / (t * pi + w)                                # t <= a/2
    high = w * (1 - pi) / ((1 - t) * (1 - pi) + w)              # t >= (1+b)/2
    # the branch is the one whose own condition holds at the solution
    a_low, b_high = 1 - low / pi, high / (1 - pi)
    return np.where(t <= a_low / 2, low, np.where(t >= (1 + b_high) / 2, high, mid))


w = upper(t, Bj, rj)
direct = w < lower(t, pi, Bk, rk)
c = constant_risk(t, pi)
rule = (w < c) & (rk ** 2 < Bk - beta_inverse(t, pi, np.minimum(w, c)))
gap = np.abs(w - lower(t, pi, Bk, rk))
print("cases", n, "excluded", int(direct.sum()), "disagreements outside rounding", int(((direct != rule) & (gap > 1e-11)).sum()))
x = beta_inverse(t, pi, np.minimum(w, c))
ok = w < c
print("inverse check", np.abs(lower(t, pi, x, 0.0) - w)[ok].max())
# simpler form: beta_t(w) as the maximum of the three expressions?
V, c0 = pi * (1 - pi), (1 - t) * pi + t * (1 - pi)
three = np.stack([w * pi / (t * pi + w), V + (t - pi) ** 2 - (c0 - 2 * w) ** 2, w * (1 - pi) / ((1 - t) * (1 - pi) + w)])
print("maximum of the three:", np.abs(three.max(0) - x)[ok].max(), "| minimum:", np.abs(three.min(0) - x)[ok].max())
# examples at one half
for bj, bk in ((0.05, 0.20), (0.10, 0.17), (0.10, 0.20)):
    p = 0.3
    r = float(tolerance(0.5, 0.5, bj, bk, 60))
    lone_j = max(0.0, (0.25 * (1 - np.sqrt(max(0, 1 - 4 * bk))) - bj) / np.sqrt(bj))
    lone_k = np.sqrt(bk - 2 * bj * (1 - 2 * bj))
    print("B_j %.2f B_k %.2f: common %.3f | only j miscalibrated %.3f | only k miscalibrated %.3f" % (bj, bk, r, lone_j, lone_k))
