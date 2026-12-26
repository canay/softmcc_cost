"""Numerical check of the results added to the theory: Corollary 2, the loss bound at every threshold under a common bound on the calibration errors, the limit from the
mean absolute error, and Propositions 3 and 4. Random search and linear programs, no proof.

python verify_extensions.py
"""
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(20261225)
g = (np.sqrt(5) - 1) / 2
G5 = g ** 5
phi = lambda t, p: np.minimum((1 - t) * p, t * (1 - p))  # noqa: E731


def matched(n, pi):
    """Random distribution with mean pi on n points."""
    while True:
        x, w = rng.beta(*rng.uniform(0.2, 3, 2), n), rng.dirichlet(np.ones(n))
        if rng.random() < 0.3:
            x = np.round(x)
        m = float(w @ x)
        if 0 < m < 1:
            k = min(pi / m, (1 - pi) / (1 - m)) if m != pi else 1.0
            y = np.r_[x * k if pi <= m else 1 - (1 - x) * ((1 - pi) / (1 - m))]
            if y.min() >= 0 and y.max() <= 1:
                return y, w


# Corollary 2: decision problems with 2 to 6 actions, slopes in [-1, 1]
worst = 0.0
for _ in range(20000):
    pi = rng.uniform(0.02, 0.98)
    (x1, w1), (x2, w2) = matched(rng.integers(1, 5), pi), matched(rng.integers(1, 5), pi)
    b1, b2 = w1 @ (x1 * (1 - x1)), w2 @ (x2 * (1 - x2))
    if b1 > b2:
        x1, w1, x2, w2 = x2, w2, x1, w1
    k = rng.integers(2, 7)
    s, c = rng.uniform(-1, 1, k), rng.uniform(-1, 1, k)
    U = lambda p: (np.outer(p, s) + c).max(1)  # noqa: E731
    worst = max(worst, w2 @ U(x2) - w1 @ U(x1))
x1, x2, m = np.array([g ** 3, 1]), np.array([0, g]), g * g
w1, w2 = (1 - m) / (1 - g ** 3), 1 - m / g
at = abs(np.array([0, g]) - g ** 3) @ np.array([w2, 1 - w2]) - abs(x1 - g ** 3) @ np.array([w1, 1 - w1])
print("Corollary 2: largest loss found %.4f, attained in the example %.6f, bound %.6f" % (worst, at, 2 * G5))
assert worst <= 2 * G5 + 1e-12 and abs(at - 2 * G5) < 1e-12

# loss of the best score at every threshold, common bound on the calibration errors
viol, top = 0, 0.0
for _ in range(60000):
    pi, t = rng.uniform(0.02, 0.98), rng.uniform(0.01, 0.99)
    R, B, r = [], [], []
    for _ in range(2):
        e, w = matched(rng.integers(1, 4), pi)
        p = np.clip(e + rng.normal(0, rng.uniform(0, 0.4), len(e)), 0, 1)
        if rng.random() < 0.3:
            p = np.where(rng.random(len(e)) < 0.5, np.clip(t + rng.choice([-1e-9, 1e-9]), 0, 1), p)
        B.append(w @ (e * (1 - e) + (p - e) ** 2))
        r.append(np.sqrt(w @ (p - e) ** 2))
        R.append(w @ np.where(p >= t, t * (1 - e), (1 - t) * e))
        A = w @ (p * (1 - e) + (1 - p) * e)
        assert abs(2 * B[-1] - A) <= r[-1] + 1e-12
    rb = max(r)
    if rb > 0.5:
        continue
    j = int(np.argmin(B))
    top = max(top, R[j] - R[1 - j] - rb)
    viol += R[j] - R[1 - j] > G5 + rb + 1e-12 or R[j] > phi(t, pi) + rb + 1e-12
print("best score under a common bound: violations %d, largest loss minus the bound on the error %.4f (at most %.4f)" % (viol, top, G5))
assert viol == 0

# picture of areas: a concave cost curve with height at most B_j at c_j cuts off at least the share s_j^2
low = 9.0
for _ in range(20000):
    pi, sj = rng.uniform(0.02, 0.98), rng.uniform(0.02, 0.98)
    V = pi * (1 - pi)
    c, Bj = pi + (1 - 2 * pi) * sj / 2, V * (1 - sj)
    x, w = matched(rng.integers(1, 5), pi)
    if w @ phi(c, x) <= Bj:
        low = min(low, 1 - (w @ (x * (1 - x))) / V - sj ** 2)
print("picture of areas: smallest skill score minus the square %.2e" % low)
assert low > -1e-10

# Proposition 3: two calibrated classifiers with equal costs at m thresholds, found by a linear program
for m, pi in ((9, 0.35), (4, 0.3), (1, 0.25)):
    grid = np.unique(np.round(np.r_[np.linspace(0, 1, 401), pi], 6))
    t = np.arange(1, m + 1) / (m + 1)
    n = len(grid)
    Q = np.array([phi(u, grid) for u in t])
    A = np.vstack([np.r_[np.ones(n), np.zeros(n)], np.r_[np.zeros(n), np.ones(n)], np.r_[grid, np.zeros(n)], np.r_[np.zeros(n), grid], np.hstack([Q, -Q])])
    b = np.r_[1, 1, pi, pi, np.zeros(m)]
    best = max(-linprog(-np.r_[phi(u, grid), -phi(u, grid)], A_eq=A, b_eq=b, method="highs").fun for u in (pi, pi + 0.01, 0.5 / (m + 1)))
    print("Proposition 3: m = %d, prevalence %.2f, largest gap by linear program %.5f, bound %.5f" % (m, pi, best, 1 / (4 * (m + 1))))
    assert best <= 1 / (4 * (m + 1)) + 1e-9
print("Proposition 4: see extension_check.py of the study folder for the same checks of parts (i) to (iii)")
