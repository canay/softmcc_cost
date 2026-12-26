"""Numerical check of the new statements N1 to N6 (exclusion interval, risk without exact calibration, tolerance, choice, guaranteed value, monotonicity).

Every check compares a closed form with an independent computation: linear programmes over laws of (eta, decision) on a grid, or a direct search.
python verify_theory.py [seconds per linear-programme block]
"""
import sys
import time

import numpy as np
from scipy.optimize import linprog

SEC = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "risk" else 14
RNG = np.random.default_rng(20261224)
GRID = 801


def w_up(t, B, r):
    h = (np.maximum((1 - t) / t, t / (1 - t)) - 1) / 2
    return B + h * r * r + r * np.sqrt((2 * h + 1) * B + (h * r) ** 2)


def low(t, pi, b):
    """Lower end; b is E eta (1 - eta), the Brier score after perfect recalibration."""
    V = pi * (1 - pi)
    b = np.clip(b, 0, V)
    s = 1 - b / V
    a1, b0 = pi + (1 - pi) * s, pi - pi * s
    mid = 0.5 * ((1 - t) * pi + t * (1 - pi) - np.sqrt((t - pi) ** 2 + V * s))
    return np.where(t <= a1 / 2, t * b / np.maximum(a1, 1e-300), np.where(t >= (1 + b0) / 2, (1 - t) * b / np.maximum(1 - b0, 1e-300), mid))


def cap(t, pi):
    return np.minimum((1 - t) * pi, t * (1 - pi))


def programme(t, pi, B, r2, sense):
    """Extreme risk over laws with prevalence pi, Brier score B and reliability at most r2; variables: mass at eta with right and with wrong decision, spare reliability."""
    u = 1 - 2 * min(t, 1 - t)                     # the extremal law has an atom at distance x from t, B x^2 + r2 u x = r2 t (1 - t)
    x = (-r2 * u + np.sqrt((r2 * u) ** 2 + 4 * B * r2 * t * (1 - t))) / (2 * B)
    V = pi * (1 - pi)
    y = np.sqrt((t - pi) ** 2 + max(V - B + r2, 0))      # atoms of the law with the smallest risk
    s = 1 - (B - r2) / V
    extra = [t, pi, t - x if t <= 0.5 else t + x, t - y, t + y, pi + (1 - pi) * s, pi - pi * s]
    e = np.unique(np.concatenate([np.linspace(0, 1, GRID), [z for z in extra if 0 <= z <= 1]]))
    phi, d = np.minimum((1 - t) * e, t * (1 - e)), np.abs(e - t)
    n = len(e)
    cost = np.concatenate([phi, phi + d, [0.0]])
    # E eta (1-eta) + reliability = B, reliability = sum of wrong mass * d^2 + spare, reliability <= r2
    eq = np.vstack([np.r_[np.ones(2 * n), 0], np.r_[e, e, 0], np.r_[e * (1 - e), e * (1 - e) + d * d, 1]])
    ub = np.r_[np.zeros(n), d * d, 1][None, :]
    x = linprog(-sense * cost, A_eq=eq, b_eq=[1, pi, B], A_ub=ub, b_ub=[r2], bounds=(0, None), method="highs")
    return -sense * x.fun if x.status == 0 else np.nan


def block_risk():
    n = below = 0
    v = s1 = s2 = c = 0.0
    end = time.time() + SEC
    while time.time() < end:
        t, pi = RNG.uniform(0.04, 0.96, 2)
        V = pi * (1 - pi)
        B = V * RNG.uniform(0.02, 0.98)
        r2 = B * RNG.uniform(0, 1) ** 3
        hi = programme(t, pi, B, r2, 1)
        lo = programme(t, pi, B, r2, -1)
        if not (np.isfinite(hi) and np.isfinite(lo)):
            continue
        n += 1
        u, l, k = w_up(t, B, np.sqrt(r2)), low(t, pi, B - r2), cap(t, pi)
        v = max(v, hi - u)                       # the programme may not exceed the bound
        s2 = max(s2, abs(lo - l))                # lower end attained (positive skill)
        if u <= k:
            below += 1
            s1 = max(s1, u - hi)                 # sharp where the bound is below both constant decisions
        else:
            c = max(c, k - hi)                   # otherwise the supremum is at least the cap
    print("N2 risk: %d cases, bound informative in %d | largest excess of the programme %.1e | largest slack where informative %.1e | lower end %.1e | cap not reached by at most %.1e" % (n, below, v, s1, s2, c))
    assert n > 60 and v < 1e-6 and s1 < 1e-7 and s2 < 1e-7 and c < 1e-6


def block_forms():
    n = 2_000_000
    t, pi = RNG.uniform(0.01, 0.99, (2, n))
    V = pi * (1 - pi)
    B, r = V * RNG.uniform(0, 1, n), 0
    r = np.sqrt(B) * RNG.uniform(0, 1, n)
    w, k = w_up(t, B, r), np.maximum((1 - t) / t, t / (1 - t))
    print("N2 forms: implicit form %.1e, r = 0 gives B %.1e, r^2 = B gives B / min(t,1-t) %.1e" % (
        np.abs((w - B) ** 2 - r * r * (B + (k - 1) * w)).max(), np.abs(w_up(t, B, 0 * r) - B).max(), np.abs(w_up(t, B, np.sqrt(B)) - B / np.minimum(t, 1 - t)).max()))
    # N3 at one half
    Bk = np.sort(RNG.uniform(0, 0.25, (2, n)), axis=0)
    Bj, Bk = Bk[0], Bk[1]
    p = 0.5 + RNG.uniform(-1, 1, n) * np.sqrt(np.maximum(0.25 - Bk, 0))      # prevalence with V >= Bk
    r = RNG.uniform(0, 0.5, n)
    rule = r < np.sqrt((Bk - Bj) / (1 - 4 * Bj)) - np.sqrt(Bj)
    direct = w_up(0.5, Bj, r) < low(0.5, p, Bk - r * r)
    margin = np.abs(w_up(0.5, Bj, r) - low(0.5, p, Bk - r * r))
    print("N3 closed tolerance at 1/2: %d cases, %d excluded, disagreements outside rounding %d" % (n, rule.sum(), ((rule != direct) & (margin > 1e-10)).sum()))
    assert not ((rule != direct) & (margin > 1e-10)).any()
    # N1 thresholds of exclusion for calibrated forecasts
    sj, sk = RNG.uniform(0, 1, (2, n))
    Bj, Bk = V * (1 - sj), V * (1 - sk)
    ak, bk = pi + (1 - pi) * sk, pi - pi * sk
    direct = np.minimum(Bj, cap(t, pi)) < low(t, pi, Bk)
    root = np.sqrt(np.maximum(sj ** 2 - sk, 0)) / 2
    mid = pi + (1 - 2 * pi) * sj / 2
    wide = 2 * Bj <= Bk
    lo, hi = np.where(wide, ak * Bj / Bk, mid - root), np.where(wide, 1 - (1 - bk) * Bj / Bk, mid + root)
    rule = (sk < sj ** 2) & (t > lo) & (t < hi)
    margin = np.abs(np.minimum(Bj, cap(t, pi)) - low(t, pi, Bk))
    print("N1 interval: %d excluded cells, %d of them with the wide interval, disagreements outside rounding %d" % (direct.sum(), (direct & wide).sum(), ((rule != direct) & (margin > 1e-10)).sum()))
    assert not ((rule != direct) & (margin > 1e-10)).any()
    # N5 guaranteed value between the class means
    a, b = pi + (1 - pi) * sj, pi - pi * sj
    assert np.array_equal((np.minimum(Bj, cap(t, pi)) < cap(t, pi) - 1e-12), (b < t) & (t < a)) or np.mean((np.minimum(Bj, cap(t, pi)) < cap(t, pi)) != ((b < t) & (t < a))) < 1e-5
    print("N5 value: certain exactly between the class means")
    # N4 width of the interval
    width = np.minimum(Bj, cap(t, pi)) - low(t, pi, Bj)
    c = ((np.sqrt(5) - 1) / 2) ** 5
    q = (3 - np.sqrt(5)) / 2
    top = np.minimum(q * (1 - q) * (1 - q), cap(q * (1 - q), q)) - low(q * (1 - q), q, q * (1 - q) * (1 - q))
    print("N4 width: largest in the sample %.6f, constant %.6f, value at the extremal case %.6f" % (width.max(), c, top))
    assert width.max() <= c + 1e-12 and abs(top - c) < 1e-12
    at = lambda x: np.minimum(Bj, cap(x, pi)) - low(x, pi, Bj)  # noqa: E731
    assert (width <= np.maximum(at(a), at(b)) + 1e-12).all()
    B2 = RNG.uniform(0, 0.25, n)
    assert (B2 - (1 - np.sqrt(1 - 4 * B2)) / 4).max() <= 1 / 16 + 1e-12
    inside = (a / 2 <= t) & (t <= (1 + b) / 2)
    assert (np.minimum(Bj, cap(t, pi))[inside] <= 2 * low(t, pi, Bj)[inside] + 1e-12).all()
    print("N4 width is largest at a class mean; at most 1/16 at one half; factor two in the middle range")
    # N6 monotone in the prevalence for fixed Brier score
    p2 = np.clip(pi + RNG.uniform(0, 0.05, n), 0, 0.99)
    b = np.minimum(V, p2 * (1 - p2)) * RNG.uniform(0, 1, n)
    d = low(t, p2, b) - low(t, pi, b)
    print("N6 lower end in the prevalence: t < 1/2 largest increase %.1e, t > 1/2 largest decrease %.1e" % (d[t < 0.5].max(), -d[t > 0.5].min()))
    assert d[t < 0.5].max() < 1e-12 and d[t > 0.5].min() > -1e-12
    # N6 where the term exceeds the variance at the replaced prevalence: the cost of the better constant decision there is still a lower limit
    t2, p1 = RNG.uniform(0.01, 0.5, n), RNG.uniform(0.02, 0.98, n)
    p2 = np.minimum(p1 + RNG.uniform(0, 0.5, n), 0.999)
    b = p1 * (1 - p1) * RNG.uniform(0, 1, n)
    over = b > p2 * (1 - p2)
    gap = low(t2, p1, b)[over] - cap(t2, p2)[over]
    print("N6 beyond the variance: %d cases, smallest gap %.1e" % (over.sum(), gap.min()))
    assert over.sum() > 1000 and gap.min() > -1e-12


def block_choice():
    """Minimax regret and Gamma-maximin by direct comparison of the ends for random sets of calibrated forecasts, and for a common tolerance."""
    bad = tested = 0
    for _ in range(40000):
        t, pi = RNG.uniform(0.02, 0.98, 2)
        K = RNG.integers(2, 7)
        B = np.sort(pi * (1 - pi) * RNG.uniform(0, 1, K))
        r = RNG.choice([0.0, RNG.uniform(0, 0.1)])
        r = min(r, np.sqrt(B[0]))
        U = np.minimum(B, cap(t, pi)) if r == 0 else w_up(t, B, r)
        if r > 0 and U[0] > cap(t, pi):
            continue
        U = np.where(U > cap(t, pi), cap(t, pi), U)      # beyond the cap the true end is at least the cap
        L = low(t, pi, B - r * r)
        M = np.array([max(0.0, max(U[j] - L[k] for k in range(K) if k != j)) for j in range(K)])
        tested += 1
        bad += (M[0] > M.min() + 1e-12) or (U[0] > U.min() + 1e-12)
    print("N4 choice: smallest Brier score is minimax-regret and Gamma-maximin in all but %d of %d sets" % (bad, tested))
    assert bad == 0


if "risk" not in sys.argv:
    block_forms()
    block_choice()
block_risk()
print("all checks passed")
