"""Numerical checks of the arguments that the text round moved from the appendix into the main text or stated anew. No data are used.

python verify_text_arguments.py      prints one line per check and stops at the first failure
"""
import numpy as np

from rule_lib import constant_risk, lower, tolerance, upper

G = np.random.default_rng(20261225)
N = 200000


def report(name, value, limit):
    assert value <= limit, (name, value)
    print("%-78s largest deviation %.1e" % (name, value))


pi, s, t = G.uniform(0.01, 0.99, N), G.uniform(0.0, 1.0, N), G.uniform(0.01, 0.99, N)
V = pi * (1 - pi)
a, b = pi + (1 - pi) * s, pi - pi * s
B = V * (1 - s)
phi = lambda t, p: np.minimum((1 - t) * p, t * (1 - p))  # noqa: E731

# Theorem 1: the condition in the middle range as a distance from the center
sk = G.uniform(0.0, 1.0, N)
ak, bk = pi + (1 - pi) * sk, pi - pi * sk
mid = (t >= ak / 2) & (t <= (1 + bk) / 2)
c = (a + b) / 2
left = np.minimum(B, constant_risk(t, pi)) < lower(t, pi, V * (1 - sk), 0.0)
right = (t - c) ** 2 < (s * s - sk) / 4
near = abs((t - c) ** 2 - (s * s - sk) / 4) < 1e-9
print("%-78s %d of %d cases, %d differ" % ("settled in the middle range iff (t - c)^2 < (s_j^2 - s_k) / 4", mid.sum(), N, (mid & (left != right) & ~near).sum()))
assert not (mid & (left != right) & ~near).any()

# origin of the square: predictions on the two class means of the better classifier
inside = (t > b) & (t < a)
cost = pi * phi(t, a) + (1 - pi) * phi(t, b)
report("two predictions a_j (mass pi) and b_j cost B_j at every threshold between them", abs(cost - B)[inside].max(), 1e-12)
report("their skill score is s_j^2", abs(pi * (a - pi) ** 2 + (1 - pi) * (b - pi) ** 2 - V * s * s).max(), 1e-12)

# Theorem 2: largest loss of the best score against the second best one, and the worst point
s2 = s * G.uniform(0, 1, N)
gap = np.minimum(B, phi(t, pi)) - lower(t, pi, V * (1 - s2), 0.0)
delta = np.minimum(B, phi(t, pi)) - lower(t, pi, B, 0.0)
report("u(s_1) - l(s_2) never exceeds Delta(s_1)", (gap - delta).max(), 1e-12)
p0, t0 = (3 - 5 ** 0.5) / 2, 5 ** 0.5 - 2
print("%-78s %.4f and %.4f, loss %.5f" % ("cost of the constant decisions at the worst point", (1 - t0) * p0, t0 * (1 - p0), min(p0 * (1 - p0) ** 2, phi(t0, p0)) - float(lower(np.array(t0), p0, p0 * (1 - p0) ** 2, 0.0))))

# Theorem 3: X + c - 1 is at most the distance of the prediction from eta, and the root of the quadratic inequality
P, eta = G.uniform(0, 1, N), G.uniform(0, 1, N)
X, cc = np.where(P >= t, 1 - eta, eta), np.where(P >= t, t, 1 - t)
report("X + c - 1 - |P - eta| is never positive", (X + cc - 1 - abs(P - eta)).max(), 1e-12)
r2 = G.uniform(0, 1, N) * B
w, k, Q = upper(t, B, np.sqrt(r2)), np.maximum((1 - t) / t, t / (1 - t)), B - r2
report("w solves (w - Q)^2 = r^2 {(1 + kappa) w - Q}", abs((w - Q) ** 2 - r2 * ((1 + k) * w - Q)).max(), 1e-9)

# Theorem 3, supremum for t > 1/2 in exchanged coordinates: the atom moved to t + eps keeps Q and r exact, and its cost tends to w
bad, last = 0, []
for i in range(4000):
    q, x = G.uniform(0.02, 0.98), G.uniform(0.02, 0.5)
    v = q * (1 - q)
    Bi = G.uniform(0.001, 1) * v
    ri2 = G.uniform(0.001, 1) * Bi
    wi = float(upper(np.array(x), Bi, np.sqrt(ri2)))
    if wi > min((1 - x) * q, x * (1 - q)):
        continue
    Qi = Bi - ri2
    e0 = x * Qi / wi
    for eps in (1e-3, 1e-5, 1e-7):
        y = x + eps
        lo, hi = 0.0, y
        for _ in range(200):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if (y - m) ** 2 * Qi > ri2 * m * (1 - m) else (lo, m)
        e = (lo + hi) / 2 if Qi > 1e-15 else 0.0
        M = Qi / (e * (1 - e)) if Qi > 1e-15 else ri2 / y ** 2
        zero, one = 1 - q - M * (1 - e), q - M * e
        assert abs(M * (y - e) ** 2 - ri2) < 1e-9 and abs(M * e * (1 - e) - Qi) < 1e-9 and e >= e0 - 1e-9
        ok = zero >= -1e-12 and one >= -1e-12
        if eps == 1e-7:
            bad += not ok
            last.append(abs(M * x * (1 - e) - wi))
print("%-78s %d cases, %d with a negative mass at eps = 1e-7" % ("perturbed atom of the supremum", len(last), bad))
report("its cost against w at eps = 1e-7", max(last), 1e-4)

# common bound against separate bounds at t = 1/2: the unconditional branch
Bj, Bk = G.uniform(0.001, 0.25, N), G.uniform(0.001, 0.25, N)
big = (Bk > 5 * Bj - 16 * Bj ** 2) & (Bk > 2 * Bj * (1 - 2 * Bj))
assert (Bj[big & (Bk > 4 * Bj * (1 - 4 * Bj)) & (np.sqrt(np.maximum(Bk - 4 * Bj * (1 - 4 * Bj), 0)) >= np.sqrt(Bj))] <= 1 / 16 + 1e-9).all()
q = np.where(Bk <= 5 * Bj - 16 * Bj ** 2, np.sqrt(np.maximum(Bk - Bj, 0) / np.maximum(1 - 4 * Bj, 1e-12)) - np.sqrt(Bj), np.sqrt(np.maximum(Bk - 4 * Bj * (1 - 4 * Bj), 0)))
use = np.flatnonzero(Bk > 2 * Bj * (1 - 2 * Bj) + 1e-6)[:20000]
report("closed form of the tolerance at t = 1/2", abs(tolerance(np.full(len(use), 0.5), 0.5, Bj[use], Bk[use], 50) - q[use]).max(), 1e-6)

# SoftMCC of stretched predictions
p = G.beta(2, 3, 20000)
y = (G.random(20000) < p).astype(float)
soft = lambda x: ((x * y).mean() - x.mean() * y.mean()) / np.sqrt(y.mean() * (1 - y.mean()) * x.mean() * (1 - x.mean()))  # noqa: E731
m = p.mean()
lam = 0.999 * min(m / (m - p.min()), (1 - m) / (p.max() - m))
report("stretching by lambda multiplies SoftMCC by lambda", abs(soft(m + lam * (p - m)) / soft(p) - lam), 1e-9)


# common bound above the cost of the constant decisions: a worse score can have the smaller upper end (example found by the audit, pi = 0.5, t = 0.2, bound 0.05)
def values(w, p, e):
    """Prevalence, Brier score, calibration error, and cost at threshold u of a classifier with masses w, predictions p, and event frequencies e."""
    return w @ e, w @ (e * (1 - p) ** 2 + (1 - e) * p ** 2), np.sqrt(w @ (p - e) ** 2), lambda u: float(w @ np.where(p >= u, u * (1 - e), (1 - u) * e))


half = np.array([0.5, 0.5])
q1, B1, r1, R1 = values(half, np.array([0.19, 0.76]), np.array([0.24, 0.76]))
assert abs(q1 - 0.5) < 1e-12 and r1 <= 0.05 and B1 < 0.25 and abs(R1(0.2) - 0.12) < 1e-12
top = 0.1 + 0.05 / 3                                              # cost of any classifier with B = 0.25 and an error of at most 0.05: Var(eta) = r^2, so Pr(P < 0.2) <= 1/9
seen = 0.0
for _ in range(20000):
    w, e = G.dirichlet(np.ones(3)), G.uniform(0, 1, 3)
    e = 0.5 + (e - w @ e) * 0.05 / max(np.sqrt(w @ (e - w @ e) ** 2), 1e-9) * G.uniform(0, 1)
    d = G.normal(0, 1, 3)
    p = e + d * np.sqrt(w @ (e - 0.5) ** 2) / np.sqrt(w @ d ** 2)
    if (e < 0).any() or (e > 1).any() or (p < 0).any() or (p > 1).any():
        continue
    q, B_, r_, R_ = values(w, p, e)
    assert abs(q - 0.5) < 1e-9 and abs(B_ - 0.25) < 1e-9 and r_ <= 0.05 + 1e-9
    seen = max(seen, R_(0.2))
assert seen <= top < R1(0.2)
print("%-78s %.4f (B = %.5f) against at most %.4f (B = 0.25)" % ("upper ends above the cost 0.1 of the constant decision", R1(0.2), B1, top))

# loss of the best score under a common bound where w_1 <= phi, and the lower end for a score above V
n_loss = n_above = n_calibrated_bound = 0
for _ in range(40000):
    q, u, noise = G.uniform(0.05, 0.95), float(G.uniform(0.05, 0.95)), G.choice([0.02, 0.1, 0.4])
    cl = []
    for sharp in (0.2, 2.0):
        w, e = G.dirichlet(np.ones(4)), G.beta(sharp, sharp, 4)
        m = w @ e
        e = e * q / m if m > q else 1 - (1 - e) * (1 - q) / (1 - m)
        cl.append(values(w, np.clip(e + G.normal(0, noise, 4), 0, 1), e))
    cl.sort(key=lambda x: x[1])
    v = q * (1 - q)
    bound = max(cl[0][2], cl[1][2]) * G.uniform(1, 1.3)
    b1 = min(bound, np.sqrt(cl[0][1]))
    w1, l1 = float(upper(np.array(u), cl[0][1], b1)), float(lower(np.array(u), q, min(cl[0][1] - b1 ** 2, v), 0.0))
    if w1 <= float(phi(u, q)):
        n_loss += 1
        loss = cl[0][3](u) - min(cl[1][3](u), float(phi(u, q)))
        assert loss <= w1 - l1 + 1e-9, (q, u)
        d0 = min(cl[0][1], float(phi(u, q))) - float(lower(np.array(u), q, cl[0][1], 0.0))
        assert w1 - l1 >= d0 - 1e-12
        n_calibrated_bound += loss > d0 + 1e-9
    for _q, b_, r_, R_ in cl:
        if b_ > v:
            n_above += 1
            assert b_ - r_ ** 2 <= v + 1e-12 and r_ >= np.sqrt(b_ - v) - 1e-12
            assert R_(u) >= float(lower(np.array(u), q, b_ - (r_ * G.uniform(1, 1.2)) ** 2, 0.0)) - 1e-9
print("%-78s %d cases, in %d the loss exceeds the bound for calibration" % ("loss of the best score at most w_1 minus its lower end", n_loss, n_calibrated_bound))
print("%-78s %d cases" % ("score above V: error at least sqrt(B - V), cost at least the lower end", n_above))
w1, l2 = float(upper(np.array(0.5), 0.16, 0.05)), float(lower(np.array(0.5), 0.5, 0.17 - 0.0025, 0.0))
print("%-78s %.4f against %.4f" % ("pi = t = 0.5, scores 0.16 and 0.17, bound 0.05: loss against the calibrated bound", w1 - l2, 0.16 - float(lower(np.array(0.5), 0.5, 0.16, 0.0))))
assert w1 - l2 > 0.0735 and n_loss > 1000 and n_above > 1000
print("all checks passed")
