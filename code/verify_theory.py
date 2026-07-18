"""verify_theory.py - Numerical verification of the CostMCC closed forms and
special-case reductions (Paper 2). Mirrors the THEORY.md discipline of Paper 1:
every analytic identity is checked numerically to ~1e-12 over many random draws.

Run: python3 verify_theory.py
Prints PASS/FAIL and the max absolute error for each proposition.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import matthews_corrcoef
from costmcc import (soft_mcc, cs_soft_mcc, pi_adjusted_mcc,
                     _weighted_soft_mcc, cost_weights, prevalence_weights,
                     cost_to_reference_prevalence,
                     reference_prevalence_to_cost_ratio, bayes_threshold)

RNG = np.random.default_rng(20260616)
TOL = 1e-10


def weighted_cov(p, y, w):
    w = w / np.sum(w)
    pbar = np.sum(w * p)
    ybar = np.sum(w * y)
    return np.sum(w * (p - pbar) * (y - ybar))


def weighted_soft_mcc_closed_form(y, p, w, eps=0.0):
    """Closed form: weighted SoftMCC = cov_w(p,y)/sqrt(pbar_w(1-pbar_w)*ybar_w(1-ybar_w)).

    Derived by the same cancellation as Paper-1 P1 but with the weighted moments.
    """
    wn = w / np.sum(w)
    pbar = np.sum(wn * p)
    ybar = np.sum(wn * y)
    cov = np.sum(wn * (p - pbar) * (y - ybar))
    den = np.sqrt(pbar * (1 - pbar) * ybar * (1 - ybar))
    return cov / den


def report(name, max_err, passed):
    flag = "PASS" if passed else "FAIL"
    print(f"[{flag}] {name:55s} max abs err = {max_err:.2e}")
    return passed


def main():
    all_ok = True

    # ---- P1: weighted-correlation closed form for the weighted SoftMCC engine.
    errs = []
    for _ in range(2000):
        n = RNG.integers(40, 400)
        y = RNG.integers(0, 2, size=n).astype(float)
        if y.sum() == 0 or y.sum() == n:
            continue
        p = RNG.uniform(0, 1, size=n)
        w = RNG.uniform(0.1, 5.0, size=n)
        a = _weighted_soft_mcc(y, p, w, eps=0.0)
        b = weighted_soft_mcc_closed_form(y, p, w)
        errs.append(abs(a - b))
    all_ok &= report("P1 weighted SoftMCC = weighted-correlation closed form",
                     max(errs), max(errs) < TOL)

    # ---- P2: cs-SoftMCC reduces EXACTLY to soft_mcc when c_fp == c_fn.
    errs = []
    for _ in range(2000):
        n = RNG.integers(40, 400)
        y = RNG.integers(0, 2, size=n).astype(float)
        if y.sum() == 0 or y.sum() == n:
            continue
        p = RNG.uniform(0, 1, size=n)
        c = RNG.uniform(0.5, 20.0)  # equal costs at arbitrary common value
        a = cs_soft_mcc(y, p, c_fp=c, c_fn=c, eps=0.0)
        b = soft_mcc(y, p, eps=0.0)
        errs.append(abs(a - b))
    all_ok &= report("P2 cs-SoftMCC(c,c) == SoftMCC  (cost=1 special case)",
                     max(errs), max(errs) < TOL)

    # ---- P3: pi-adjusted MCC reduces EXACTLY to soft_mcc when empirical pi == pi0.
    # Build samples whose empirical prevalence is exactly pi0 by construction.
    errs = []
    for _ in range(2000):
        m = RNG.integers(20, 200)  # positives count
        y = np.concatenate([np.ones(m), np.zeros(m)])  # prevalence exactly 0.5
        n = len(y)
        p = RNG.uniform(0, 1, size=n)
        a = pi_adjusted_mcc(y, p, pi0=0.5, eps=0.0)
        b = soft_mcc(y, p, eps=0.0)
        errs.append(abs(a - b))
    all_ok &= report("P3 pi-MCC == SoftMCC when prevalence == pi0  (pi=0.5 case)",
                     max(errs), max(errs) < TOL)

    # ---- P3b: general pi0 - if we set pi0 to the empirical prevalence, weights
    # are constant and pi-MCC == SoftMCC for arbitrary imbalance.
    errs = []
    for _ in range(2000):
        n = RNG.integers(60, 400)
        y = (RNG.uniform(0, 1, size=n) < RNG.uniform(0.05, 0.5)).astype(float)
        if y.sum() == 0 or y.sum() == n:
            continue
        pi = y.mean()
        p = RNG.uniform(0, 1, size=n)
        a = pi_adjusted_mcc(y, p, pi0=pi, eps=0.0)
        b = soft_mcc(y, p, eps=0.0)
        errs.append(abs(a - b))
    all_ok &= report("P3b pi-MCC(pi0=empirical) == SoftMCC (any prevalence)",
                     max(errs), max(errs) < TOL)

    # ---- P4: full reduction to CLASSICAL MCC. With hard predictions p in {0,1},
    # equal costs and balanced prevalence, cs-SoftMCC and pi-MCC equal the standard
    # Matthews phi coefficient.
    errs_cs, errs_pi = [], []
    for _ in range(2000):
        m = RNG.integers(20, 150)
        y = np.concatenate([np.ones(m), np.zeros(m)]).astype(int)  # pi=0.5
        n = len(y)
        p = RNG.integers(0, 2, size=n).astype(float)  # hard {0,1} predictions
        yp = p.astype(int)
        if len(np.unique(yp)) < 2:
            continue
        phi = matthews_corrcoef(y, yp)
        errs_cs.append(abs(cs_soft_mcc(y, p, c_fp=1.0, c_fn=1.0, eps=0.0) - phi))
        errs_pi.append(abs(pi_adjusted_mcc(y, p, pi0=0.5, eps=0.0) - phi))
    all_ok &= report("P4a cs-SoftMCC(1,1) on hard preds, pi=0.5 == classical MCC",
                     max(errs_cs), max(errs_cs) < TOL)
    all_ok &= report("P4b pi-MCC(0.5) on hard preds, pi=0.5 == classical MCC",
                     max(errs_pi), max(errs_pi) < TOL)

    # ---- P5: scale invariance of cs-SoftMCC in the cost pair. Multiplying both
    # costs by any kappa>0 leaves cs-SoftMCC unchanged (only the ratio matters).
    errs = []
    for _ in range(2000):
        n = RNG.integers(40, 400)
        y = (RNG.uniform(0, 1, size=n) < RNG.uniform(0.05, 0.5)).astype(float)
        if y.sum() == 0 or y.sum() == n:
            continue
        p = RNG.uniform(0, 1, size=n)
        c_fp = RNG.uniform(0.5, 5.0)
        c_fn = RNG.uniform(0.5, 5.0)
        kappa = RNG.uniform(0.1, 10.0)
        a = cs_soft_mcc(y, p, c_fp=c_fp, c_fn=c_fn, eps=0.0)
        b = cs_soft_mcc(y, p, c_fp=kappa * c_fp, c_fn=kappa * c_fn, eps=0.0)
        errs.append(abs(a - b))
    all_ok &= report("P5 cs-SoftMCC scale-invariant in cost pair (ratio only)",
                     max(errs), max(errs) < TOL)

    # ---- P6: exact reparameterization between cost and reference-prevalence
    # interfaces. Their class weights differ only by a common positive scale.
    errs_score, errs_ratio = [], []
    for _ in range(5000):
        n = RNG.integers(40, 400)
        y = (RNG.uniform(0, 1, size=n) < RNG.uniform(0.05, 0.6)).astype(float)
        if y.sum() == 0 or y.sum() == n:
            continue
        p = RNG.uniform(0, 1, size=n)
        c_fp = RNG.uniform(0.2, 10.0)
        c_fn = RNG.uniform(0.2, 10.0)
        pi = float(y.mean())
        pi0 = cost_to_reference_prevalence(pi, c_fp=c_fp, c_fn=c_fn)
        a = cs_soft_mcc(y, p, c_fp=c_fp, c_fn=c_fn, eps=0.0)
        b = pi_adjusted_mcc(y, p, pi0=pi0, eps=0.0)
        errs_score.append(abs(a - b))
        recovered = reference_prevalence_to_cost_ratio(pi, pi0)
        errs_ratio.append(abs(recovered - c_fn / c_fp))
    all_ok &= report("P6a cs-SoftMCC == pi-MCC under exact reparameterization",
                     max(errs_score), max(errs_score) < TOL)
    all_ok &= report("P6b inverse mapping recovers c_fn/c_fp",
                     max(errs_ratio), max(errs_ratio) < TOL)

    # ---- P7: bounded range [-1, 1] for both variants over random draws.
    vals = []
    for _ in range(5000):
        n = RNG.integers(40, 400)
        y = (RNG.uniform(0, 1, size=n) < RNG.uniform(0.05, 0.6)).astype(float)
        if y.sum() == 0 or y.sum() == n:
            continue
        p = RNG.uniform(0, 1, size=n)
        c_fp = RNG.uniform(0.2, 10.0)
        c_fn = RNG.uniform(0.2, 10.0)
        pi0 = RNG.uniform(0.2, 0.8)
        vals.append(cs_soft_mcc(y, p, c_fp=c_fp, c_fn=c_fn, eps=0.0))
        vals.append(pi_adjusted_mcc(y, p, pi0=pi0, eps=0.0))
    vals = np.array(vals)
    over = np.max(np.abs(vals)) - 1.0
    all_ok &= report("P7 |cs-SoftMCC|,|pi-MCC| <= 1 (range bound)",
                     max(over, 0.0), over < TOL)

    # ---- P8: Bayes threshold sanity (t* = c_fp/(c_fp+c_fn)); symmetric costs -> 0.5
    errs = []
    for _ in range(1000):
        c_fp = RNG.uniform(0.2, 10.0)
        c_fn = RNG.uniform(0.2, 10.0)
        t = bayes_threshold(c_fp, c_fn)
        errs.append(abs(t - c_fp / (c_fp + c_fn)))
    errs.append(abs(bayes_threshold(1.0, 1.0) - 0.5))
    all_ok &= report("P8 Bayes threshold t* = c_fp/(c_fp+c_fn)",
                     max(errs), max(errs) < TOL)

    print()
    print("ALL PROPOSITIONS PASS" if all_ok else "SOME PROPOSITIONS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
