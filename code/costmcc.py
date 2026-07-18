"""costmcc.py - Cost-sensitive and prevalence-adjusted MCC family (Paper 2, CostMCC).

This module builds on the threshold-free SoftMCC core (soft confusion-matrix
counts, probabilistic MCC). It exposes one class-weighted correlation family
through two operational parameterizations:

  cs_soft_mcc  : cost-sensitive SoftMCC. A class-dependent weight w_i embeds the
                 misclassification-cost asymmetry into the correlation structure.
                 Reduces EXACTLY to soft_mcc when c_fp == c_fn.

  pi_adjusted_mcc : prevalence-adjusted SoftMCC. A class-dependent weight rebalances
                 the two classes to a reference prevalence pi0 (default 0.5),
                 separating discrimination from base rate. Reduces EXACTLY to
                 soft_mcc when the empirical prevalence already equals pi0.

The two interfaces are exactly reparameterizable at a fixed empirical
prevalence; they retain different operational meanings but are not distinct
mathematical score families. Both use the weighted-correlation identity
  SoftMCC = cov(p,y) / sqrt( pbar(1-pbar) * ybar(1-ybar) ).

No fabricated numbers; closed forms are verified numerically in
verify_theory.py to ~1e-12.
"""
from __future__ import annotations
import numpy as np


# ---------------------------------------------------------------------------
# Paper-1 SoftMCC (unweighted), reproduced for self-containment and reduction
# checks. Identical to SCI-s1e1-SoftMCC/03_experiments/scripts/softmcc_eval.py.
# ---------------------------------------------------------------------------
def soft_mcc(y_true, y_prob, eps=1e-12):
    """Threshold-free probabilistic MCC (soft confusion-matrix counts)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    tp = np.sum(p * y)
    fp = np.sum(p * (1 - y))
    fn = np.sum((1 - p) * y)
    tn = np.sum((1 - p) * (1 - y))
    num = tp * tn - fp * fn
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps
    return num / den


# ---------------------------------------------------------------------------
# Weighted soft confusion counts and the weighted SoftMCC kernel.
# Given nonnegative per-sample weights w_i, define
#   TP_w = sum w_i p_i y_i,      FP_w = sum w_i p_i (1-y_i),
#   FN_w = sum w_i (1-p_i) y_i,  TN_w = sum w_i (1-p_i)(1-y_i),
# and plug into the standard MCC algebra. This is the common engine for both
# variants; the variants differ only in how w_i is constructed.
# ---------------------------------------------------------------------------
def _weighted_soft_mcc(y, p, w, eps=1e-12):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.asarray(w, dtype=float)
    tp = np.sum(w * p * y)
    fp = np.sum(w * p * (1 - y))
    fn = np.sum(w * (1 - p) * y)
    tn = np.sum(w * (1 - p) * (1 - y))
    num = tp * tn - fp * fn
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps
    return num / den


def cost_weights(y, c_fp=1.0, c_fn=1.0):
    """Class-dependent cost weights: w_i = c_fn if y_i=1 else c_fp.

    Rationale: a false negative is an error on a positive instance (weight c_fn);
    a false positive is an error on a negative instance (weight c_fp). Weighting
    each instance by the cost of erring on it embeds the cost ratio r = c_fn/c_fp
    into the correlation structure. Overall scale of the weights cancels in the
    MCC ratio, so only the ratio r matters.
    """
    y = np.asarray(y, dtype=float)
    return np.where(y == 1, float(c_fn), float(c_fp))


def cost_to_reference_prevalence(empirical_pi, c_fp=1.0, c_fn=1.0):
    """Map a positive/negative cost pair to the equivalent reference prevalence.

    At empirical prevalence ``pi``, cs-SoftMCC with class weights
    ``(c_fn, c_fp)`` equals pi-MCC at

        pi0 = c_fn*pi / (c_fn*pi + c_fp*(1-pi)).

    The equality follows because the two class-weight vectors differ only by a
    positive common scale, which cancels from weighted MCC.
    """
    pi = float(empirical_pi)
    c_fp = float(c_fp)
    c_fn = float(c_fn)
    if not 0.0 < pi < 1.0:
        raise ValueError("empirical_pi must lie in (0, 1)")
    if c_fp <= 0.0 or c_fn <= 0.0:
        raise ValueError("costs must be positive")
    return (c_fn * pi) / (c_fn * pi + c_fp * (1.0 - pi))


def reference_prevalence_to_cost_ratio(empirical_pi, pi0):
    """Return the equivalent cost ratio ``c_fn/c_fp`` for ``pi-MCC(pi0)``."""
    pi = float(empirical_pi)
    pi0 = float(pi0)
    if not 0.0 < pi < 1.0 or not 0.0 < pi0 < 1.0:
        raise ValueError("empirical_pi and pi0 must lie in (0, 1)")
    return (pi0 / (1.0 - pi0)) * ((1.0 - pi) / pi)


def cs_soft_mcc(y_true, y_prob, c_fp=1.0, c_fn=1.0, eps=1e-12):
    """Cost-sensitive SoftMCC.

    Special case: c_fp == c_fn  ->  identical to soft_mcc (weights are constant
    and cancel). Verified numerically in verify_theory.py.
    """
    w = cost_weights(y_true, c_fp=c_fp, c_fn=c_fn)
    return _weighted_soft_mcc(y_true, y_prob, w, eps=eps)


def prevalence_weights(y, pi0=0.5):
    """Class-balancing weights that map the empirical prevalence to pi0.

    Let pi = mean(y) be the empirical positive rate. Assign every positive the
    weight pi0/pi and every negative the weight (1-pi0)/(1-pi). After weighting,
    the effective positive mass is pi0 and the effective negative mass is 1-pi0,
    regardless of the sampled prevalence. This separates discrimination from the
    base rate.

    Special case: pi == pi0  ->  both weights equal 1  ->  identical to soft_mcc.
    """
    y = np.asarray(y, dtype=float)
    pi = float(np.mean(y))
    if pi <= 0.0 or pi >= 1.0:
        # degenerate single-class sample: fall back to uniform weights
        return np.ones_like(y)
    w_pos = pi0 / pi
    w_neg = (1.0 - pi0) / (1.0 - pi)
    return np.where(y == 1, w_pos, w_neg)


def pi_adjusted_mcc(y_true, y_prob, pi0=0.5, eps=1e-12):
    """Prevalence-adjusted SoftMCC (reference prevalence pi0, default 0.5).

    Special case: empirical prevalence == pi0  ->  identical to soft_mcc.
    For any positive cost pair, choosing ``pi0`` with
    :func:`cost_to_reference_prevalence` gives exactly the corresponding
    cs-SoftMCC value. Verified numerically in verify_theory.py.
    """
    w = prevalence_weights(y_true, pi0=pi0)
    return _weighted_soft_mcc(y_true, y_prob, w, eps=eps)


# ---------------------------------------------------------------------------
# Decision-analytic primitive: net benefit (Vickers & Elkin 2006).
# At a decision threshold t, treating p_i >= t as "act":
#   NB(t) = TP/N - FP/N * (t/(1-t)),
# where the odds t/(1-t) is the exchange rate of false positives for true
# positives implied by the threshold. With explicit costs c_fp, c_fn the
# cost-weighted net benefit per instance is
#   NB_cost(t) = (c_fn*TP - c_fp*FP)/N
# evaluated on hard predictions at threshold t. The Bayes-optimal threshold for
# the cost ratio is t* = c_fp/(c_fp + c_fn).
# ---------------------------------------------------------------------------
def net_benefit(y_true, y_prob, t):
    """Standard (Vickers) net benefit at threshold t. Range scaled per-instance."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    n = len(y)
    pred = (p >= t).astype(float)
    tp = np.sum(pred * y)
    fp = np.sum(pred * (1 - y))
    if t >= 1.0:
        return tp / n  # avoid division by zero; odds -> inf handled by t<1 grids
    return tp / n - (fp / n) * (t / (1.0 - t))


def cost_net_benefit(y_true, y_prob, t, c_fp=1.0, c_fn=1.0):
    """Cost-weighted net benefit per instance at threshold t.

    NB_cost = (c_fn * TP - c_fp * FP) / N. Higher is better. This is the realized
    decision utility a model delivers when its score is thresholded at t under the
    stated cost structure; it is the ground-truth quantity our metrics aim to track.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    n = len(y)
    pred = (p >= t).astype(float)
    tp = np.sum(pred * y)
    fp = np.sum(pred * (1 - y))
    return (c_fn * tp - c_fp * fp) / n


def bayes_threshold(c_fp=1.0, c_fn=1.0):
    """Bayes-optimal decision threshold for the given cost ratio."""
    return c_fp / (c_fp + c_fn)
