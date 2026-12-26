"""Applies the comparison procedure of the article to a table of reported scores.

python compare_scores.py <table.csv> --prevalence 0.303 [--threshold 0.5] [--bound 0.05] [--out result.csv]

The table has the columns name and brier. Two more columns are optional:
    calibration_error   a bound on the root-mean-square calibration error of the classifier; --bound sets one common bound for all classifiers without such a value
    softmcc             SoftMCC in the place of brier. Without a bound it is read as the skill score of a calibrated classifier. With a bound, the column mean_prediction
                        is needed as well, and the range of Brier scores that these numbers leave takes the place of the score; otherwise no decision is given.
The classifier with the best score is compared with every other one. The program writes

    skill              skill score 1 - B / (pi (1 - pi)), or SoftMCC
    settled_from, settled_to   thresholds at which the scores settle the comparison under exact calibration (empty: at none, or the score of the competitor exceeds pi (1 - pi), which excludes calibration)
    tolerance          calibration error below which the comparison stays settled at the chosen threshold (empty: open under exact calibration, a score above pi (1 - pi), or SoftMCC input)
    discarded          yes if the comparison is settled at the chosen threshold for the given bounds, no if not, empty without a valid bound

and prints the largest possible loss of choosing the best score if the two error costs sum to one. Reported scores and the prevalence are read as exact numbers.
"""
import argparse
import csv
import sys
from math import isclose, sqrt

import numpy as np

from rule_lib import constant_risk, excludes, lower, tolerance, upper


def soft_range(S, mu, pi, r):
    """Smallest and largest Brier score of a classifier with SoftMCC S >= 0, mean prediction mu and a calibration error of at most r >= |mu - pi|."""
    V = pi * (1 - pi)
    g, d = S * sqrt(V * mu * (1 - mu)), mu - pi
    q2 = max(r * r - d * d, 0.0)
    mid, half = V - g + d * d + q2 / 2, sqrt(q2) / 2 * sqrt(q2 + 4 * g)
    return mid - half, mid + half


def settled_interval(pi, Bj, Bk):
    """Open interval of thresholds at which calibrated classifiers with these Brier scores are ordered by their scores, or None. A score above pi (1 - pi) excludes calibration, so it gives None."""
    V = pi * (1 - pi)
    if Bk > V + 1e-12:
        return None
    Bk = min(Bk, V)
    sj, sk = 1 - Bj / V, 1 - Bk / V
    if sj <= 0 or sk >= sj * sj - 1e-12:
        return None
    if Bk <= 2 * Bj:
        centre, half = pi + (1 - 2 * pi) * sj / 2, sqrt(sj * sj - sk) / 2
        return centre - half, centre + half
    a, b = 1 - Bk / pi, Bk / (1 - pi)
    return a * Bj / Bk, 1 - (1 - b) * Bj / Bk


def compare(rows, pi, t, common=None):
    """rows: dictionaries with name, brier or softmcc, and optionally calibration_error and mean_prediction. Returns a summary of the best score and one record per competitor."""
    V, known = pi * (1 - pi), []
    for x in rows:
        r = x.get("calibration_error")
        r = common if r is None else r
        if x.get("brier") is not None:
            known.append((x["name"], x["brier"], (x["brier"], x["brier"]), r, True))
            continue
        S, mu = x["softmcc"], x.get("mean_prediction")
        span = (V * (1 - S),) * 2 if not r else soft_range(S, mu, pi, r) if mu is not None and S >= 0 and r >= abs(mu - pi) else None
        known.append((x["name"], V * (1 - S), span, r, False))
    name1, B1, span1, r1, exact1 = min(known, key=lambda x: x[1])
    out = []
    for name, B, span, r, exact in known:
        if name == name1:
            continue
        ends = settled_interval(pi, B1, B)
        tol = float(tolerance(t, pi, B1, B, 60)) if exact and exact1 and B <= V + 1e-12 else -1.0
        valid = r is not None and r1 is not None and span is not None and span1 is not None and span[0] - r * r <= V + 1e-12      # a valid bound satisfies B - r^2 <= V
        out.append({"name": name, "brier": B, "skill": 1 - B / V, "settled_from": ends and ends[0], "settled_to": ends and ends[1], "tolerance": tol if tol > 0 else None,
                    "discarded": bool(excludes(t, pi, span1[1], min(r1, sqrt(span1[1])), span[0], min(r, sqrt(max(span[0], 0.0))))) if valid else None})
    best = {"best": name1, "skill": 1 - B1 / V, "loss": None, "calibrated": not r1}
    if not r1 and B1 < V and not isclose(B1, V):
        best["loss"] = float(min(B1, constant_risk(t, pi)) - lower(t, pi, B1, 0.0))
    elif r1 and span1 is not None:
        r = min(r1, sqrt(span1[1]))
        top = float(upper(t, span1[1], r))
        best["loss"] = top - float(lower(t, pi, span1[0], min(r1, sqrt(max(span1[0], 0.0))))) if top <= float(constant_risk(t, pi)) else None
    return best, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table")
    p.add_argument("--prevalence", type=float, required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--bound", type=float)
    p.add_argument("--out")
    a = p.parse_args()
    if not (0 < a.prevalence < 1 and 0 < a.threshold < 1):
        sys.exit("prevalence and threshold have to lie strictly between 0 and 1")
    with open(a.table, encoding="utf-8-sig", newline="") as f:
        rows = [{"name": x["name"], **{k: float(x[k]) for k in ("brier", "softmcc", "calibration_error", "mean_prediction") if x.get(k)}} for x in csv.DictReader(f)]
    if len({x["name"] for x in rows}) != len(rows) or len(rows) < 2:
        sys.exit("the table needs at least two classifiers with different names")
    if any(("brier" in x) == ("softmcc" in x) for x in rows):
        sys.exit("every classifier needs either brier or softmcc")
    best, out = compare(rows, a.prevalence, a.threshold, a.bound)
    show = lambda v: "" if v is None else ("yes" if v else "no") if isinstance(v, (bool, np.bool_)) else "%.4f" % v if isinstance(v, float) else str(v)  # noqa: E731
    print("best score: %s (skill score %.3f)" % (best["best"], best["skill"]))
    if best["loss"] is not None:
        print("largest possible loss of choosing it at threshold %g%s: %.4f" % (a.threshold, " under calibration" if best["calibrated"] else " with the given bound", best["loss"]))
    elif best["skill"] <= 0:
        print("no classifier has positive skill: a constant decision has the smaller largest cost")
    else:
        print("loss of choosing it at threshold %g not bounded by these numbers: a constant decision has the smaller largest cost, or the bound is not usable" % a.threshold)
    table = [list(out[0])] + [[show(v) for v in x.values()] for x in out]
    for x in table:
        print("  ".join(v.ljust(max(len(y[i]) for y in table)) for i, v in enumerate(x)).rstrip())
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(table)


if __name__ == "__main__":
    main()
