"""Independent recomputation of the numbers of H1, H2, H3 and R1.

Written from sections 3 to 8 of
protocol.md alone, without sight of
the analysis program of the experiment.  PROTOCOL_SHA256 names the version of
the protocol that is implemented here.

    python -X utf8 -B recompute.py --run <run folder> --config <config.json>
                                   --out <output.json> [--report-size N]

The program is direct on purpose.  Step 1 walks over all units, pairs and
thresholds and writes down the facts of every cell.  Step 2 only counts these
facts, once for each hypothesis.

Everything that can be decided in integers is decided in integers:

    score        p = 0 ... 10000 stands for p / 10000
    threshold    T = 100 t
    cost         100 - T for a false negative, T for a false positive
    Brier score  B = S / (10^8 n)   with S = sum of (p - 10000 y)^2
    V            pi (1 - pi) = n1 n0 / n^2   (n1 positive, n0 negative rows)
    B / V        n S / (10^8 n1 n0)

Shares and their differences are exact fractions.  Floating point is used for
the two ends U and L of the rule, for the standard error and for p-values.
"""

import argparse
import hashlib
import io
import json
import math
import time
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy
from scipy import stats

FORECASTS = 18                # six families, three treatments
TOP = 10000                   # stored score that stands for 1
MISSING = 65535               # marks a missing forecast
Z_CLEAR = 2.326347874         # section 5, clearly contradicted
RULE_MARGIN = 1e-12           # section 5, named if U < L - 1e-12

PROTOCOL_SHA256 = "7c94cc15aa2bfc0d930bbf4030a73943df0260eaab17334d273687232d536338"
# Sections 3 to 8 alone: the lines from "## 3." to the line before "## 9.", each ended by LF.
SECTIONS_SHA256 = "68f7dfa03991fa23bcc177732be778ce42207eefc06765566286a30ab32bfacc"

# Settings of sections 6 to 8 that are fixed by the text of the protocol.
R_ZERO, R_SMALL, R_MAIN = 0.0, 0.02, 0.05
ONE_PERCENT = Fraction(1, 100)
TWO_PERCENT = Fraction(2, 100)
NINETY_PERCENT = Fraction(90, 100)
P_LIMIT = 0.025
MIN_NONZERO = 5               # no p-value with fewer nonzero differences
MANY_NAMED_CELLS = 100        # section 8, third part of H1 for these datasets only


class Cell(NamedTuple):
    """The facts about one pair at one threshold."""
    named: tuple              # one truth value for every tolerance
    contradicted: bool        # risk of j larger than risk of k
    clear: bool               # clearly contradicted
    between: bool             # b_j < t < a_j, reported class means of j
    near_half: bool           # in the reference set around 1/2 (section 8)
    near_prevalence: bool     # in the reference set around pi (section 8)
    rival: bool               # b < t < a, class means implied by B_j and pi


class Pair(NamedTuple):
    tied: bool                # equal reported Brier scores
    skilled: bool             # B_j < V
    rival_score: Fraction     # difference of the skill scores, negative skill = 0
    cells: list


def require(condition, message):
    if not condition:
        raise SystemExit("STOP: " + message)


# --------------------------------------------------------------------------
# Section 5: the rule and the comparison of two risks
# --------------------------------------------------------------------------

def upper_end(brier, t, r):
    """U: largest risk of a forecast with this Brier score, calibration error <= r."""
    kappa = max((1 - t) / t, t / (1 - t))
    h = (kappa - 1) / 2
    r_j = min(r, math.sqrt(brier))
    return brier + h * r_j ** 2 + r_j * math.sqrt(kappa * brier + h ** 2 * r_j ** 2)


def lower_end(brier, pi, t, r):
    """L: smallest risk of a forecast with this Brier score, calibration error <= r."""
    v = pi * (1 - pi)
    beta = min(max(brier - r ** 2, 0.0), v)
    s = 1 - beta / v
    a = pi + (1 - pi) * s
    b = pi - pi * s
    if t <= a / 2:
        return t * beta / a
    if t >= (1 + b) / 2:
        return (1 - t) * beta / (1 - b)
    return ((1 - t) * pi + t * (1 - pi) - math.sqrt((t - pi) ** 2 + v * s)) / 2


def cost_of_rows(y, p, T):
    """Cost of every row in hundredths; a score acts as positive if p/10000 >= T/100."""
    acts = p >= 100 * T
    return (100 - T) * ((y == 1) & ~acts) + T * ((y == 0) & acts)


def clearly_larger(total, squares, rows):
    """Does the mean difference exceed Z_CLEAR standard errors?

    total and squares are the sum and the sum of squares of the row-wise cost
    differences (integers).  Their sample variance, with divisor rows - 1, is
    (rows * squares - total^2) / (rows (rows - 1)).
    """
    variance = (rows * squares - total * total) / (rows * (rows - 1))
    return total / rows > Z_CLEAR * math.sqrt(variance / rows)


# --------------------------------------------------------------------------
# Step 1: the facts of all cells
# --------------------------------------------------------------------------

def read_unit(folder, report_size):
    """Verified arrays of one unit and its reported numbers as integer sums."""
    require((folder / "scores.npz").is_file() and (folder / "unit.json").is_file(),
            f"unit {folder.name} is missing or incomplete")
    record = json.loads((folder / "unit.json").read_text(encoding="utf-8"))
    content = (folder / "scores.npz").read_bytes()
    require(hashlib.sha256(content).hexdigest() == record["scores_sha256"],
            f"{folder.name}: scores.npz does not have the recorded scores_sha256")
    with np.load(io.BytesIO(content), allow_pickle=False) as arrays:
        y_report = arrays["y_report"].astype(np.int64)
        y_decision = arrays["y_decision"].astype(np.int64)
        p_report = arrays["p_report"].astype(np.int64)
        p_decision = arrays["p_decision"].astype(np.int64)

    for y, p in ((y_report, p_report), (y_decision, p_decision)):
        require(p.shape == (FORECASTS, y.size) and y.size >= 2,
                f"{folder.name}: unexpected shape {p.shape}")
        require(bool(np.all((y == 0) | (y == 1))), f"{folder.name}: outcome not 0/1")
        require(bool(np.all((p <= TOP) | (p == MISSING))), f"{folder.name}: score above 10000")
        marked = p == MISSING
        require(bool(np.all(marked.any(axis=1) == marked.all(axis=1))),
                f"{folder.name}: forecast missing for a part of the rows only")
    missing = p_report[:, 0] == MISSING
    require(bool(np.all(missing == (p_decision[:, 0] == MISSING))),
            f"{folder.name}: forecast missing in one of the two blocks only")

    # Reported numbers: the first report_size rows of the report block.
    y = y_report[:report_size]
    p = p_report[:, :report_size]
    return {
        "available": [row for row in range(FORECASTS) if not missing[row]],
        "n": int(y.size),
        "n1": int(y.sum()),
        "n0": int(y.size - y.sum()),
        "S": [int(value) for value in ((p - TOP * y) ** 2).sum(axis=1)],
        "sum1": [int(value) for value in p[:, y == 1].sum(axis=1)],
        "sum0": [int(value) for value in p[:, y == 0].sum(axis=1)],
        "y": y_decision,
        "p": p_decision,
    }


def nearest_thresholds(thresholds, n, centre, number):
    """The `number` thresholds nearest to a centre, ties to the lower threshold.

    Distances are integers in percent times rows, |T n - centre|: the centre is
    50 n for 1/2 and 100 n1 for the prevalence pi = n1 / n.
    """
    order = sorted(thresholds, key=lambda T: (abs(T * n - centre), T))
    return set(order[:number])


def study_unit(unit, thresholds, tolerances):
    """One Pair for every two available forecasts, and the smallest |L - 1e-12 - U|."""
    n, n1, n0, S = unit["n"], unit["n1"], unit["n0"], unit["S"]
    y, p, rows = unit["y"], unit["p"], int(unit["y"].size)
    v = 10 ** 8 * n1 * n0                      # B < V  is  n S < v
    both_classes = v > 0
    costs = [cost_of_rows(y, p, T) for T in thresholds]

    upper, lower, skill = {}, {}, {}
    if both_classes:
        pi = n1 / n
        for m in unit["available"]:
            brier = S[m] / (10 ** 8 * n)
            upper[m] = [[upper_end(brier, T / 100, r) for r in tolerances] for T in thresholds]
            lower[m] = [[lower_end(brier, pi, T / 100, r) for r in tolerances] for T in thresholds]
            skill[m] = max(Fraction(0), 1 - Fraction(n * S[m], v))

    nothing = Cell((False,) * len(tolerances), False, False, False, False, False, False)
    nearest = math.inf
    pairs = []
    for first, second in combinations(unit["available"], 2):
        if S[first] == S[second] or not both_classes:
            pairs.append(Pair(S[first] == S[second], False, Fraction(0),
                              [nothing] * len(thresholds)))
            continue
        j, k = (first, second) if S[first] < S[second] else (second, first)
        between = [T for T in thresholds
                   if unit["sum0"][j] < 100 * T * n0 and unit["sum1"][j] > 100 * T * n1]
        near_half = nearest_thresholds(thresholds, n, 50 * n, len(between))
        near_prevalence = nearest_thresholds(thresholds, n, 100 * n1, len(between))
        cells = []
        for i, T in enumerate(thresholds):
            difference = costs[i][j] - costs[i][k]
            total = int(difference.sum())
            squares = int((difference * difference).sum())
            gaps = [lower[k][i][q] - RULE_MARGIN - upper[j][i][q] for q in range(len(tolerances))]
            nearest = min(nearest, min(abs(gap) for gap in gaps))
            cells.append(Cell(
                named=tuple(gap > 0 for gap in gaps),
                contradicted=total > 0,
                clear=clearly_larger(total, squares, rows),
                between=T in between,
                near_half=T in near_half,
                near_prevalence=T in near_prevalence,
                rival=S[j] < 10 ** 6 * T * n0 and S[j] < 10 ** 6 * (100 - T) * n1))
        pairs.append(Pair(False, n * S[j] < v, skill[j] - skill[k], cells))
    return pairs, nearest


# --------------------------------------------------------------------------
# Tests and limits
# --------------------------------------------------------------------------

def exact_upper_limit(count, number, level):
    """Clopper-Pearson upper limit: the proportion q with P(X <= count | q) = 1 - level."""
    if count == number:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(100):
        q = (low + high) / 2
        probability = sum(math.comb(number, i) * q ** i * (1 - q) ** (number - i)
                          for i in range(count + 1))
        low, high = (q, high) if probability > 1 - level else (low, q)
    return (low + high) / 2


def exact_signed_rank(values, alternative):
    """P-value from all sign patterns; zeros dropped, tied sizes share their mean rank."""
    kept = [value for value in values if value != 0]
    sizes = sorted(abs(value) for value in kept)
    twice_rank = {size: 2 * sizes.index(size) + sizes.count(size) + 1 for size in sizes}
    ways = {0: 1}                              # twice the positive rank sum -> sign patterns
    for value in kept:
        step = twice_rank[abs(value)]
        larger = dict(ways)
        for rank_sum, count in ways.items():
            larger[rank_sum + step] = larger.get(rank_sum + step, 0) + count
        ways = larger
    observed = sum(twice_rank[abs(value)] for value in kept if value > 0)
    patterns = 2 ** len(kept)
    at_least = Fraction(sum(c for s, c in ways.items() if s >= observed), patterns)
    at_most = Fraction(sum(c for s, c in ways.items() if s <= observed), patterns)
    if alternative == "greater":
        return float(at_least)
    return float(min(Fraction(1), 2 * min(at_least, at_most)))


def signed_rank(values, alternative):
    """Section 6: zero differences are taken out first, scipy.stats.wilcoxon with its
    default method is applied to the rest, and no p-value is given with fewer than five
    nonzero differences.

    p                      the value to report, None if it is not given
    p_zeros_removed_first  the same value under the name used in the first version
    p_exact                own exact sign-flip distribution; a check only, also below five
    """
    numbers = np.array([float(value) for value in values])
    kept = numbers[numbers != 0]
    p = None
    if kept.size >= MIN_NONZERO:
        p = float(stats.wilcoxon(kept, alternative=alternative).pvalue)
    return {"zero_values": int(numbers.size - kept.size),
            "positive_values": int((kept > 0).sum()),
            "negative_values": int((kept < 0).sum()),
            "tied_sizes": bool(np.unique(np.abs(kept)).size < kept.size),
            "p": p, "p_zeros_removed_first": p,
            "p_exact": exact_signed_rank(values, alternative) if kept.size else None}


def supported(test, average):
    """Section 6: p below 0.025 and a positive mean of the dataset values."""
    return test["p"] is not None and test["p"] < P_LIMIT and average > 0


# --------------------------------------------------------------------------
# Step 2: counting
# --------------------------------------------------------------------------

def mean(values):
    values = list(values)
    return sum(values, Fraction(0)) / len(values) if values else None


def ratio(part, whole):
    return Fraction(part, whole) if whole else None


def cells_of(pairs):
    return [cell for pair in pairs for cell in pair.cells]


def count_named(pairs, index):
    chosen = [cell for cell in cells_of(pairs) if cell.named[index]]
    return {"named": len(chosen),
            "contradicted": sum(cell.contradicted for cell in chosen),
            "clearly_contradicted": sum(cell.clear for cell in chosen)}


def hypothesis_1(data, main):
    counts = {d: count_named(pairs, main) for d, pairs in data.items()}
    cells = sum(len(cells_of(pairs)) for pairs in data.values())
    named = sum(c["named"] for c in counts.values())
    contradicted = sum(c["contradicted"] for c in counts.values())
    shares = {d: Fraction(c["contradicted"], c["named"]) for d, c in counts.items() if c["named"]}
    above = sum(share > ONE_PERCENT for share in shares.values())
    many = [d for d in shares if counts[d]["named"] >= MANY_NAMED_CELLS]
    many_above = sum(shares[d] > ONE_PERCENT for d in many)
    parts = {
        "pooled_share_at_most_1_percent":
            named > 0 and Fraction(contradicted, named) <= ONE_PERCENT,
        "mean_dataset_share_at_most_1_percent":
            named > 0 and mean(shares.values()) <= ONE_PERCENT,
        "at_least_90_percent_of_datasets_at_most_1_percent":
            named > 0 and Fraction(len(shares) - above, len(shares)) >= NINETY_PERCENT,
        "at_least_2_percent_of_cells_named":
            Fraction(named, cells) >= TWO_PERCENT,
    }
    return {
        "tolerance": R_MAIN,
        "cells": cells,
        "named": named,
        "contradicted": contradicted,
        "pooled_share": ratio(contradicted, named),
        "mean_dataset_share": mean(shares.values()),
        "datasets_that_name": len(shares),
        "datasets_at_most_1_percent": len(shares) - above,
        "datasets_above_1_percent": above,
        "share_of_datasets_at_most_1_percent": ratio(len(shares) - above, len(shares)),
        "named_share_of_cells": ratio(named, cells),
        "upper_limit_95_datasets_above_1_percent":
            exact_upper_limit(above, len(shares), 0.95) if shares else None,
        "upper_end_of_two_sided_95_interval":
            exact_upper_limit(above, len(shares), 0.975) if shares else None,
        "parts": parts,
        "met": all(parts.values()),
        "datasets_with_at_least_100_named_cells": len(many),
        "of_these_above_1_percent": many_above,
        "third_part_for_these_datasets":
            Fraction(len(many) - many_above, len(many)) >= NINETY_PERCENT if many else None,
        "dataset_shares": shares,
    }


def hypothesis_2(data, zero, small, main, minimum_cells):
    groups, values = {}, {}
    for d, pairs in data.items():
        cells = cells_of(pairs)
        only_zero = [cell for cell in cells if cell.named[zero] and not cell.named[small]]
        at_main = [cell for cell in cells if cell.named[main]]
        groups[d] = {
            "cells_named_at_0_not_at_0.02": len(only_zero),
            "contradicted_named_at_0_not_at_0.02": sum(cell.contradicted for cell in only_zero),
            "cells_named_at_0.05": len(at_main),
            "contradicted_named_at_0.05": sum(cell.contradicted for cell in at_main),
        }
        if min(len(only_zero), len(at_main)) >= minimum_cells:
            values[d] = (Fraction(groups[d]["contradicted_named_at_0_not_at_0.02"], len(only_zero))
                         - Fraction(groups[d]["contradicted_named_at_0.05"], len(at_main)))
    test, average = signed_rank(list(values.values()), "greater"), mean(values.values())
    return {"minimum_cells": minimum_cells, "number": len(values), "mean": average,
            "p_one_sided": test["p"], "supported": supported(test, average),
            "test": test, "dataset_values": values, "groups": groups}


def h3_pairs(pairs):
    """B_j < V, at least one threshold between the class means of j, at least one outside."""
    return [pair for pair in pairs
            if pair.skilled and 0 < sum(cell.between for cell in pair.cells) < len(pair.cells)]


def clear_shares(data, name):
    """For every pair of H3 the shares of clearly contradicted thresholds inside and
    outside one set of thresholds; name is the field of Cell that marks the set."""
    shares = {}
    for d, pairs in data.items():
        shares[d] = []
        for pair in h3_pairs(pairs):
            inside = [cell.clear for cell in pair.cells if getattr(cell, name)]
            outside = [cell.clear for cell in pair.cells if not getattr(cell, name)]
            shares[d].append((Fraction(sum(inside), len(inside)),
                              Fraction(sum(outside), len(outside))))
    return shares


def contrast(shares):
    """Outside minus inside: dataset values, their mean, the one-sided test, and the
    two shares as means over all pairs."""
    values = {d: mean(outside - inside for inside, outside in rows)
              for d, rows in shares.items() if rows}
    every = [row for rows in shares.values() for row in rows]
    return (values, mean(values.values()), signed_rank(list(values.values()), "greater"),
            mean(inside for inside, _ in every), mean(outside for _, outside in every))


def hypothesis_3(data):
    shares = clear_shares(data, "between")
    values, average, test, inside, outside = contrast(shares)
    return {"number": len(values), "mean": average,
            "pairs": sum(len(rows) for rows in shares.values()),
            "mean_over_pairs_share_between": inside,
            "mean_over_pairs_share_outside": outside,
            "p_one_sided": test["p"], "supported": supported(test, average),
            "test": test, "dataset_values": values,
            "pairs_per_dataset": {d: len(rows) for d, rows in shares.items()}}


def reference_sets(data):
    """Section 8: for every pair of H3 as many thresholds as lie between the class means,
    but those nearest to 1/2 or to pi.  First the contrast of H3 for the new set, then the
    share inside the new set minus the share between the class means, tested two-sided."""
    class_means = clear_shares(data, "between")
    result = {}
    for key, name in (("around_half", "near_half"), ("around_prevalence", "near_prevalence")):
        shares = clear_shares(data, name)
        values, average, test, inside, outside = contrast(shares)
        against = {d: mean(row[0] - base[0] for row, base in zip(rows, class_means[d]))
                   for d, rows in shares.items() if rows}
        comparison = signed_rank(list(against.values()), "two-sided")
        result[key] = {
            "number": len(values),
            "mean_over_pairs_share_inside": inside,
            "mean_over_pairs_share_outside": outside,
            "mean_contrast": average,
            "p_one_sided": test["p"],
            "contrast_test": test,
            "contrast_dataset_values": values,
            "reference_minus_class_means": {
                "mean": mean(against.values()),
                "positive_values": comparison["positive_values"],
                "negative_values": comparison["negative_values"],
                "p_two_sided": comparison["p"],
                "test": comparison,
                "dataset_values": against}}
    return result


def common_cut(candidates, wanted):
    """Names `wanted` cells from the largest score down; all ties at the cut enter
    with one fraction.  candidates: (score, dataset, cells, contradicted cells)."""
    named, contradicted = {}, {}
    taken, cut, fraction = Fraction(0), None, None
    groups = {}
    for score, d, cells, wrong in candidates:
        groups.setdefault(score, []).append((d, cells, wrong))
    for score in sorted(groups, reverse=True):
        if taken == wanted:
            break
        size = sum(cells for _, cells, _ in groups[score])
        cut, fraction = score, min(Fraction(1), (wanted - taken) / size)
        for d, cells, wrong in groups[score]:
            named[d] = named.get(d, Fraction(0)) + fraction * cells
            contradicted[d] = contradicted.get(d, Fraction(0)) + fraction * wrong
        taken += fraction * size
    return cut, fraction, named, contradicted


def comparison_r1(data, main):
    rule = {d: count_named(pairs, main) for d, pairs in data.items()}
    wanted = sum(c["named"] for c in rule.values())
    candidates = []
    for d, pairs in data.items():
        for pair in pairs:
            allowed = [cell.contradicted for cell in pair.cells if cell.rival]
            if allowed:
                candidates.append((pair.rival_score, d, len(allowed), sum(allowed)))
    cut, fraction, named, contradicted = common_cut(candidates, wanted)
    rule_wrong = sum(c["contradicted"] for c in rule.values())
    rival_named = sum(named.values(), Fraction(0))
    rival_wrong = sum(contradicted.values(), Fraction(0))
    rule_share = Fraction(rule_wrong, wanted) if wanted else None
    rival_share = rival_wrong / rival_named if rival_named else None
    values = {d: (rule[d]["contradicted"] - contradicted.get(d, Fraction(0)))
              / len(cells_of(pairs)) for d, pairs in data.items() if cells_of(pairs)}
    test = signed_rank(list(values.values()), "two-sided")
    supply = sum(cells for _, _, cells, _ in candidates)
    return {"named_by_rule": wanted, "named_by_rival": rival_named,
            "rival_candidate_cells": supply,
            "rival_has_fewer_cells_and_names_all": supply < wanted,
            "cut": cut, "fraction_at_cut": fraction,
            "rule_contradicted": rule_wrong, "rival_contradicted": rival_wrong,
            "rule_share": rule_share, "rival_share": rival_share,
            "difference_rule_minus_rival":
                rule_share - rival_share if wanted and rival_named else None,
            "mean_dataset_value": mean(values.values()),
            "p_two_sided": test["p"], "test": test,
            "dataset_values_rule_minus_rival_per_cell": values,
            # Section 7 takes the dataset values as rival minus rule.  The keys above keep the
            # direction of the first version; the two-sided p-value is the same for both.
            "rival_minus_rule": {
                "difference_of_shares":
                    rival_share - rule_share if wanted and rival_named else None,
                "mean_dataset_value": mean(-value for value in values.values()),
                "positive_values": test["negative_values"],
                "negative_values": test["positive_values"],
                "dataset_values": {d: -value for d, value in values.items()}},
            "rival_named_per_dataset": {d: named.get(d, Fraction(0)) for d in data},
            "rival_contradicted_per_dataset": {d: contradicted.get(d, Fraction(0)) for d in data}}


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

def close(x, y):
    return abs(x - y) < 1e-12


def self_test():
    """Points worked out by hand."""
    # t = 0.5: kappa = 1, h = 0.  U = 0.04 + 0.05 sqrt(0.04) = 0.05
    require(close(upper_end(0.04, 0.5, 0.05), 0.05), "self-test U, t = 0.5")
    # t = 0.2: kappa = 4, h = 1.5.  U = 0.025 + 1.5 * 0.01 + 0.1 sqrt(0.1 + 0.0225)
    #        = 0.025 + 0.015 + 0.1 * 0.35 = 0.075, and the same at t = 0.8
    require(close(upper_end(0.025, 0.2, 0.1), 0.075), "self-test U, t = 0.2")
    require(close(upper_end(0.025, 0.8, 0.1), 0.075), "self-test U, t = 0.8")
    # r above sqrt(B) is cut to sqrt(B) = 0.2:  U = 0.04 + 0.06 + 0.2 * 0.5 = 0.2 = B / t
    require(close(upper_end(0.04, 0.2, 0.9), 0.2), "self-test U, r cut")
    # pi = 0.5, B = 0.11, r = 0.1: beta = 0.1, s = 0.6, a' = 0.8, b' = 0.2
    # t = 0.2 <= 0.4: L = 0.2 * 0.1 / 0.8 = 0.025;  t = 0.8 >= 0.6: the same by symmetry
    require(close(lower_end(0.11, 0.5, 0.2, 0.1), 0.025), "self-test L, low t")
    require(close(lower_end(0.11, 0.5, 0.8, 0.1), 0.025), "self-test L, high t")
    # pi = 0.2, B = 0.09, r = 0: s = 0.4375, a' = 0.55, b' = 0.1125, t = 0.5 lies between
    # 0.275 and 0.55625: L = (0.1 + 0.4 - sqrt(0.09 + 0.07)) / 2 = (0.5 - 0.4) / 2 = 0.05
    require(close(lower_end(0.09, 0.2, 0.5, 0.0), 0.05), "self-test L, middle")
    # B above V: s = 0 and L is the smaller constant risk, min(0.5 * 0.8, 0.5 * 0.2) = 0.1
    require(close(lower_end(0.30, 0.2, 0.5, 0.0), 0.1), "self-test L, no skill")

    # t = 0.2, costs 80 and 20.  j acts on rows 1, 3; k acts on rows 1, 2, 3, 4
    # (its score 2000 in row 2 equals the threshold and acts as positive).
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([[9000, 1000, 8000, 100, 0], [5000, 2000, 7000, 3000, 0]])
    cost = cost_of_rows(y, p, 20)
    require(cost.tolist() == [[0, 80, 20, 0, 0], [0, 0, 20, 20, 0]], "self-test cost")
    # differences 0, 80, 0, -20, 0: sum 60, squares 6800, variance 1520,
    # mean 12 against a standard error of sqrt(304) = 17.4
    require(not clearly_larger(60, 6800, 5), "self-test standard error, not clear")
    require(math.isclose(np.std([0, 80, 0, -20, 0], ddof=1) ** 2, (5 * 6800 - 60 ** 2) / (5 * 4)),
            "self-test variance")
    # 50 differences of 1 and 50 of 0: mean 0.5, standard error 0.0503
    require(clearly_larger(50, 50, 100), "self-test standard error, clear")

    # Scores 3, 2, 1 with 2, 4, 5 cells; four cells wanted: all of the first, half of the second
    cut, fraction, named, wrong = common_cut([(3, "a", 2, 1), (2, "a", 4, 2), (1, "b", 5, 0)], 4)
    require((cut, fraction, named, wrong) == (2, Fraction(1, 2), {"a": 4}, {"a": 2}),
            "self-test common cut")

    # Three positive differences: 1/8 one-sided, 1/4 two-sided.  +1 and -1 share rank 1.5: 3/4
    require(exact_signed_rank([1, 2, 3], "greater") == 0.125, "self-test signed rank")
    require(exact_signed_rank([1, 2, 3, 0], "two-sided") == 0.25, "self-test signed rank, zero")
    require(exact_signed_rank([1, -1], "greater") == 0.75, "self-test signed rank, tie")
    # No event in 28: (1 - q)^28 = 0.05
    require(close(exact_upper_limit(0, 28, 0.95), 1 - 0.05 ** (1 / 28)), "self-test limit")
    require(abs(exact_upper_limit(3, 28, 0.95) - stats.beta.ppf(0.95, 4, 25)) < 1e-9,
            "self-test limit against the beta quantile")

    # Reference sets.  pi = 400/1600 = 0.25 lies midway between 0.2 and 0.3 and between
    # 0.1 and 0.4, the lower threshold comes first.  Around 1/2: 0.5, then 0.4, then 0.6.
    grid = [2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    require([nearest_thresholds(grid, 1600, 100 * 400, m) for m in (1, 2, 3)]
            == [{20}, {20, 30}, {20, 30, 10}], "self-test reference set around pi")
    require([nearest_thresholds(grid, 1600, 50 * 1600, m) for m in (1, 2, 3)]
            == [{50}, {50, 40}, {50, 40, 60}], "self-test reference set around 1/2")
    # Section 6: the zeros go first; five nonzero values give a p-value, four do not
    five, four = (signed_rank([0, 0] + list(range(1, m + 1)), "greater") for m in (5, 4))
    require(close(five["p"], 1 / 32) and five["p_exact"] == 1 / 32, "self-test p, five values")
    require(four["p"] is None and four["p_exact"] == 1 / 16, "self-test p, four values")
    require(supported({"p": 0.01}, 1) and not supported({"p": 0.01}, -1)
            and not supported({"p": None}, 1), "self-test supported")
    # Nine cells wanted, seven there: the rival names all of them
    cut, fraction, named, wrong = common_cut([(3, "a", 2, 1), (1, "b", 5, 0)], 9)
    require((cut, fraction, named, wrong) == (1, 1, {"a": 2, "b": 5}, {"a": 1, "b": 0}),
            "self-test rival with too few cells")


def check_invariants(data, tolerances, total, per_dataset, r1):
    order = sorted(range(len(tolerances)), key=lambda q: tolerances[q])
    for pairs in data.values():
        for cell in cells_of(pairs):
            require(cell.contradicted or not cell.clear, "clear but not contradicted")
            for small, large in zip(order, order[1:]):
                require(cell.named[small] or not cell.named[large],
                        "a cell is named at the larger tolerance only")
        for pair in pairs:
            require(sum(cell.between for cell in pair.cells)
                    == sum(cell.near_half for cell in pair.cells)
                    == sum(cell.near_prevalence for cell in pair.cells),
                    "a reference set does not have the size of the set between the class means")
    for table in [total] + [entry["named"] for entry in per_dataset.values()]:
        for counts in table.values():
            require(counts["clearly_contradicted"] <= counts["contradicted"] <= counts["named"],
                    "clearly contradicted <= contradicted <= named is violated")
    for r in total:
        for key in ("named", "contradicted", "clearly_contradicted"):
            require(total[r][key] == sum(entry["named"][r][key] for entry in per_dataset.values()),
                    "totals differ from the sum over datasets")
    require(r1["named_by_rival"] == min(r1["named_by_rule"], r1["rival_candidate_cells"]),
            "the rival does not name as many cells as the rule")


# --------------------------------------------------------------------------

def plain(value):
    """Exact fractions become floats, keys become text."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, Fraction):
        return float(value)
    return value


def main():
    parser = argparse.ArgumentParser(description="Independent recomputation of H1, H2, H3 and R1")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report-size", type=int)
    arguments = parser.parse_args()
    started = time.time()
    self_test()

    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    settings = config["analysis"]
    report_size = arguments.report_size or int(settings["report_size"])
    minimum_cells = int(settings["minimum_cells"])
    tolerances = [float(r) for r in settings["tolerances"]]
    thresholds = [round(100 * t) for t in settings["thresholds"]]
    require(all(abs(100 * t - T) < 1e-9 and 0 < T < 100
                for t, T in zip(settings["thresholds"], thresholds)),
            "100 t is not an integer between 1 and 99")
    require({R_ZERO, R_SMALL, R_MAIN} <= set(tolerances),
            "the tolerances 0, 0.02 and 0.05 have to be in the configuration")
    zero, small, main_index = (tolerances.index(r) for r in (R_ZERO, R_SMALL, R_MAIN))

    # Step 1
    data, nearest, short, one_class, missing = {}, math.inf, 0, 0, 0
    for dataset in config["datasets"]:
        data[dataset] = []
        for seed in config["seeds"]:
            unit = read_unit(arguments.run / "units" / f"d{dataset}_s{seed}", report_size)
            pairs, distance = study_unit(unit, thresholds, tolerances)
            data[dataset].extend(pairs)
            nearest = min(nearest, distance)
            short += unit["n"] < report_size
            one_class += unit["n1"] == 0 or unit["n0"] == 0
            missing += FORECASTS - len(unit["available"])

    # Step 2
    cells = sum(len(cells_of(pairs)) for pairs in data.values())
    total = {}
    for index, r in enumerate(tolerances):
        counts = count_named([pair for pairs in data.values() for pair in pairs], index)
        total[r] = dict(counts,
                        named_share_of_cells=ratio(counts["named"], cells),
                        contradicted_share=ratio(counts["contradicted"], counts["named"]),
                        clearly_contradicted_share=ratio(counts["clearly_contradicted"],
                                                         counts["named"]))
    per_dataset = {d: {"cells": len(cells_of(pairs)), "pairs": len(pairs),
                       "tied_pairs": sum(pair.tied for pair in pairs),
                       "named": {r: count_named(pairs, index)
                                 for index, r in enumerate(tolerances)}}
                   for d, pairs in data.items()}
    h1 = hypothesis_1(data, main_index)
    h2 = hypothesis_2(data, zero, small, main_index, minimum_cells)
    h3 = hypothesis_3(data)
    references = reference_sets(data)
    r1 = comparison_r1(data, main_index)
    check_invariants(data, tolerances, total, per_dataset, r1)

    result = {
        "meta": {
            "run": arguments.run.as_posix(), "config": arguments.config.as_posix(),
            "config_sha256": hashlib.sha256(arguments.config.read_bytes()).hexdigest(),
            "protocol_sha256": PROTOCOL_SHA256,
            "protocol_sections_3_to_8_sha256": SECTIONS_SHA256,
            "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "report_size": report_size, "units": len(config["datasets"]) * len(config["seeds"]),
            "scores_sha256_verified": True, "self_test_and_invariants": "passed",
            "units_with_fewer_report_rows": short,
            "units_with_one_class_in_report_rows": one_class,
            "missing_forecasts": missing,
            "pairs": sum(entry["pairs"] for entry in per_dataset.values()),
            "tied_pairs": sum(entry["tied_pairs"] for entry in per_dataset.values()),
            "smallest_distance_of_U_from_L_minus_margin": nearest,
        },
        "cells": cells, "per_dataset": per_dataset, "named": total,
        "H1": h1, "H2": h2, "H3": h3, "H3_reference": references, "R1": r1,
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(plain(result), indent=1, allow_nan=False) + "\n",
                             encoding="utf-8")

    def show(value, digits=6):
        return "none" if value is None else f"{float(value):.{digits}g}"

    meta = result["meta"]
    print(f"units {meta['units']}, pairs {meta['pairs']} ({meta['tied_pairs']} tied), cells {cells}, "
          f"report rows {report_size} ({short} units have fewer)")
    for r, c in total.items():
        print(f"  tolerance {r:<5}: named {c['named']} ({show(c['named_share_of_cells'])}), "
              f"contradicted {c['contradicted']} ({show(c['contradicted_share'])}), "
              f"clearly {c['clearly_contradicted']} ({show(c['clearly_contradicted_share'])})")
    print(f"H1 met: {h1['met']}  pooled {show(h1['pooled_share'])}, "
          f"mean of dataset shares {show(h1['mean_dataset_share'])}, "
          f"datasets at most 1%: {h1['datasets_at_most_1_percent']}/{h1['datasets_that_name']}, "
          f"named {show(h1['named_share_of_cells'])} of the cells, upper limit "
          f"{show(h1['upper_limit_95_datasets_above_1_percent'])}")
    print(f"   datasets with at least {MANY_NAMED_CELLS} named cells: "
          f"{h1['datasets_with_at_least_100_named_cells']}, "
          f"above 1%: {h1['of_these_above_1_percent']}")
    for name, h in (("H2", h2), ("H3", h3)):
        print(f"{name} supported: {h['supported']}  datasets {h['number']} "
              f"({h['test']['zero_values']} zero), mean {show(h['mean'])}, one-sided p "
              f"{show(h['p_one_sided'])} (own exact {show(h['test']['p_exact'])})")
    print(f"   H3 pairs {h3['pairs']}, share between {show(h3['mean_over_pairs_share_between'])}, "
          f"outside {show(h3['mean_over_pairs_share_outside'])}")
    for key, h in references.items():
        against = h["reference_minus_class_means"]
        print(f"   {key}: inside {show(h['mean_over_pairs_share_inside'])}, outside "
              f"{show(h['mean_over_pairs_share_outside'])}, contrast {show(h['mean_contrast'])}, "
              f"one-sided p {show(h['p_one_sided'])}; inside minus class means "
              f"{show(against['mean'])} (+{against['positive_values']} -{against['negative_values']}), "
              f"two-sided p {show(against['p_two_sided'])}")
    print(f"R1 cut {show(r1['cut'], 10)} (fraction {show(r1['fraction_at_cut'])}), contradicted share "
          f"rule {show(r1['rule_share'])}, rival {show(r1['rival_share'])}, rival minus rule "
          f"{show(r1['rival_minus_rule']['difference_of_shares'])}, two-sided p "
          f"{show(r1['p_two_sided'])} (own exact {show(r1['test']['p_exact'])}), "
          f"nonzero {r1['test']['positive_values'] + r1['test']['negative_values']}")
    if r1["rival_has_fewer_cells_and_names_all"]:
        print("   The rival has fewer cells than the rule names and names all of them.")
    print(f"{time.time() - started:.1f} s, written: {arguments.out}")


if __name__ == "__main__":
    main()
