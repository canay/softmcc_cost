"""Gaps in threshold risk of pairs matched on (a, b), Brier score or AUC (Supplementary Tables S5 and S6).

near_match_gaps.csv columns: cell (D at t = 0.5, D_sensitivity at the other eight thresholds), criterion, tolerance,
stratum, threshold, n_pairs, n_datasets_contributing, n_datasets_total,
median_of_dataset_medians, ci_low, ci_high, near_empty, note.  ci_low and ci_high
hold the percentile bootstrap over the contributing dataset medians and stay empty
on a near_empty row, which carries its counts and is never interpreted.

near_match_dataset_level.csv columns: level (dataset or pooled), cell, criterion,
tolerance, stratum, threshold, data_id, n_pairs, value, ci_low, ci_high, near_empty
- one row per dataset behind every cell (value empty when that dataset has no matched
pair) plus the pooled row carrying that cell median of dataset medians and its
interval (data_id empty).  tolerance and threshold are written with %g so they read
as the declared labels.  The synthetic panel has no calibration suffix and enters nothing here.
Input: the class-wise scores unpacked by information_resolution/code/reproduce_panels.py unpack and the
aggregate file profile_match_dataset_summary.csv of the main run. Output: work/near_match_regime_map.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("SOFTMCC_WORK", RUN.parent / "work")).resolve()
OUT = WORK / "near_match_regime_map"
SCRIPT = "near_match_gaps.py"
GATE = "near_match_anchor"
EXPECTED_UNITS = 121               # 120 real panels and the synthetic one
AUC_CHECK_TOL = 1e-12              # rank formula against the double sum: the two routes sum
                                   # in a different order, so bit equality would be a defect
GAP_COLUMNS = ["cell", "criterion", "tolerance", "stratum", "threshold", "n_pairs",
               "n_datasets_contributing", "n_datasets_total", "median_of_dataset_medians",
               "ci_low", "ci_high", "near_empty", "note"]
DATASET_COLUMNS = ["level", "cell", "criterion", "tolerance", "stratum", "threshold", "data_id",
                   "n_pairs", "value", "ci_low", "ci_high", "near_empty"]


def need(ok, what, expected, measured):
    """Every assertion here names both the expected and the measured value."""
    assert ok, "%s expected %s measured %s" % (what, expected, measured)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, text):
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def atomic_json(path, obj):
    atomic_write(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


CFG = read_json(RUN / "config" / "analysis.json")
DATASETS, TOLS = CFG["datasets_ascending"], CFG["tolerances"]
STRATA, CRITERIA = CFG["strata"], CFG["criteria"]
MIN_DS = CFG["near_empty_min_contributing_datasets"]
T50, NT = CFG["threshold_index_050"], len(CFG["thresholds"])
UNITS_PER_DATASET = (EXPECTED_UNITS - 1) // len(DATASETS)
TOL_EPS = min(abs(x - y) for x in TOLS for y in TOLS if x != y) / 2.0   # float-comparison bar
need(UNITS_PER_DATASET * len(DATASETS) == EXPECTED_UNITS - 1, "real units",
     EXPECTED_UNITS - 1, UNITS_PER_DATASET * len(DATASETS))
need(abs(CFG["thresholds"][T50] - CFG["primary_cell"]["threshold"]) <= 1e-12, "primary threshold",
     CFG["primary_cell"]["threshold"], CFG["thresholds"][T50])
need(set(STRATA) == {"pooled", "same_family_diff_calibration", "diff_family"}, "strata",
     ["pooled", "same_family_diff_calibration", "diff_family"], STRATA)
AB = [name for name, rule in CFG["match_rule"].items() if rule == "hypot_a_b_le_tol"]
need(len(AB) == 1 and AB[0] in CRITERIA, "criteria matched on the (a, b) plane", 1, AB)
AB = AB[0]
SCALARS = tuple(name for name in CRITERIA if name != AB)
need(all(CFG["match_rule"][name] == "abs_diff_le_tol" for name in SCALARS)
     and set(SCALARS) == {"brier", "auc"}, "scalar criteria implemented here",
     ["brier", "auc"], list(SCALARS))


def match_tolerance(value):
    """Map a parsed float onto the config triple by distance; never == on a parsed float."""
    best = min(TOLS, key=lambda tol: abs(tol - value))
    need(abs(best - value) <= TOL_EPS, "tolerance %r against the config triple" % value, TOLS, value)
    return best


PRIMARY_TOL = match_tolerance(CFG["primary_tolerance"])


def record(state, gate, ok, measured, expected, tolerance):
    """Rewrite integrity_check.json atomically; records of other gates survive."""
    kept = [item for item in state["gates"] if item["gate"] != gate]
    kept.append({"gate": gate, "verdict": "pass" if ok else "fail", "measured": measured,
                 "expected": expected, "tolerance": tolerance, "timestamp_utc": utc_now(),
                 "written_by": SCRIPT})
    rank = CFG["gate_order"]
    state["gates"] = sorted(kept, key=lambda item: (
        rank.index(item["gate"]) if item["gate"] in rank else len(rank), item["gate"]))
    state["integrity_failed"] = any(item["verdict"] != "pass" for item in state["gates"])
    state["updated_utc"] = utc_now()
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "integrity_check.json", state)


def run_gate(state, name, function):
    """Record the gate, then stop on failure: nothing is repaired and nothing retried."""
    try:
        ok, measured, expected, tolerance = function()
    except (AssertionError, OSError, KeyError, ValueError) as error:
        ok, expected, tolerance = False, {}, None
        measured = {"error": "%s: %s" % (type(error).__name__, error)}
    record(state, name, ok, measured, expected, tolerance)
    if not ok:
        print("gate %s failed: %s" % (name, json.dumps(measured, sort_keys=True)[:400]))
        raise SystemExit(1)


def require(state, gates, what):
    """Gate precondition, in the form of the sibling script: no step runs behind a missing pass."""
    verdicts = {item["gate"]: item["verdict"] for item in state["gates"]}
    missing = [gate for gate in gates if verdicts.get(gate) != "pass"]
    if missing or state["integrity_failed"]:
        print("%s: gates without a pass record %s; integrity_failed=%s"
              % (what, ",".join(missing) or "none", state["integrity_failed"]))
        raise SystemExit(2)


def load_panels():
    """Per real panel: (a, b), the nine symmetric-cost risks at source prevalence, the strata.

    No Brier and no AUC value is touched here; the anchor check runs before either exists.
    """
    inp = WORK / CFG["stored_run"]
    bindings = {unit.name: {"path": "main/units/%s/attempt_001" % unit.name}
                for unit in (inp / "main/units").iterdir()}
    need(len(bindings) == EXPECTED_UNITS, "unit bindings", EXPECTED_UNITS, len(bindings))
    panels = []
    for unit_id, binding in sorted(bindings.items()):
        attempt = inp / binding["path"]
        meta = read_json(attempt / "metadata.json")
        if int(meta["data_id"]) == CFG["synthetic_data_id"]:
            continue                         # no calibration suffix: excluded from Cell D
        columns = [str(name) for name in meta["columns"]]
        bad = [name for name in columns if name.count(":") != 1]
        need(not bad, "column naming of %s" % unit_id, "model:calibration", bad[:3])
        pi = float(meta["source_prevalence"])
        with np.load(attempt / "population.npz", allow_pickle=False) as arrays:
            a, b = arrays["a"].astype(float), arrays["b"].astype(float)
            risk = pi * arrays["fnr"].astype(float) + (1.0 - pi) * arrays["fpr"].astype(float)
            class_pairs = int(arrays["p0"].shape[0]) * int(arrays["p1"].shape[0])
        m = len(columns)
        need(a.shape == (m,) and b.shape == (m,) and risk.shape == (m, NT),
             "array layout of %s" % unit_id, ((m,), (m, NT)), (a.shape, risk.shape))
        panels.append({"unit_id": unit_id, "path": attempt, "data_id": int(meta["data_id"]),
                       "model": np.array([name.split(":")[0] for name in columns]), "a": a, "b": b,
                       "risk": risk, "pi": pi, "m": m, "class_pairs": class_pairs})
    need(len(panels) == EXPECTED_UNITS - 1, "real panels", EXPECTED_UNITS - 1, len(panels))
    for data_id in DATASETS:
        splits = sum(1 for panel in panels if panel["data_id"] == data_id)
        need(splits == UNITS_PER_DATASET, "splits of dataset %s" % data_id, UNITS_PER_DATASET,
             splits)
    return panels


def build_bank(panels, criteria):
    """Unordered column pairs of each split, pooled per dataset over its ten splits."""
    bank = {data_id: {"dist": {name: [] for name in criteria}, "gap": [], "same": []}
            for data_id in DATASETS}
    for panel in panels:
        i, j = np.triu_indices(panel["m"], 1)
        slot = bank[panel["data_id"]]
        da, db = panel["a"][i] - panel["a"][j], panel["b"][i] - panel["b"][j]
        for name in criteria:
            slot["dist"][name].append(
                np.array([math.hypot(float(u), float(v)) for u, v in zip(da, db)], dtype=float)
                if name == AB else np.abs(panel[name][i] - panel[name][j]))
        slot["gap"].append(np.abs(panel["risk"][i] - panel["risk"][j]))
        slot["same"].append(panel["model"][i] == panel["model"][j])
    for data_id, slot in bank.items():
        slot["dist"] = {name: np.concatenate(parts) for name, parts in slot["dist"].items()}
        slot["gap"] = np.concatenate(slot["gap"], axis=0)
        slot["same"] = np.concatenate(slot["same"])
        sizes = [int(value.size) for value in slot["dist"].values()] + [int(slot["same"].size)]
        need(set(sizes) == {int(slot["gap"].shape[0])}, "pair alignment of dataset %s" % data_id,
             int(slot["gap"].shape[0]), sizes)
    return bank


def auc_rank(scores1, w1, scores0, w0):
    """Tie-aware weighted rank formula; ties take half credit by exact float64 equality."""
    order = np.argsort(scores0, kind="stable")
    cumulative = np.concatenate(([0.0], np.cumsum(w0[order])))
    low = np.searchsorted(scores0[order], scores1, side="left")
    high = np.searchsorted(scores0[order], scores1, side="right")
    return float(np.dot(w1, cumulative[low] + 0.5 * (cumulative[high] - cumulative[low])))


def add_scores(panels):
    """Brier and weighted AUC per column; reached only after the anchor check passes.

    The rank formula is verified against the direct weighted double sum on the smallest
    real panel at AUC_CHECK_TOL; the two routes sum in a different order, so demanding
    bit equality would be an assertion a correct implementation cannot satisfy.
    """
    smallest, check = min(panels, key=lambda item: (item["class_pairs"], item["unit_id"])), {}
    for panel in panels:
        with np.load(panel["path"] / "population.npz", allow_pickle=False) as arrays:
            p0, p1 = arrays["p0"].astype(float), arrays["p1"].astype(float)
            w0, w1 = arrays["w0"].astype(float), arrays["w1"].astype(float)
        need(p0.shape[1] == panel["m"] and p1.shape[1] == panel["m"],
             "score columns of %s" % panel["unit_id"], panel["m"], (p0.shape[1], p1.shape[1]))
        need(abs(float(w0.sum()) - 1.0) <= 1e-12 and abs(float(w1.sum()) - 1.0) <= 1e-12,
             "class weight sums of %s" % panel["unit_id"], (1.0, 1.0),
             (float(w0.sum()), float(w1.sum())))
        panel["brier"] = panel["pi"] * (w1 @ (1.0 - p1) ** 2) + (1.0 - panel["pi"]) * (w0 @ p0 ** 2)
        panel["auc"] = np.array([auc_rank(p1[:, k], w1, p0[:, k], w0) for k in range(panel["m"])])
        if panel is smallest:
            worst = 0.0
            for k in range(panel["m"]):
                x, y = p1[:, k], p0[:, k]
                hit = (x[:, None] > y[None, :]).astype(float) + 0.5 * (x[:, None] == y[None, :])
                worst = max(worst, abs(float(w1 @ hit @ w0) - float(panel["auc"][k])))
            need(worst <= AUC_CHECK_TOL, "weighted AUC on %s" % panel["unit_id"],
                 "rank and double sum agreeing within %g" % AUC_CHECK_TOL, worst)
            check = {"panel": panel["unit_id"], "columns": panel["m"], "tolerance": AUC_CHECK_TOL,
                     "class_pairs": panel["class_pairs"], "worst_absolute_difference": worst}
    return check


def boot_median_ci(values):
    """Published bootstrap_median: fresh generator, integers(0, n, size=(2000, n)), medians."""
    boot = CFG["bootstrap"]
    rng = np.random.default_rng(boot["seed"])
    index = rng.integers(0, values.size, size=(boot["near_match_replicates"], values.size))
    low, high = np.quantile(np.median(values[index], axis=1), boot["quantiles"])
    return float(low), float(high)


def cell(bank, criterion, tol, stratum, ti):
    """One reported cell: dataset medians, counts, the pooled median and its interval."""
    need(stratum in STRATA, "stratum name", STRATA, stratum)
    medians, counts = [], []
    for data_id in DATASETS:                 # ascending data_id, as the bootstrap requires
        slot, same = bank[data_id], bank[data_id]["same"]
        within = (np.ones(same.shape, dtype=bool) if stratum == "pooled" else
                  same if stratum == "same_family_diff_calibration" else np.logical_not(same))
        gaps = slot["gap"][(slot["dist"][criterion] <= tol) & within, ti]   # inclusive matching
        counts.append(int(gaps.size))
        medians.append(float(np.median(gaps)) if gaps.size else float("nan"))
    values = np.array(medians, dtype=float)
    finite = values[np.isfinite(values)]     # datasets without a matched pair drop out
    empty = sum(counts) == 0 or finite.size < MIN_DS
    low, high = (float("nan"), float("nan")) if empty else boot_median_ci(finite)
    return {"n_pairs": int(sum(counts)), "n_contributing": int(finite.size), "counts": counts,
            "medians": medians, "value": float(np.median(finite)) if finite.size else float("nan"),
            "ci_low": low, "ci_high": high, "near_empty": int(empty)}


def gate_near_match_anchor(panels):
    """Anchor check: the (a, b) results of the main run, before any Brier or AUC.

    Euclidean math.hypot matching on the stored a, b; the gap is the absolute difference of
    the source-prevalence-weighted symmetric risk at t = 0.5; pairs pooled per dataset over
    its ten splits; all 36 dataset-by-tolerance cells of the anchor CSV must agree.
    """
    anchor, path = CFG["anchor_replay"], WORK / CFG["anchor_csv_path"]
    frame = pd.read_csv(path)
    need(len(frame) == anchor["cells"], "anchor rows", anchor["cells"], len(frame))
    frame["tol"] = [match_tolerance(float(value)) for value in frame["tolerance"]]
    seen = sorted(set(int(value) for value in frame["data_id"]))
    need(seen == sorted(DATASETS), "anchor datasets", sorted(DATASETS), seen)
    bank = build_bank(panels, (AB,))
    worst_count, worst_median, finiteness, totals, pooled = 0, 0.0, 0, {}, {}
    for tol in TOLS:
        got = cell(bank, AB, tol, "pooled", T50)
        totals[tol], pooled[tol] = got["n_pairs"], got["value"]
        for data_id, count, median in zip(DATASETS, got["counts"], got["medians"]):
            rows = frame[(frame["data_id"] == data_id) & (frame["tol"] == tol)]  # mapped, not parsed
            need(len(rows) == 1, "anchor rows for dataset %s at tolerance %g" % (data_id, tol),
                 1, len(rows))
            want = float(rows["median_absolute_error_difference"].iloc[0])
            worst_count = max(worst_count, abs(count - int(rows["matched_pair_count"].iloc[0])))
            if np.isfinite(median) and np.isfinite(want):
                worst_median = max(worst_median, abs(median - want))
            else:
                finiteness += int(np.isfinite(median) != np.isfinite(want))
    want_totals = {match_tolerance(float(key)): int(value)
                   for key, value in anchor["pair_totals"].items()}
    csv_totals = {tol: int(frame.loc[frame["tol"] == tol, "matched_pair_count"].sum())
                  for tol in TOLS}
    need(csv_totals == want_totals, "anchor CSV pair totals", want_totals, csv_totals)
    want_pooled, got_pooled = float(anchor["median_of_dataset_medians_0.005"]), pooled[PRIMARY_TOL]
    measured = {"anchor_csv_sha256": digest(path), "rows": len(frame),
                "worst_pair_count_difference": worst_count, "worst_median_difference": worst_median,
                "median_finiteness_mismatches": finiteness,
                "pair_totals": {"%g" % tol: totals[tol] for tol in TOLS},
                "median_of_dataset_medians_primary": got_pooled if np.isfinite(got_pooled) else None}
    expected = {"anchor_csv_sha256": CFG["input_sha256"]["anchor_csv"], "rows": anchor["cells"],
                "worst_pair_count_difference": 0, "worst_median_difference": 0.0,
                "median_finiteness_mismatches": 0,
                "pair_totals": {"%g" % tol: want_totals[tol] for tol in TOLS},
                "median_of_dataset_medians_primary": want_pooled}
    ok = (measured["anchor_csv_sha256"] == expected["anchor_csv_sha256"] and worst_count == 0
          and finiteness == 0 and worst_median <= anchor["median_tolerance"]
          and totals == want_totals and np.isfinite(got_pooled)
          and abs(got_pooled - want_pooled) <= anchor["median_tolerance"])
    return ok, measured, expected, anchor["median_tolerance"]


def build_cell_d(panels):
    """Cell D at the primary cell, then the nine-threshold sensitivity for the supplement."""
    bank = build_bank(panels, CRITERIA)
    rows, dataset_rows, primary = [], [], {}
    for criterion in CRITERIA:
        for tol in TOLS:
            for stratum in STRATA:
                for ti in range(NT):
                    got = cell(bank, criterion, tol, stratum, ti)
                    coord = {"cell": "D" if ti == T50 else "D_sensitivity", "criterion": criterion,
                             "tolerance": "%g" % tol, "stratum": stratum,
                             "threshold": "%g" % CFG["thresholds"][ti]}
                    rows.append(dict(coord, n_pairs=got["n_pairs"], n_datasets_total=len(DATASETS),
                                     n_datasets_contributing=got["n_contributing"],
                                     median_of_dataset_medians=got["value"], ci_low=got["ci_low"],
                                     ci_high=got["ci_high"], near_empty=got["near_empty"],
                                     note="near_empty_not_interpreted" if got["near_empty"] else ""))
                    dataset_rows += [dict(coord, level="dataset", data_id=int(data_id), n_pairs=n,
                                          value=value, ci_low=float("nan"), ci_high=float("nan"),
                                          near_empty=got["near_empty"])
                                     for data_id, value, n in zip(DATASETS, got["medians"],
                                                                  got["counts"])]
                    dataset_rows.append(dict(coord, level="pooled", data_id=float("nan"),
                                             n_pairs=got["n_pairs"], value=got["value"],
                                             ci_low=got["ci_low"], ci_high=got["ci_high"],
                                             near_empty=got["near_empty"]))
                    if ti == T50:
                        primary[(criterion, tol, stratum)] = got
    wanted = len(CRITERIA) * len(TOLS) * len(STRATA) * NT
    need(len(rows) == wanted, "Cell D rows", wanted, len(rows))
    need(len(dataset_rows) == wanted * (len(DATASETS) + 1), "dataset-level rows",
         wanted * (len(DATASETS) + 1), len(dataset_rows))
    return rows, dataset_rows, primary


def reading_rules(primary):
    """Rules fixed before the run: M_k against M_ab at the three tolerances. R1 non-smaller, R2 smaller, R3 inconclusive."""
    verdicts = {}
    for criterion in SCALARS:
        direction = []
        for tol in TOLS:
            k, ab = primary[(criterion, tol, "pooled")], primary[(AB, tol, "pooled")]
            usable = not (k["near_empty"] or ab["near_empty"])
            direction.append(("ge" if k["value"] >= ab["value"] else "lt") if usable else "unusable")
            print("reading_rule criterion=%s stratum=pooled tolerance=%g M_k=%.17g M_ab=%.17g "
                  "datasets=%d/%d comparison=%s"
                  % (criterion, tol, k["value"], ab["value"], k["n_contributing"],
                     ab["n_contributing"], direction[-1]))
        kd, abd = primary[(criterion, PRIMARY_TOL, "diff_family")], primary[(AB, PRIMARY_TOL,
                                                                             "diff_family")]
        blocked = bool(kd["near_empty"] or abd["near_empty"])
        print("reading_rule criterion=%s stratum=diff_family tolerance=%g M_k=%.17g M_ab=%.17g "
              "datasets=%d/%d near_empty=%d"
              % (criterion, PRIMARY_TOL, kd["value"], abd["value"], kd["n_contributing"],
                 abd["n_contributing"], int(blocked)))
        if "unusable" in direction:
            verdict, reason = "R3", "near_empty_pooled_cell"
        elif not all(item == direction[0] for item in direction):
            verdict, reason = "R3", "direction_changes_across_tolerances"
        elif blocked:
            verdict, reason = "R3", "diff_family_near_empty_at_primary_tolerance"
        else:
            base = "R1" if direction[0] == "ge" else "R2"
            flip = (kd["value"] < abd["value"]) if base == "R1" else (kd["value"] >= abd["value"])
            verdict, reason = ("R3", "reversed_in_diff_family") if flip else (base, "")
        print("reading_rule criterion=%s verdict=%s reason=%s" % (criterion, verdict,
                                                                  reason or "none"))
        verdicts[criterion] = verdict
    return verdicts


def write_manifest(names):
    """Stamp only the files written here; entries of the sibling script survive."""
    path = OUT / "manifest.json"
    entries = read_json(path) if path.exists() else {}
    stamp = utc_now()
    for name in names:
        entries[name] = {"sha256": digest(OUT / name), "written_by": SCRIPT, "written_utc": stamp}
    atomic_json(path, entries)


def main():
    parser = argparse.ArgumentParser(description="Near-match gaps: anchor check, then all cells.")
    parser.add_argument("--gates-only", action="store_true", help="run the anchor check and stop")
    args = parser.parse_args()
    path = OUT / "integrity_check.json"
    state = read_json(path) if path.exists() else {"change_id": CFG["change_id"],
                                                   "run_id": CFG["run_id"]}
    state.setdefault("gates", [])
    state.setdefault("integrity_failed", False)
    panels = load_panels()
    run_gate(state, GATE, lambda: gate_near_match_anchor(panels))
    written, counts, verdicts = ["integrity_check.json"], {}, {}
    if not args.gates_only:
        require(state, [GATE], "no cell computed")
        print(json.dumps({"auc_rank_check": add_scores(panels)}, sort_keys=True))
        rows, dataset_rows, primary = build_cell_d(panels)
        for name, table, columns in (("near_match_gaps.csv", rows, GAP_COLUMNS),
                                     ("near_match_dataset_level.csv", dataset_rows,
                                      DATASET_COLUMNS)):
            frame = pd.DataFrame(table, columns=columns)
            frame.to_csv(OUT / name, index=False, float_format="%.17g", lineterminator="\n")
            counts[name] = len(frame)
            written.append(name)
        verdicts = reading_rules(primary)
    write_manifest(written)
    print(json.dumps({"gates_only": bool(args.gates_only), "rows": counts, "files": written,
                      "reading_rule_verdicts": verdicts,
                      "gates": [item["gate"] + ":" + item["verdict"] for item in state["gates"]]}))


if __name__ == "__main__":
    main()
