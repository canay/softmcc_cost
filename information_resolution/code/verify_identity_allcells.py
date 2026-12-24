"""Identity of the direct threshold-rate band and the intersected band, in all cells (Supplementary Section S3).

Reads the arrays of the information-resolution run (work/information_resolution, made by reproduce_panels.py) and checks
that the clipped direct band lies inside the confidence-adjusted mean interval at every end point.
No sampling, no new estimator. Writes work/identity_allcells.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("SOFTMCC_WORK", HERE.parents[1] / "work")).resolve()
RUN_ROOT = WORK / "identity_allcells"
PRED = WORK / "information_resolution"
UNIT_ROOT = PRED / "main/units"
DESIGN = PRED / "configs/design.json"
DESIGN_SHA256 = ("b491270148c231f7e3e2ab099a12e40b"
                 "ee49a3dd7b195d470f8843d127766bb8")

EXPECTED_COMPARISONS = 76968000
EXPECTED_REAL = 76824000
EXPECTED_SYNTHETIC = 144000
EXPECTED_UNITS = 121
SYNTHETIC_UNIT = "synthetic"
NEG_UNITS = 3
NEG_FACTOR = 0.01
REPORT_TOL = 1e-12
PRIMARY_N = 3200
PRIMARY_T = 0.5
COORD_LIMIT = 20
LF = chr(10)
ENDPOINT = ("fn_lower", "fn_upper", "fp_lower", "fp_upper")
KLASS = ("FN", "FN", "FP", "FP")
RESULT_FILES = ("identity_allcells.json", "criteria_verdict.json",
                "RESULTS.md")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_text(name, text):
    target = (RUN_ROOT / name).resolve()
    if RUN_ROOT not in target.parents:
        raise RuntimeError("refusing to write outside the run root")
    with open(target, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def write_json(name, payload):
    write_text(name, json.dumps(payload, indent=2, sort_keys=True) + LF)


def mean_box(a, b, e1, e0, t):
    """Runner lines 208-213 applied to the clipped mean intervals (272-273)."""
    a_low = np.maximum(0.0, a - e1)
    a_high = np.minimum(1.0, a + e1)
    b_low = np.maximum(0.0, b - e0)
    b_high = np.minimum(1.0, b + e0)
    return (np.maximum(0.0, 1.0 - a_high[..., None] / t),
            np.minimum(1.0, (1.0 - a_low[..., None]) / (1.0 - t)),
            np.maximum(0.0, (b_low[..., None] - t) / (1.0 - t)),
            np.minimum(1.0, b_high[..., None] / t))


def tail_band(fnr, fpr, e1, e0):
    """Runner lines 274-277, the clipped DKW band before intersection."""
    return (np.maximum(0.0, fnr - e1), np.minimum(1.0, fnr + e1),
            np.maximum(0.0, fpr - e0), np.minimum(1.0, fpr + e0))


def blank():
    return {"comparisons": 0, "binding_cells": 0, "ties_clipped": 0,
            "ties_interior": 0, "above_report_tol": 0,
            "binding_primary_cell": 0, "max_excess": None,
            "extreme": None, "binding_coords": []}


def merge(total, part):
    for key in ("comparisons", "binding_cells", "ties_clipped",
                "ties_interior", "above_report_tol", "binding_primary_cell"):
        total[key] += part[key]
    if part["max_excess"] is not None:
        if total["max_excess"] is None or part["max_excess"] > total["max_excess"]:
            total["max_excess"] = part["max_excess"]
            total["extreme"] = part["extreme"]
    room = COORD_LIMIT - len(total["binding_coords"])
    if room > 0:
        total["binding_coords"].extend(part["binding_coords"][:room])


def scan_unit(unit, npz_path, meta, thresholds, factor=1.0):
    with np.load(npz_path, allow_pickle=False) as arr:
        a = arr["a"]
        b = arr["b"]
        fnr = arr["fnr"]
        fpr = arr["fpr"]
        eps = arr["epsilon"]
    sizes = list(meta["sample_sizes"])
    cols = list(meta["columns"])
    reps = int(meta["replicates"])
    nt = len(thresholds)
    shape = (len(sizes), reps, len(cols))
    if a.shape != shape or b.shape != shape:
        raise ValueError("mean array shape disagrees with metadata: " + unit)
    if fnr.shape != shape + (nt,) or fpr.shape != shape + (nt,):
        raise ValueError("rate array shape disagrees with metadata: " + unit)
    if eps.shape != (len(sizes), 2):
        raise ValueError("epsilon shape disagrees with metadata: " + unit)
    out = blank()
    for k, n in enumerate(sizes):
        e0 = float(eps[k, 0])
        e1 = float(eps[k, 1])
        box = mean_box(a[k], b[k], e1 * factor, e0 * factor, thresholds)
        band = tail_band(fnr[k], fpr[k], e1, e0)
        excess = (box[0] - band[0], band[1] - box[1],
                  box[2] - band[2], band[3] - box[3])
        for i, diff in enumerate(excess):
            out["comparisons"] += int(diff.size)
            out["binding_cells"] += int(np.count_nonzero(diff > 0.0))
            out["above_report_tol"] += int(np.count_nonzero(diff > REPORT_TOL))
            tied = box[i][diff == 0.0]
            out["ties_clipped"] += int(np.count_nonzero(
                (tied == 0.0) | (tied == 1.0)))
            out["ties_interior"] += int(np.count_nonzero(
                (tied > 0.0) & (tied < 1.0)))
            flat = int(np.argmax(diff))
            top = float(diff.flat[flat])
            if out["max_excess"] is None or top > out["max_excess"]:
                r, c, x = np.unravel_index(flat, diff.shape)
                out["max_excess"] = top
                out["extreme"] = {"unit": unit, "sample_size": int(n),
                                  "replicate": int(r), "column": cols[int(c)],
                                  "threshold": float(thresholds[int(x)]),
                                  "class": KLASS[i], "endpoint": ENDPOINT[i],
                                  "excess": top}
            if out["binding_cells"] and len(out["binding_coords"]) < COORD_LIMIT:
                for r, c, x in np.argwhere(diff > 0.0)[:COORD_LIMIT]:
                    if len(out["binding_coords"]) >= COORD_LIMIT:
                        break
                    out["binding_coords"].append(
                        {"unit": unit, "sample_size": int(n),
                         "replicate": int(r), "column": cols[int(c)],
                         "threshold": float(thresholds[int(x)]),
                         "class": KLASS[i], "endpoint": ENDPOINT[i],
                         "excess": float(diff[r, c, x])})
            if int(n) == PRIMARY_N:
                for x in range(nt):
                    if float(thresholds[x]) == PRIMARY_T:
                        out["binding_primary_cell"] += int(
                            np.count_nonzero(diff[:, :, x] > 0.0))
    return out


def check_inputs(unit_dir):
    problems = []
    completed_path = unit_dir / "completed.json"
    if not completed_path.is_file():
        return None, ["missing completed.json"]
    completed = read_json(completed_path)
    if completed.get("status") != "completed" or completed.get("exit_code") != 0:
        problems.append("attempt not recorded as completed")
    digests = completed.get("outputs", {})
    for name in ("metadata.json", "sample_estimates.npz"):
        want = digests.get(name)
        path = unit_dir / name
        if want is None:
            problems.append("no digest recorded for " + name)
        elif not path.is_file():
            problems.append("missing input " + name)
        else:
            got = sha256_of(path)
            if got != want:
                problems.append("sha256 mismatch " + name + ": " + got +
                                " expected " + want)
    return completed, problems


def results_markdown(report):
    line = []
    line.append("# Identity verification, all saved cells")
    line.append("")
    line.append("Status: " + report["status"])
    line.append("")
    line.append("- units verified: " + str(report["units_verified"]))
    line.append("- endpoint comparisons: " + str(report["endpoint_comparisons"]))
    line.append("- class cells: " + str(report["class_cells"]))
    line.append("- max excess: " + repr(report["max_excess"]))
    line.append("- binding cells (excess > 0): " + str(report["binding_cells"]))
    line.append("- binding cells above 1e-12 (reporting only): " +
                str(report["above_report_tol"]))
    line.append("- binding cells at the primary cell (n=3200, t=0.5): " +
                str(report["binding_primary_cell"]))
    line.append("- exact ties at a clipped value: " + str(report["ties_clipped"]))
    line.append("- exact interior ties: " + str(report["ties_interior"]))
    line.append("- extreme cell: " + json.dumps(report["extreme_cell"],
                                                sort_keys=True))
    line.append("")
    line.append("## Invariants")
    for key in ("anchor", "positive_control", "negative_control"):
        line.append("- " + key + ": " + json.dumps(report["invariants"][key],
                                                   sort_keys=True))
    line.append("")
    line.append("The negative control is reported separately and does not")
    line.append("enter the verdict on the real arrays.")
    line.append("")
    line.append("## Notes")
    for note in report["notes"]:
        line.append("- " + note)
    return LF.join(line) + LF


def finish(report, verdict, code):
    report["status"] = verdict["verdict"] if verdict else report["status"]
    write_json("identity_allcells.json", report)
    if verdict is not None:
        write_json("criteria_verdict.json", verdict)
    write_text("RESULTS.md", results_markdown(report))
    return code


def main():
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    existing = [name for name in RESULT_FILES if (RUN_ROOT / name).exists()]
    if existing:
        sys.stderr.write("run root already holds result files: " +
                         ", ".join(existing) + LF)
        return 2
    report = {"check": "identity verification, all saved cells",
              "run_root": RUN_ROOT.name, "predecessor": PRED.name,
              "status": "integrity_failed", "units_verified": 0,
              "endpoint_comparisons": 0, "class_cells": 0,
              "max_excess": None, "binding_cells": 0, "above_report_tol": 0,
              "binding_primary_cell": 0, "ties_clipped": 0,
              "ties_interior": 0, "extreme_cell": None, "per_unit": [],
              "binding_coordinates": [], "integrity": {"problems": []},
              "invariants": {"anchor": {}, "positive_control": {},
                             "negative_control": {}},
              "notes": ["read-only re-derivation; no sampling, no reseeding",
                        "identity is scoped to this estimator: same resample, "
                        "same epsilon for box and band, t strictly in (0,1)"]}

    problems = report["integrity"]["problems"]
    if not DESIGN.is_file():
        problems.append("missing configs/design.json")
    else:
        got = sha256_of(DESIGN)
        report["integrity"]["design_sha256"] = got
        if got != DESIGN_SHA256:
            problems.append("sha256 mismatch design.json: " + got)
    if problems:
        return finish(report, {"verdict": "integrity_failed",
                               "problems": problems}, 2)

    design = read_json(DESIGN)
    thresholds = np.asarray(design["thresholds"], dtype=float)
    if not (thresholds > 0.0).all() or not (thresholds < 1.0).all():
        problems.append("threshold grid is not strictly inside (0,1)")
    units = sorted(p.name for p in UNIT_ROOT.iterdir() if p.is_dir())
    report["integrity"]["units_found"] = len(units)
    verified = {}
    for unit in units:
        unit_dir = UNIT_ROOT / unit / "attempt_001"
        completed, unit_problems = check_inputs(unit_dir)
        if unit_problems:
            problems.extend(unit + ": " + text for text in unit_problems)
            continue
        meta = read_json(unit_dir / "metadata.json")
        if list(meta["thresholds"]) != list(design["thresholds"]):
            problems.append(unit + ": threshold grid disagrees with design")
            continue
        if list(meta["sample_sizes"]) != list(design["sample_sizes"]):
            problems.append(unit + ": sample sizes disagree with design")
            continue
        verified[unit] = (unit_dir / "sample_estimates.npz", meta)
    if problems:
        return finish(report, {"verdict": "integrity_failed",
                               "problems": problems}, 2)

    total = blank()
    real_cmp = 0
    synth_cmp = 0
    for unit in sorted(verified):
        npz_path, meta = verified[unit]
        try:
            part = scan_unit(unit, npz_path, meta, thresholds)
        except ValueError as error:
            problems.append(str(error))
            return finish(report, {"verdict": "integrity_failed",
                                   "problems": problems}, 2)
        merge(total, part)
        if unit == SYNTHETIC_UNIT:
            synth_cmp += part["comparisons"]
        else:
            real_cmp += part["comparisons"]
        report["per_unit"].append(
            {"unit": unit, "columns": len(meta["columns"]),
             "comparisons": part["comparisons"],
             "max_excess": part["max_excess"],
             "binding_cells": part["binding_cells"],
             "ties_clipped": part["ties_clipped"],
             "ties_interior": part["ties_interior"]})

    report["units_verified"] = len(verified)
    report["endpoint_comparisons"] = total["comparisons"]
    report["class_cells"] = total["comparisons"] // 2
    report["max_excess"] = total["max_excess"]
    report["binding_cells"] = total["binding_cells"]
    report["above_report_tol"] = total["above_report_tol"]
    report["binding_primary_cell"] = total["binding_primary_cell"]
    report["ties_clipped"] = total["ties_clipped"]
    report["ties_interior"] = total["ties_interior"]
    report["extreme_cell"] = total["extreme"]
    report["binding_coordinates"] = total["binding_coords"]

    anchor_ok = (total["comparisons"] == EXPECTED_COMPARISONS and
                 real_cmp == EXPECTED_REAL and
                 synth_cmp == EXPECTED_SYNTHETIC and
                 len(verified) == EXPECTED_UNITS)
    report["invariants"]["anchor"] = {
        "expected_total": EXPECTED_COMPARISONS, "observed_total":
        total["comparisons"], "expected_real": EXPECTED_REAL,
        "observed_real": real_cmp, "expected_synthetic": EXPECTED_SYNTHETIC,
        "observed_synthetic": synth_cmp, "expected_units": EXPECTED_UNITS,
        "observed_units": len(verified), "passed": bool(anchor_ok)}

    pos_ok = total["ties_clipped"] > 0
    report["invariants"]["positive_control"] = {
        "clipped_tie_count": total["ties_clipped"],
        "requirement": "clipped exact ties must exceed zero",
        "passed": bool(pos_ok)}

    neg = blank()
    neg_units = sorted(verified)[:NEG_UNITS]
    for unit in neg_units:
        npz_path, meta = verified[unit]
        merge(neg, scan_unit(unit, npz_path, meta, thresholds, NEG_FACTOR))
    neg_ok = neg["binding_cells"] > 0
    report["invariants"]["negative_control"] = {
        "units": neg_units, "mean_epsilon_factor": NEG_FACTOR,
        "band_epsilon_factor": 1.0, "comparisons": neg["comparisons"],
        "binding_cells": neg["binding_cells"], "max_excess": neg["max_excess"],
        "extreme": neg["extreme"], "in_memory_only": True,
        "enters_verdict": False,
        "requirement": "binding cells must be detected", "passed": bool(neg_ok)}

    if not (anchor_ok and pos_ok and neg_ok):
        report["status"] = "TOOL_FAULT"
        write_json("identity_allcells.json", report)
        write_text("RESULTS.md", results_markdown(report))
        sys.stderr.write("TOOL_FAULT: invariant failed; no verdict written" + LF)
        return 2

    passed = (total["max_excess"] is not None and
              total["max_excess"] <= 0.0 and
              total["binding_cells"] == 0 and
              total["ties_interior"] == 0)
    verdict = {"check": report["check"], "tolerance": 0.0,
               "secondary_tolerance_reporting_only": REPORT_TOL,
               "max_excess": total["max_excess"],
               "binding_cells": total["binding_cells"],
               "ties_clipped": total["ties_clipped"],
               "ties_interior": total["ties_interior"],
               "endpoint_comparisons": total["comparisons"],
               "class_cells": total["comparisons"] // 2,
               "units_verified": len(verified),
               "extreme_cell": total["extreme"],
               "unverified_units": [],
               "verdict": "PASS" if passed else "FAIL"}
    if not passed:
        verdict["binding_coordinates"] = total["binding_coords"]
        verdict["binding_cells_at_primary_cell"] = total["binding_primary_cell"]
    return finish(report, verdict, 0 if passed else 2)


if __name__ == "__main__":
    sys.exit(main())
