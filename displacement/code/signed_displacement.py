"""Signed displacement of the supremum locations from the evaluation-block prevalence (Supplementary Section S8, Table S10).

Reads the saved locations of the main run (work/main_run/run/aggregate/forecasts.csv, unpacked from
results/canonical_results_20260826.tar.gz). No fit, no optimizer, no test. Rows are pooled within dataset and treatment
before the median is taken; the 12 dataset medians are resampled 2,000 times with a fresh generator for each treatment.

This is a short form of the program used on 28 September 2026. The estimator and the output format are the same; the
surrounding run control (admission file, heartbeat, locks, checkpoints) is left out. With the recorded NumPy version it
writes the same 15 files, whose SHA-256 values are in ../results/recorded_outputs_sha256.csv.
Output: work/displacement.
"""
import collections
import csv
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("SOFTMCC_WORK", HERE.parent / "work")).resolve()
SOURCE = WORK / "main_run/run/aggregate/forecasts.csv"
OUT = WORK / "displacement"
CFG = json.loads((HERE / "config/analysis.json").read_text(encoding="utf-8"))
SOURCE_SHA256 = "ef0199604973e784fc208b0df9c62a54d6a9645f8319d432d90b7b055aea75ba"
STATUS = {"interior_unique": 2113, "boundary_supremum": CFG["included_boundary_limits"], "constant_perfect_profile": CFG["nonunique_exclusions"]}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA256, "forecasts.csv is not the file of the main run"
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    assert len(rows) == CFG["expected_rows"] and collections.Counter(r["q_star_status"] for r in rows) == STATUS
    dataset_ids = sorted({int(r["data_id"]) for r in rows})
    assert dataset_ids == CFG["dataset_ids"]
    OUT.mkdir(parents=True, exist_ok=True)
    groups, boundary_counts, records = collections.defaultdict(list), collections.Counter(), []
    for row in rows:
        prevalence, status = float(row["pi_eval"]), row["q_star_status"]
        included = status != "constant_perfect_profile"
        if included:
            location = float(row["q_star"])
            assert (0 < location < 1) if status == "interior_unique" else (location in (0.0, 1.0))
            displacement = location - prevalence
            groups[(int(row["data_id"]), row["calibration"])].append(displacement)
            if status == "boundary_supremum":
                boundary_counts[(int(row["data_id"]), row["calibration"])] += 1
        else:
            assert not row["q_star"].strip()
            location = displacement = ""
        records.append({"unit_id": row["unit_id"], "data_id": int(row["data_id"]), "dataset": row["dataset"], "seed": int(row["seed"]),
                        "model": row["model"], "calibration": row["calibration"], "q_star_status": status, "pi_eval": prevalence,
                        "q_star_or_limiting_location": location, "signed_displacement": displacement, "included": included,
                        "exclusion_reason": "" if included else "constant profile has no unique optimizing location"})
    write_csv(OUT / "row_displacements.csv", records)
    names = {int(r["data_id"]): r["dataset"] for r in rows}
    all_medians, summaries = [], []
    for treatment in CFG["treatments"]:
        medians = []
        for dataset_id in dataset_ids:
            values = groups[(dataset_id, treatment)]
            medians.append({"data_id": dataset_id, "dataset": names[dataset_id], "calibration": treatment, "n_eligible_forecasts": len(values),
                            "n_boundary_included": boundary_counts[(dataset_id, treatment)], "median_displacement": statistics.median(values)})
        values = np.asarray([r["median_displacement"] for r in medians], dtype=np.float64)
        indices = np.random.default_rng(CFG["analysis_seed"]).integers(0, 12, size=(CFG["bootstrap_replicates"], 12))
        bootstrap = np.median(values[indices], axis=1)
        quantiles = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
        interval = np.quantile(bootstrap, CFG["percentiles"], method="linear")
        summary = {"calibration": treatment, "n_datasets": 12, "n_eligible_forecasts": sum(r["n_eligible_forecasts"] for r in medians),
                   "n_boundary_included": sum(r["n_boundary_included"] for r in medians), "q25": float(quantiles[0]), "median": float(quantiles[1]),
                   "q75": float(quantiles[2]), "ci_low": float(interval[0]), "ci_high": float(interval[1])}
        assert all(math.isfinite(summary[k]) for k in ("q25", "median", "q75", "ci_low", "ci_high"))
        np.save(OUT / (treatment + "_resample_indices.npy"), indices, allow_pickle=False)
        np.save(OUT / (treatment + "_bootstrap_medians.npy"), bootstrap, allow_pickle=False)
        write_csv(OUT / (treatment + "_dataset_medians.csv"), medians)
        (OUT / (treatment + "_summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        all_medians += medians
        summaries.append(summary)
    write_csv(OUT / "dataset_medians.csv", all_medians)
    write_csv(OUT / "treatment_summary.csv", summaries)
    same = 0
    recorded = list(csv.DictReader((HERE / "results/recorded_outputs_sha256.csv").open(encoding="utf-8", newline="")))
    for item in recorded:
        equal = hashlib.sha256((OUT / item["file"]).read_bytes()).hexdigest() == item["sha256"]
        same += equal
        if not equal:
            print("other bytes than recorded:", item["file"])
    print("%d of %d output files have the recorded SHA-256" % (same, len(recorded)))
    for s in summaries:
        print("%-9s rows %d, limits %d, median %.4f [%.4f, %.4f], interval [%.4f, %.4f]" % (
            s["calibration"], s["n_eligible_forecasts"], s["n_boundary_included"], s["median"], s["q25"], s["q75"], s["ci_low"], s["ci_high"]))


if __name__ == "__main__":
    main()
