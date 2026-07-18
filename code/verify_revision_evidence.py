"""Verify the packaged Study-B split correction and composite evidence line."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[1]
DATASET_LABELS = {
    "breast_cancer(37%)", "synth(5%)", "synth(1%)", "creditcard(1%)",
    "creditcard(0.5%)", "iotid20(6.4%)", "creditcard(2%)", "synth(10%)",
    "synth(2%)",
}
METRICS = {
    "csSoftMCC", "piMCC", "SoftMCC", "MCC_05", "F1_05", "AUROC",
    "AUPRC", "Brier_neg",
}
REUSED = ("cost_A_selection.csv", "cost_sweep.csv", "cost_curve.csv")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--revision-dir",
        default="results/revision_20260717-081000",
        help="Package-relative directory containing the corrected composite result line.",
    )
    parser.add_argument(
        "--baseline-dir",
        default="results/logged_20260622-030552",
        help="Package-relative directory containing the adopted Study-A/sweep/curve baseline.",
    )
    args = parser.parse_args()

    revision = PACKAGE / args.revision_dir
    baseline = PACKAGE / args.baseline_dir
    errors: list[str] = []

    required = [
        "cost_B_prevdrift.csv", "cost_B_split_manifest.csv",
        "cost_B_summary.csv", "cost_B_friedman.txt",
        "cost_B_family_means.csv", "cost_B_family_sensitivity.csv",
        "cost_B_family_sensitivity.txt",
        *REUSED,
    ]
    for name in required:
        path = revision / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing or empty: {path}")

    if not errors:
        study_b = pd.read_csv(revision / "cost_B_prevdrift.csv")
        if len(study_b) != 9 * 12 * 8:
            errors.append(f"Study B row count {len(study_b)} != 864")
        if set(study_b["dataset"].unique()) != DATASET_LABELS:
            errors.append("Study B dataset labels differ from the declared nine regimes")
        if set(study_b["metric"].unique()) != METRICS:
            errors.append("Study B metric set differs from the declared eight metrics")
        counts = study_b.groupby("dataset")["repeat"].nunique()
        if not np.all(counts.values == 12):
            errors.append(f"Study B repeat counts are not all 12: {counts.to_dict()}")

        splits = pd.read_csv(revision / "cost_B_split_manifest.csv")
        if len(splits) != 9 * 12:
            errors.append(f"split manifest row count {len(splits)} != 108")
        totals = splits[["n_train_fit", "n_validation_reserved", "n_test"]].sum(axis=1)
        if not np.all(totals.values == splits["n_total"].values):
            errors.append("split manifest partitions do not sum to n_total")
        tolerance = 2.0 / splits["n_total"].astype(float)
        proportions = {
            "n_train_fit": 0.525,
            "n_validation_reserved": 0.225,
            "n_test": 0.25,
        }
        for column, expected in proportions.items():
            observed = splits[column] / splits["n_total"]
            if not np.all(np.abs(observed - expected) <= tolerance):
                errors.append(f"{column} is inconsistent with the declared split")
        roles = set(splits["validation_role"].unique())
        if roles != {"reserved_for_split_parity_not_used_in_stability_scoring"}:
            errors.append(f"unexpected Study-B validation roles: {sorted(roles)}")

        family = pd.read_csv(revision / "cost_B_family_sensitivity.csv")
        if len(family) != 8 or set(family["metric"]) != METRICS:
            errors.append("family sensitivity does not contain all eight metrics")
        if set(family["n_families"].astype(int)) != {4}:
            errors.append("family sensitivity does not use four data-source families")

    reused_hashes = {}
    for name in REUSED:
        new_path = revision / name
        old_path = baseline / name
        if not old_path.is_file():
            errors.append(f"missing baseline artifact: {old_path}")
        elif new_path.is_file():
            new_hash, old_hash = sha256(new_path), sha256(old_path)
            reused_hashes[name] = {"revision": new_hash, "baseline": old_hash}
            if new_hash != old_hash:
                errors.append(f"reused artifact hash differs: {name}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "revision_dir": str(revision.relative_to(PACKAGE)),
        "baseline_dir": str(baseline.relative_to(PACKAGE)),
        "reused_hashes": reused_hashes,
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
