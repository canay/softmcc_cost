"""Verify the packaged logged-remediation evidence without private paths.

This script checks run-level provenance and reported result shapes. It
does not judge scientific adequacy by itself; it verifies that the files needed
for G05/G06/G07 evidence traceability are present and internally consistent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PACKAGE = Path(__file__).resolve().parents[1]
KEYS = ["bc", "synth5", "synth1", "cc10", "cc5", "iot", "cc2", "synth10", "synth2"]
DATASET_LABELS = {
    "breast_cancer(37%)",
    "synth(5%)",
    "synth(1%)",
    "creditcard(1%)",
    "creditcard(0.5%)",
    "iotid20(6.4%)",
    "creditcard(2%)",
    "synth(10%)",
    "synth(2%)",
}
METRICS = {"csSoftMCC", "piMCC", "SoftMCC", "MCC_05", "F1_05", "AUROC", "AUPRC", "Brier_neg"}


def fail(errors: list[str], msg: str) -> None:
    errors.append(msg)


def check_file(path: Path, errors: list[str]) -> None:
    if not path.exists():
        fail(errors, f"missing file: {path}")
    elif path.stat().st_size == 0:
        fail(errors, f"empty file: {path}")


def check_repeats(df: pd.DataFrame, name: str, repeats: int, errors: list[str]) -> None:
    labels = set(df["dataset"].unique())
    if labels != DATASET_LABELS:
        fail(errors, f"{name}: dataset labels mismatch: {sorted(labels)}")
    repeat_counts = df.groupby("dataset")["repeat"].nunique().to_dict()
    bad = {k: int(v) for k, v in repeat_counts.items() if int(v) != repeats}
    if bad:
        fail(errors, f"{name}: repeat counts mismatch: {bad}")
    metrics = set(df["metric"].unique())
    if metrics != METRICS:
        fail(errors, f"{name}: metric set mismatch: {sorted(metrics)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--strict-stderr", action="store_true")
    ap.add_argument(
        "--result-dir",
        default=None,
        help="Package-relative result directory; defaults to results/logged_<stamp>.",
    )
    ap.add_argument(
        "--log-dir",
        default=None,
        help="Package-relative log directory; defaults to logs/remediation_<stamp>.",
    )
    args = ap.parse_args()

    result_dir = PACKAGE / (args.result_dir or f"results/logged_{args.stamp}")
    log_dir = PACKAGE / (args.log_dir or f"logs/remediation_{args.stamp}")
    errors: list[str] = []
    warnings: list[str] = []

    status_path = log_dir / "pipeline_status.json"
    check_file(status_path, errors)
    status = {}
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if not status.get("ended_utc"):
            fail(errors, "pipeline_status.json has no ended_utc")
        if status.get("current") is not None:
            fail(errors, f"pipeline_status.json current is not null: {status.get('current')}")
        completed = status.get("completed", [])
        expected_completed = 2 * len(KEYS) + len(KEYS) + len(KEYS) + 3
        if len(completed) != expected_completed:
            fail(errors, f"completed run count {len(completed)} != expected {expected_completed}")
        bad_exit = [r for r in completed if r.get("exit_code") != 0]
        if bad_exit:
            fail(errors, f"nonzero pipeline exits: {bad_exit}")

    expected_rows = {
        "cost_A_selection.csv": 9 * 12 * 8,
        "cost_B_prevdrift.csv": 9 * 12 * 8,
        "cost_sweep.csv": 9 * 12 * 5 * 8,
        "cost_curve.csv": 9 * 12 * 11,
    }
    for filename, n_rows in expected_rows.items():
        path = result_dir / filename
        check_file(path, errors)
        if path.exists():
            df = pd.read_csv(path)
            if len(df) != n_rows:
                fail(errors, f"{filename}: row count {len(df)} != expected {n_rows}")
            if filename in {"cost_A_selection.csv", "cost_B_prevdrift.csv"}:
                check_repeats(df, filename, 12, errors)
            elif filename == "cost_sweep.csv":
                check_repeats(df, filename, 12, errors)
                ratios = set(df["ratio"].unique()) if "ratio" in df.columns else set()
                if ratios != {1, 2, 5, 10, 20}:
                    fail(errors, f"cost_sweep.csv: ratio set mismatch: {sorted(ratios)}")
            elif filename == "cost_curve.csv":
                labels = set(df["dataset"].unique())
                if labels != DATASET_LABELS:
                    fail(errors, f"cost_curve.csv: dataset labels mismatch: {sorted(labels)}")
                repeat_counts = df.groupby("dataset")["repeat"].nunique().to_dict()
                bad = {k: int(v) for k, v in repeat_counts.items() if int(v) != 12}
                if bad:
                    fail(errors, f"cost_curve.csv: repeat counts mismatch: {bad}")

    artifacts = [
        result_dir / "cost_A_summary.csv",
        result_dir / "cost_B_summary.csv",
        result_dir / "cost_A_friedman.txt",
        result_dir / "cost_B_friedman.txt",
        result_dir / "cost_sweep_summary.csv",
        result_dir / "cost_sweep_report.txt",
        result_dir / "cost_curve_summary.csv",
        result_dir / "cost_curve_report.txt",
        PACKAGE / "figs" / "fig1_cost_selection.png",
        PACKAGE / "figs" / "fig2_prevalence_stability.png",
        PACKAGE / "figs" / "fig3_critical_difference.png",
        PACKAGE / "figs" / "fig4_cost_ratio_sweep.png",
        PACKAGE / "figs" / "fig5_decision_curve.png",
        PACKAGE / "data_sample" / "manifests" / "costmcc_cache_manifest_20260621.json",
    ]
    for artifact in artifacts:
        check_file(artifact, errors)

    run_ids = []
    for study in ["A", "B"]:
        run_ids.extend([f"EXP-{study}-{key}-{args.stamp}" for key in KEYS])
    run_ids.extend([f"SWEEP-{key}-{args.stamp}" for key in KEYS])
    run_ids.extend([f"CURVE-{key}-{args.stamp}" for key in KEYS])
    run_ids.extend([f"ANALYSIS-AB-{args.stamp}", f"ANALYSIS-SWEEP-{args.stamp}",
                    f"ANALYSIS-CURVE-{args.stamp}"])
    for run_id in run_ids:
        meta_path = log_dir / f"{run_id}.metadata.json"
        stdout_path = log_dir / f"{run_id}.stdout.txt"
        stderr_path = log_dir / f"{run_id}.stderr.txt"
        check_file(meta_path, errors)
        if not stdout_path.exists():
            fail(errors, f"missing stdout log: {stdout_path}")
        if not stderr_path.exists():
            fail(errors, f"missing stderr log: {stderr_path}")
        elif stderr_path.stat().st_size > 0:
            msg = f"non-empty stderr log: {stderr_path}"
            if args.strict_stderr:
                fail(errors, msg)
            else:
                warnings.append(msg)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("exit_code") != 0:
                fail(errors, f"{run_id}: metadata exit_code={meta.get('exit_code')}")
            if not meta.get("artifacts_after"):
                fail(errors, f"{run_id}: metadata has no artifacts_after")

    report = {
        "stamp": args.stamp,
        "result_dir": str(result_dir),
        "log_dir": str(log_dir),
        "errors": errors,
        "warnings": warnings,
        "status": "PASS" if not errors else "FAIL",
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
