"""Q1 extended checks for the SoftMCC_Cost manuscript.

This script is intentionally separate from the logged remediation pipeline. It
does not overwrite the canonical result directory. It reruns the Study-A split
protocol with additional near-baseline selectors and calibration diagnostics so
the Q1 audit can distinguish new evidence from manuscript prose fixes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import brier_score_loss, matthews_corrcoef
from sklearn.model_selection import train_test_split

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from cost_chunk import COST, METRICS, SEED, load, pool, score_all  # noqa: E402
from costmcc import (  # noqa: E402
    cost_net_benefit,
    cost_weights,
    net_benefit,
    prevalence_weights,
)


KEYS = ["bc", "synth5", "synth1", "cc10", "cc5", "iot", "cc2", "synth10", "synth2"]
THRESH_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
EXTRA_SELECTORS = ["HardCostMCC_05", "HardPiMCC_05", "CostNB", "OptNB"]
ALL_SELECTORS = METRICS + EXTRA_SELECTORS
SELECTOR_LABEL = {
    "csSoftMCC": "cs-SoftMCC",
    "piMCC": "pi-MCC",
    "SoftMCC": "SoftMCC",
    "MCC_05": "MCC@0.5",
    "F1_05": "F1@0.5",
    "AUROC": "AUROC",
    "AUPRC": "AUPRC",
    "Brier_neg": "Brier",
    "HardCostMCC_05": "hard weighted MCC@0.5",
    "HardPiMCC_05": "hard reference-prevalence MCC@0.5",
    "CostNB": "validation cost-net-benefit selector",
    "OptNB": "threshold-optimized validation net-benefit selector",
}
DATASET_FAMILY = {
    "breast_cancer(37%)": "breast_cancer",
    "synth(10%)": "synthetic",
    "synth(5%)": "synthetic",
    "synth(2%)": "synthetic",
    "synth(1%)": "synthetic",
    "creditcard(2%)": "creditcard",
    "creditcard(1%)": "creditcard",
    "creditcard(0.5%)": "creditcard",
    "iotid20(6.4%)": "iotid20",
}
SYNTH_PARAMS = {
    "synth(10%)": {"seed": 3, "n_samples": 4000, "n_features": 25, "n_informative": 8,
                   "n_redundant": 4, "flip_y": 0.01, "class_sep": 0.9,
                   "target_positive_prevalence": 0.10},
    "synth(5%)": {"seed": 1, "n_samples": 4000, "n_features": 25, "n_informative": 8,
                  "n_redundant": 4, "flip_y": 0.01, "class_sep": 0.9,
                  "target_positive_prevalence": 0.05},
    "synth(2%)": {"seed": 4, "n_samples": 4000, "n_features": 25, "n_informative": 8,
                  "n_redundant": 4, "flip_y": 0.01, "class_sep": 0.9,
                  "target_positive_prevalence": 0.02},
    "synth(1%)": {"seed": 2, "n_samples": 4000, "n_features": 25, "n_informative": 8,
                  "n_redundant": 4, "flip_y": 0.01, "class_sep": 0.9,
                  "target_positive_prevalence": 0.01},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def class_counts(y: np.ndarray) -> dict[str, int]:
    vals, counts = np.unique(y.astype(int), return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(vals, counts)}


def weighted_hard_mcc(y: np.ndarray, p: np.ndarray, weights: np.ndarray) -> float:
    pred = (p >= 0.5).astype(int)
    if len(np.unique(y)) < 2 or len(np.unique(pred)) < 2:
        return 0.0
    try:
        return float(matthews_corrcoef(y, pred, sample_weight=weights))
    except Exception:
        return float("nan")


def ece_uniform(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    score = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            continue
        score += (mask.sum() / total) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(score)


def extended_scores(y: np.ndarray, p: np.ndarray, c_fp: float, c_fn: float) -> dict[str, float]:
    scores = score_all(y, p, c_fp, c_fn)
    scores["HardCostMCC_05"] = weighted_hard_mcc(y, p, cost_weights(y, c_fp=c_fp, c_fn=c_fn))
    scores["HardPiMCC_05"] = weighted_hard_mcc(y, p, prevalence_weights(y, pi0=0.5))
    t_star = c_fp / (c_fp + c_fn)
    scores["CostNB"] = cost_net_benefit(y, p, t_star, c_fp=c_fp, c_fn=c_fn)
    scores["OptNB"] = max(net_benefit(y, p, t) for t in THRESH_GRID)
    return scores


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return float((gt - lt) / (len(a) * len(b)))


def holm_adjust(pairs: list[tuple[str, float]]) -> dict[str, float]:
    valid = [(name, float(p)) for name, p in pairs if np.isfinite(p)]
    valid.sort(key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    prev = 0.0
    m = len(valid)
    for i, (name, p) in enumerate(valid):
        adj = max(prev, min(1.0, (m - i) * p))
        adjusted[name] = adj
        prev = adj
    return adjusted


def dataset_manifest_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    cache_manifest_path = PROJECT / "02_data" / "metadata" / "costmcc_cache_manifest_20260621.json"
    cache_manifest = {}
    if cache_manifest_path.exists():
        cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))

    for key in KEYS:
        label, X, y = load(key)
        row: dict[str, object] = {
            "dataset_key": key,
            "regime_label": label,
            "family": DATASET_FAMILY.get(label, "unknown"),
            "n_rows": int(len(y)),
            "n_features": int(X.shape[1]),
            "positive_count": int(np.sum(y == 1)),
            "negative_count": int(np.sum(y == 0)),
            "positive_prevalence": float(np.mean(y)),
            "cost_fp": COST[label][0],
            "cost_fn": COST[label][1],
            "cost_ratio_fn_to_fp": COST[label][1] / COST[label][0],
            "selection_rule": "",
            "source_or_generator": "",
            "cache_sha256": "",
            "license_note": "Verify original data-source license before public redistribution.",
        }
        if label.startswith("synth"):
            row.update({
                "source_or_generator": "sklearn.datasets.make_classification",
                "selection_rule": "controlled synthetic generation",
                "generator_parameters": json.dumps(SYNTH_PARAMS[label], sort_keys=True),
                "license_note": "Generated by project script; no third-party raw rows.",
            })
        elif label == "breast_cancer(37%)":
            row.update({
                "source_or_generator": "sklearn.datasets.load_breast_cancer; Wisconsin Diagnostic Breast Cancer",
                "selection_rule": "full scikit-learn bundled dataset; target inverted so positive class is malignant",
                "generator_parameters": "",
                "license_note": "Redistribution follows scikit-learn/original dataset terms; verify before release.",
            })
        elif label.startswith("creditcard"):
            outputs = cache_manifest.get("outputs", {}).get("creditcard", [])
            match = None
            for item in outputs:
                if int(item.get("n_rows", -1)) == int(len(y)):
                    match = item
                    break
            row.update({
                "source_or_generator": "Kaggle creditcard.csv cache",
                "selection_rule": "all positive rows plus deterministic negative subsample without replacement",
                "generator_parameters": "",
                "cache_sha256": "" if match is None else match.get("sha256", ""),
                "license_note": "Do not redistribute raw Kaggle rows unless the license and author permission allow it; release scripts and checksums instead.",
            })
        elif label.startswith("iotid20"):
            match = cache_manifest.get("outputs", {}).get("iotid20", {})
            row.update({
                "source_or_generator": "IoTID20 compact cache",
                "selection_rule": "deterministic stratified compact subsample; positive class is Normal",
                "generator_parameters": "",
                "cache_sha256": match.get("sha256", ""),
                "license_note": "Do not redistribute raw IoTID20 rows unless the source license allows it; release scripts and checksums instead.",
            })
        rows.append(row)
    return rows


def run_checks(results_dir: Path, repeats: int) -> dict[str, object]:
    results_dir.mkdir(parents=True, exist_ok=True)
    selection_rows: list[dict[str, object]] = []
    calibration_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []

    for key in KEYS:
        label, X, y = load(key)
        c_fp, c_fn = COST[label]
        t_star = c_fp / (c_fp + c_fn)
        family = DATASET_FAMILY.get(label, "unknown")
        for repeat in range(repeats):
            seed = SEED + repeat
            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=0.25, stratify=y, random_state=seed
            )
            Xtr2, Xva, ytr2, yva = train_test_split(
                Xtr, ytr, test_size=0.30, stratify=ytr, random_state=seed + 1
            )
            split_rows.append({
                "dataset_key": key,
                "dataset": label,
                "family": family,
                "repeat": repeat,
                "seed": seed,
                "train_fit_n": int(len(ytr2)),
                "validation_n": int(len(yva)),
                "test_n": int(len(yte)),
                "train_fit_class_counts": json.dumps(class_counts(ytr2), sort_keys=True),
                "validation_class_counts": json.dumps(class_counts(yva), sort_keys=True),
                "test_class_counts": json.dumps(class_counts(yte), sort_keys=True),
                "split_policy": "stratified 52.5/22.5/25 train-fit/validation/test; same split reused across selectors",
                "calibration_policy": "CalibratedClassifierCV(method='isotonic', cv=2) fitted inside train-fit partition",
            })

            val_scores: dict[str, dict[str, float]] = {}
            test_prob: dict[str, np.ndarray] = {}
            for candidate, estimator in pool():
                estimator.fit(Xtr2, ytr2)
                p_val = estimator.predict_proba(Xva)[:, 1]
                p_test = estimator.predict_proba(Xte)[:, 1]
                val_scores[candidate] = extended_scores(yva, p_val, c_fp, c_fn)
                test_prob[candidate] = p_test
                for split_name, y_split, p_split in [
                    ("validation", yva, p_val),
                    ("test", yte, p_test),
                ]:
                    calibration_rows.append({
                        "dataset_key": key,
                        "dataset": label,
                        "family": family,
                        "repeat": repeat,
                        "candidate": candidate,
                        "split": split_name,
                        "n": int(len(y_split)),
                        "positive_count": int(np.sum(y_split == 1)),
                        "observed_prevalence": float(np.mean(y_split)),
                        "mean_predicted_probability": float(np.mean(p_split)),
                        "brier": float(brier_score_loss(y_split, p_split)),
                        "ece_10": ece_uniform(y_split, p_split, n_bins=10),
                    })

            order = list(val_scores.keys())
            test_nb = {
                candidate: cost_net_benefit(yte, test_prob[candidate], t_star, c_fp=c_fp, c_fn=c_fn)
                for candidate in order
            }
            oracle_nb = max(test_nb.values())
            for selector in ALL_SELECTORS:
                selected = max(order, key=lambda candidate: val_scores[candidate][selector])
                selection_rows.append({
                    "dataset_key": key,
                    "dataset": label,
                    "family": family,
                    "repeat": repeat,
                    "selector": selector,
                    "selector_label": SELECTOR_LABEL[selector],
                    "c_fp": c_fp,
                    "c_fn": c_fn,
                    "t_star": t_star,
                    "selected": selected,
                    "selected_nb": test_nb[selected],
                    "oracle_nb": oracle_nb,
                    "regret": oracle_nb - test_nb[selected],
                })
            print(f"[q1-extended:{label}] repeat {repeat} done", flush=True)

    selection = pd.DataFrame(selection_rows)
    calibration = pd.DataFrame(calibration_rows)
    splits = pd.DataFrame(split_rows)
    manifest = pd.DataFrame(dataset_manifest_rows())

    selection.to_csv(results_dir / "q1_extended_selection.csv", index=False)
    calibration.to_csv(results_dir / "q1_calibration_diagnostics.csv", index=False)
    splits.to_csv(results_dir / "q1_split_manifest.csv", index=False)
    manifest.to_csv(results_dir / "q1_dataset_manifest.csv", index=False)

    # Summarize selection on regime-level means, matching the conservative
    # interpretation requested by the Q1 audit.
    dataset_means = (
        selection.groupby(["dataset", "family", "selector", "selector_label"], as_index=False)["regret"].mean()
    )
    block_means = selection.groupby(["selector", "selector_label"], as_index=False)["regret"].mean()
    block_means = block_means.rename(columns={"regret": "mean_regret_blocks"})
    rows = []
    cs = dataset_means[dataset_means.selector == "csSoftMCC"].set_index("dataset")["regret"]
    p_pairs = []
    for selector in ALL_SELECTORS:
        sub = dataset_means[dataset_means.selector == selector].set_index("dataset")["regret"]
        aligned_cs, aligned_sub = cs.align(sub, join="inner")
        diffs = aligned_cs.values - aligned_sub.values
        if selector == "csSoftMCC" or np.allclose(diffs, 0.0):
            p_value = 1.0
            delta = 0.0
        else:
            try:
                _, p_value = wilcoxon(diffs)
            except Exception:
                p_value = float("nan")
            delta = cliffs_delta(aligned_cs.values, aligned_sub.values)
        p_pairs.append((selector, p_value))
        rows.append({
            "selector": selector,
            "selector_label": SELECTOR_LABEL[selector],
            "mean_regret_regime_means": float(sub.mean()),
            "median_regret_regime_means": float(sub.median()),
            "wilcoxon_p_vs_csSoftMCC_regime_means": p_value,
            "cliffs_delta_csSoftMCC_vs_selector": delta,
        })
    summary = pd.DataFrame(rows)
    holm = holm_adjust([(name, p) for name, p in p_pairs if name != "csSoftMCC"])
    summary["holm_p_vs_csSoftMCC"] = summary["selector"].map(holm)
    summary = summary.merge(block_means, on=["selector", "selector_label"], how="left")
    summary = summary.sort_values("mean_regret_regime_means")
    summary.to_csv(results_dir / "q1_extended_selection_summary.csv", index=False)

    family_summary = (
        selection.groupby(["family", "selector", "selector_label"], as_index=False)["regret"]
        .mean()
        .rename(columns={"regret": "mean_regret"})
        .sort_values(["family", "mean_regret"])
    )
    family_summary.to_csv(results_dir / "q1_extended_family_summary.csv", index=False)

    cal_summary = (
        calibration.groupby(["split", "candidate"], as_index=False)
        .agg(
            mean_brier=("brier", "mean"),
            mean_ece_10=("ece_10", "mean"),
            max_ece_10=("ece_10", "max"),
            min_positive_count=("positive_count", "min"),
            mean_abs_prevalence_gap=("observed_prevalence", lambda s: float(np.nan)),
        )
    )
    # Compute prevalence gaps explicitly to avoid pandas lambdas needing another column.
    calibration["abs_prevalence_gap"] = (
        calibration["mean_predicted_probability"] - calibration["observed_prevalence"]
    ).abs()
    cal_summary = (
        calibration.groupby(["split", "candidate"], as_index=False)
        .agg(
            mean_brier=("brier", "mean"),
            mean_ece_10=("ece_10", "mean"),
            max_ece_10=("ece_10", "max"),
            min_positive_count=("positive_count", "min"),
            mean_abs_prevalence_gap=("abs_prevalence_gap", "mean"),
        )
        .sort_values(["split", "mean_ece_10"])
    )
    cal_summary.to_csv(results_dir / "q1_calibration_summary.csv", index=False)

    readme = results_dir / "README.md"
    readme.write_text(
        "\n".join([
            "# Q1 Extended Checks",
            "",
            "This directory contains additional post-audit checks for the SoftMCC_Cost manuscript.",
            "It is separate from the canonical logged remediation output and should be cited as",
            "supplementary evidence only after verification.",
            "",
            "Files:",
            "- `q1_extended_selection.csv`: raw selector-level regret rows.",
            "- `q1_extended_selection_summary.csv`: regime-level summary and paired tests.",
            "- `q1_extended_family_summary.csv`: family-level mean regrets.",
            "- `q1_calibration_diagnostics.csv`: validation/test calibration diagnostics by candidate.",
            "- `q1_calibration_summary.csv`: aggregate calibration reliability summary.",
            "- `q1_split_manifest.csv`: deterministic split and class-count manifest.",
            "- `q1_dataset_manifest.csv`: regime source/generator/cache manifest.",
            "- `q1_artifact_manifest.json`: hashes and environment metadata.",
            "",
            "No raw private data are redistributed here.",
        ]),
        encoding="utf-8",
    )

    artifact_paths = [
        results_dir / "q1_extended_selection.csv",
        results_dir / "q1_extended_selection_summary.csv",
        results_dir / "q1_extended_family_summary.csv",
        results_dir / "q1_calibration_diagnostics.csv",
        results_dir / "q1_calibration_summary.csv",
        results_dir / "q1_split_manifest.csv",
        results_dir / "q1_dataset_manifest.csv",
        readme,
    ]
    artifact_manifest = {
        "created_at_utc": utc_now(),
        "project": str(PROJECT),
        "results_dir": str(results_dir),
        "repeats": repeats,
        "keys": KEYS,
        "selectors": ALL_SELECTORS,
        "python": sys.version,
        "platform": platform.platform(),
        "source_scripts": {
            str(path.relative_to(PROJECT)): sha256_file(path)
            for path in [
                SCRIPT_DIR / "q1_extended_checks.py",
                SCRIPT_DIR / "cost_chunk.py",
                SCRIPT_DIR / "costmcc.py",
            ]
        },
        "artifacts": {
            str(path.relative_to(PROJECT)): {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in artifact_paths
        },
        "evidence_boundary": (
            "Additional Q1 audit evidence. Does not replace the canonical "
            "logged remediation result directory unless explicitly adopted."
        ),
    }
    manifest_path = results_dir / "q1_artifact_manifest.json"
    manifest_path.write_text(json.dumps(artifact_manifest, indent=2), encoding="utf-8")
    return artifact_manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--results-dir", default="")
    args = ap.parse_args()

    if args.results_dir:
        results_dir = Path(args.results_dir)
    else:
        results_dir = PROJECT / "03_experiments" / f"results_q1_{args.stamp}"
    manifest = run_checks(results_dir, args.repeats)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
