#!/usr/bin/env python3
"""Independent post-result sensitivity audit for the SoftMCC profile study.

This script does not alter the canonical aggregate.  It addresses reviewer
concerns about calibration-cell attrition, reports model-set denominators,
tests fixed monotone shrinkage placebos, and exposes decision/identity audit
details.  All outputs are post-hoc sensitivity artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, wilcoxon


SCRIPT_VERSION = "2026-08-26-posthoc-v2"
CALIBRATIONS = ("raw", "sigmoid", "isotonic")
Q_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
PLACEBO_LAMBDAS = (0.50, 0.75)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def bh_adjust(pvalues: list[float]) -> list[float]:
    if not pvalues:
        return []
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 1.0
    for rank_index in range(len(p) - 1, -1, -1):
        original = order[rank_index]
        running = min(running, p[original] * len(p) / (rank_index + 1))
        adjusted[original] = running
    return adjusted.tolist()


def profile_value(a: float, b: float, q: float) -> float:
    m = q * a + (1.0 - q) * b
    denominator = m * (1.0 - m)
    if denominator <= 0.0:
        return float("nan")
    return (a - b) * math.sqrt(q * (1.0 - q) / denominator)


def paired_tests(dataset_values: pd.DataFrame, baseline: str, treatments: list[str],
                 family: str) -> pd.DataFrame:
    pivot = dataset_values.pivot(index=["data_id", "dataset"], columns="treatment", values="mean_tau")
    rows: list[dict] = []
    for treatment in treatments:
        pair = pivot[[baseline, treatment]].dropna()
        difference = pair[treatment] - pair[baseline]
        nonzero = difference[np.abs(difference) > 1e-15]
        pvalue = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 10 else float("nan")
        rows.append({
            "family": family,
            "contrast": f"{treatment}-{baseline}",
            "n_datasets": int(len(pair)),
            "n_nonzero": int(len(nonzero)),
            "median_paired_difference": float(np.median(difference)),
            "minimum_paired_difference": float(np.min(difference)),
            "maximum_paired_difference": float(np.max(difference)),
            "raw_p": pvalue,
        })
    finite = [row["raw_p"] for row in rows if np.isfinite(row["raw_p"])]
    adjusted = iter(bh_adjust(finite))
    for row in rows:
        row["bh_adjusted_p"] = next(adjusted) if np.isfinite(row["raw_p"]) else float("nan")
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    aggregate = args.main_dir.resolve() / "aggregate"
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"refusing to reuse output directory: {output}")
    output.mkdir(parents=True)

    canonical_summary = json.loads((aggregate / "summary.json").read_text(encoding="utf-8"))
    if canonical_summary["status"] != "PASS" or canonical_summary["smoke"]:
        raise RuntimeError("canonical aggregate is not a non-smoke PASS")

    forecasts = pd.read_csv(aggregate / "forecasts.csv")
    profiles = pd.read_csv(aggregate / "profiles.csv")
    predictions = pd.read_csv(aggregate / "predictions.csv")
    failures = pd.read_csv(aggregate / "calibration_failures.csv")
    risk_width = pd.read_csv(aggregate / "risk_width_dataset.csv")
    near_match = pd.read_csv(aggregate / "profile_match_dataset_summary.csv")

    # Common model set across all calibration arms within each dataset/split.
    model_sets = forecasts.groupby(["data_id", "dataset", "seed", "calibration"])["model"].agg(lambda x: frozenset(x))
    common_rows: list[dict] = []
    for keys, group in model_sets.groupby(level=[0, 1, 2]):
        by_cal = {index[3]: models for index, models in group.items()}
        common = set.intersection(*(set(by_cal.get(cal, frozenset())) for cal in CALIBRATIONS))
        common_rows.append({
            "data_id": keys[0], "dataset": keys[1], "seed": keys[2],
            "n_models_raw": len(by_cal.get("raw", ())),
            "n_models_sigmoid": len(by_cal.get("sigmoid", ())),
            "n_models_isotonic": len(by_cal.get("isotonic", ())),
            "n_models_common": len(common),
            "common_models": ";".join(sorted(common)),
        })
    denominators = pd.DataFrame(common_rows)
    write_csv(output / "model_set_denominators.csv", denominators)
    common_map = {
        (int(row.data_id), str(row.dataset), int(row.seed)): set(str(row.common_models).split(";"))
        for row in denominators.itertuples(index=False)
    }

    main_profiles = profiles[np.isclose(profiles.q * 100.0, np.round(profiles.q * 100.0))
                             & (profiles.q >= 0.01 - 1e-12) & (profiles.q <= 0.99 + 1e-12)].copy()
    merged = main_profiles.merge(
        forecasts[["data_id", "dataset", "seed", "model", "calibration", "brier"]],
        on=["data_id", "dataset", "seed", "model", "calibration"], how="inner",
    )
    full_rows: list[dict] = []
    common_tau_rows: list[dict] = []
    for keys, group in merged.groupby(["data_id", "dataset", "seed", "calibration", "q"], sort=True):
        full_rows.append(dict(zip(["data_id", "dataset", "seed", "calibration", "q"], keys)) | {
            "n_models": int(group.model.nunique()),
            "kendall_tau": float(kendalltau(group.softmcc, -group.brier, variant="b", nan_policy="omit").statistic),
        })
        common = common_map[(int(keys[0]), str(keys[1]), int(keys[2]))]
        restricted = group[group.model.isin(common)]
        common_tau_rows.append(dict(zip(["data_id", "dataset", "seed", "calibration", "q"], keys)) | {
            "n_models": int(restricted.model.nunique()),
            "kendall_tau": float(kendalltau(restricted.softmcc, -restricted.brier, variant="b", nan_policy="omit").statistic),
        })
    full_tau = pd.DataFrame(full_rows)
    common_tau = pd.DataFrame(common_tau_rows)
    write_csv(output / "rank_tau_full_with_denominators.csv", full_tau)
    write_csv(output / "rank_tau_complete_case.csv", common_tau)

    complete_dataset = common_tau.groupby(["data_id", "dataset", "calibration"], as_index=False).agg(
        mean_tau=("kendall_tau", "mean"),
        minimum_models=("n_models", "min"),
        maximum_models=("n_models", "max"),
    ).rename(columns={"calibration": "treatment"})
    write_csv(output / "rank_tau_complete_case_dataset.csv", complete_dataset)
    complete_tests = paired_tests(complete_dataset, "raw", ["sigmoid", "isotonic"], "complete_case_rq2")
    write_csv(output / "rank_tau_complete_case_tests.csv", complete_tests)
    complete_treatment_summary = complete_dataset.groupby("treatment", as_index=False).agg(
        n_datasets=("dataset", "nunique"), median_mean_tau=("mean_tau", "median"),
        q25_mean_tau=("mean_tau", lambda x: float(np.quantile(x, 0.25))),
        q75_mean_tau=("mean_tau", lambda x: float(np.quantile(x, 0.75))),
    )
    write_csv(output / "rank_tau_complete_case_treatment_summary.csv", complete_treatment_summary)

    # Fixed monotone affine shrinkage toward the evaluation prevalence.  This
    # preserves within-model score order and uses no fitted calibration map.
    raw_predictions = predictions[predictions.calibration == "raw"].copy()
    raw_forecasts = forecasts[forecasts.calibration == "raw"][
        ["unit_id", "data_id", "dataset", "seed", "model", "pi_eval"]
    ]
    raw_predictions = raw_predictions.merge(raw_forecasts, on=["unit_id", "data_id", "dataset", "seed", "model"], how="inner")
    placebo_forecast_rows: list[dict] = []
    for (unit_id, data_id, dataset, seed, model, pi), group in raw_predictions.groupby(
            ["unit_id", "data_id", "dataset", "seed", "model", "pi_eval"], sort=True):
        y = group.y.to_numpy(dtype=float)
        raw_p = group.p.to_numpy(dtype=float)
        for lam in PLACEBO_LAMBDAS:
            transformed = pi + lam * (raw_p - pi)
            a = float(transformed[y == 1].mean())
            b = float(transformed[y == 0].mean())
            brier = float(np.mean((transformed - y) ** 2))
            placebo_forecast_rows.append({
                "unit_id": unit_id, "data_id": data_id, "dataset": dataset, "seed": seed,
                "model": model, "treatment": f"shrink_{lam:.2f}", "lambda": lam,
                "pi_eval": pi, "a": a, "b": b, "brier": brier,
            })
    placebo_forecasts = pd.DataFrame(placebo_forecast_rows)
    write_csv(output / "monotone_placebo_forecasts.csv", placebo_forecasts)

    placebo_tau_rows: list[dict] = []
    for (data_id, dataset, seed, treatment), group in placebo_forecasts.groupby(
            ["data_id", "dataset", "seed", "treatment"], sort=True):
        common = common_map[(int(data_id), str(dataset), int(seed))]
        restricted = group[group.model.isin(common)].copy()
        for q in Q_GRID:
            scores = np.array([profile_value(float(row.a), float(row.b), float(q))
                               for row in restricted.itertuples(index=False)])
            placebo_tau_rows.append({
                "data_id": data_id, "dataset": dataset, "seed": seed,
                "treatment": treatment, "q": q, "n_models": int(restricted.model.nunique()),
                "kendall_tau": float(kendalltau(scores, -restricted.brier.to_numpy(), variant="b", nan_policy="omit").statistic),
            })
    placebo_tau = pd.DataFrame(placebo_tau_rows)
    write_csv(output / "monotone_placebo_rank_tau.csv", placebo_tau)

    raw_common = common_tau[common_tau.calibration == "raw"].rename(columns={"calibration": "treatment"})
    placebo_combined = pd.concat([
        raw_common[["data_id", "dataset", "seed", "treatment", "q", "n_models", "kendall_tau"]],
        placebo_tau,
    ], ignore_index=True)
    placebo_dataset = placebo_combined.groupby(["data_id", "dataset", "treatment"], as_index=False).agg(
        mean_tau=("kendall_tau", "mean"), minimum_models=("n_models", "min"), maximum_models=("n_models", "max")
    )
    write_csv(output / "monotone_placebo_dataset.csv", placebo_dataset)
    placebo_tests = paired_tests(placebo_dataset, "raw", ["shrink_0.50", "shrink_0.75"], "monotone_placebo")
    write_csv(output / "monotone_placebo_tests.csv", placebo_tests)

    calibration_placebo_values = pd.concat([
        complete_dataset,
        placebo_dataset[placebo_dataset.treatment != "raw"],
    ], ignore_index=True)
    comparison_rows: list[dict] = []
    comparison_pvalues: list[float] = []
    pivot = calibration_placebo_values.pivot(
        index=["data_id", "dataset"], columns="treatment", values="mean_tau"
    )
    for baseline in ("shrink_0.50", "shrink_0.75"):
        for treatment in ("sigmoid", "isotonic"):
            pair = pivot[[baseline, treatment]].dropna()
            difference = pair[treatment] - pair[baseline]
            nonzero = difference[np.abs(difference) > 1e-15]
            pvalue = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 10 else float("nan")
            comparison_rows.append({
                "family": "calibration_vs_monotone_placebo",
                "contrast": f"{treatment}-{baseline}",
                "n_datasets": int(len(pair)), "n_nonzero": int(len(nonzero)),
                "median_paired_difference": float(np.median(difference)),
                "minimum_paired_difference": float(np.min(difference)),
                "maximum_paired_difference": float(np.max(difference)),
                "raw_p": pvalue,
            })
            if np.isfinite(pvalue):
                comparison_pvalues.append(pvalue)
    adjusted = iter(bh_adjust(comparison_pvalues))
    for row in comparison_rows:
        row["bh_adjusted_p"] = next(adjusted) if np.isfinite(row["raw_p"]) else float("nan")
    calibration_placebo_tests = pd.DataFrame(comparison_rows)
    write_csv(output / "calibration_vs_monotone_placebo_tests.csv", calibration_placebo_tests)

    # Exact calibrated-manifold oracle: six resolutions on every registered
    # dataset prevalence must rank identically to reverse Brier for every q.
    oracle_rows: list[dict] = []
    for (data_id, dataset), group in forecasts.groupby(["data_id", "dataset"], sort=True):
        pi = float(group.pi_eval.median())
        briers = []
        parameters = []
        for s in (0.10, 0.25, 0.40, 0.55, 0.70, 0.85):
            parameters.append((pi + (1.0 - pi) * s, pi * (1.0 - s)))
            briers.append(pi * (1.0 - pi) * (1.0 - s))
        for q in Q_GRID:
            scores = [profile_value(a, b, float(q)) for a, b in parameters]
            oracle_rows.append({
                "data_id": data_id, "dataset": dataset, "q": q,
                "kendall_tau": float(kendalltau(scores, -np.asarray(briers), variant="b").statistic),
            })
    oracle = pd.DataFrame(oracle_rows)
    write_csv(output / "calibrated_manifold_oracle.csv", oracle)

    identity_index = profiles.identity_residual.idxmax()
    identity_argmax = profiles.loc[[identity_index]].merge(
        forecasts[["unit_id", "calibration", "a", "b"]],
        on=["unit_id", "calibration"], how="left",
    )
    identity_argmax["m_q"] = identity_argmax.q * identity_argmax.a + (1.0 - identity_argmax.q) * identity_argmax.b
    identity_argmax["denominator_product"] = identity_argmax.m_q * (1.0 - identity_argmax.m_q)
    write_csv(output / "identity_residual_argmax.csv", identity_argmax)

    near_max = near_match.groupby("tolerance", as_index=False).agg(
        n_datasets=("dataset", "nunique"),
        total_matched_pairs=("matched_pair_count", "sum"),
        datasets_with_fewer_than_5_pairs=("matched_pair_count", lambda x: int((x < 5).sum())),
        median_dataset_max_error_difference=("max_absolute_error_difference", "median"),
        maximum_dataset_max_error_difference=("max_absolute_error_difference", "max"),
    )
    write_csv(output / "near_match_maximum_summary.csv", near_max)

    cost_affine_residual = float(np.max(np.abs(risk_width.cost_risk_width - 0.5 * risk_width.median_risk_width)))
    failure_composition = failures.groupby(["dataset", "model", "calibration"], as_index=False).size()
    write_csv(output / "calibration_failure_composition.csv", failure_composition)

    summary = {
        "status": "PASS",
        "script_version": SCRIPT_VERSION,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "canonical_summary_sha256": sha256_file(aggregate / "summary.json"),
        "canonical_valid_units": int(canonical_summary["valid_units"]),
        "complete_case": {
            "minimum_common_models": int(denominators.n_models_common.min()),
            "splits_below_six_models": int((denominators.n_models_common < 6).sum()),
            "tests": complete_tests.replace({np.nan: None}).to_dict(orient="records"),
        },
        "monotone_placebo": {
            "lambdas": list(PLACEBO_LAMBDAS),
            "tests": placebo_tests.replace({np.nan: None}).to_dict(orient="records"),
            "calibration_vs_placebo_tests": calibration_placebo_tests.replace({np.nan: None}).to_dict(orient="records"),
        },
        "calibrated_oracle": {
            "rows": int(len(oracle)),
            "max_abs_tau_minus_one": float(np.max(np.abs(oracle.kendall_tau - 1.0))),
        },
        "identity_argmax": {
            "residual": float(identity_argmax.identity_residual.iloc[0]),
            "denominator_product": float(identity_argmax.denominator_product.iloc[0]),
            "dataset": str(identity_argmax.dataset.iloc[0]),
            "seed": int(identity_argmax.seed.iloc[0]),
            "model": str(identity_argmax.model.iloc[0]),
            "calibration": str(identity_argmax.calibration.iloc[0]),
            "q": float(identity_argmax.q.iloc[0]),
        },
        "cost_width_affine_residual": cost_affine_residual,
        "calibration_failure_cells": int(len(failures)),
        "interpretation_boundary": "Post-hoc sensitivity audit; not preregistered evidence and not a superiority experiment.",
        "sha256": {},
    }
    for path in sorted(output.glob("*.csv")):
        summary["sha256"][path.name] = sha256_file(path)
    write_json(output / "summary.json", summary)
    (output / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256_file(path)}  {path.name}\n" for path in sorted(output.iterdir()) if path.is_file()),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
