"""Data-source-family sensitivity for reference-prevalence stability.

The primary analysis treats nine declared regimes as blocks. This sensitivity
first averages repeat-level Kendall's W within each regime, then averages the
regime means within four data-source families (breast cancer, credit-card
fraud, IoTID20, synthetic). The four family means are the blocks for an
omnibus Friedman test and exact/small-sample Wilcoxon contrasts against pi-MCC.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("SOFTMCC_RESULTS_DIR", HERE.parent / "results")).resolve()
METRICS = ["csSoftMCC", "piMCC", "SoftMCC", "MCC_05", "F1_05", "AUROC", "AUPRC", "Brier_neg"]
FAMILY_ORDER = ["breast_cancer", "credit_card_fraud", "iotid20", "synthetic"]


def family_of(dataset: str) -> str:
    if dataset.startswith("breast_cancer"):
        return "breast_cancer"
    if dataset.startswith("creditcard"):
        return "credit_card_fraud"
    if dataset.startswith("iotid20"):
        return "iotid20"
    if dataset.startswith("synth"):
        return "synthetic"
    raise ValueError(f"Unmapped dataset family: {dataset}")


def holm_adjust(items: list[tuple[str, float]]) -> dict[str, float]:
    ordered = sorted(items, key=lambda item: item[1])
    out: dict[str, float] = {}
    previous = 0.0
    m = len(ordered)
    for i, (name, p) in enumerate(ordered):
        adjusted = max(previous, min(1.0, (m - i) * p))
        out[name] = adjusted
        previous = adjusted
    return out


def main() -> None:
    source = RESULTS / "cost_B_prevdrift.csv"
    df = pd.read_csv(source)
    expected_rows = 9 * 12 * len(METRICS)
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} Study-B rows, found {len(df)}")
    if sorted(df["metric"].unique()) != sorted(METRICS):
        raise ValueError("Metric set differs from the declared Study-B protocol")

    regime = (
        df.groupby(["dataset", "metric"], as_index=False)["kendalls_w"]
        .mean()
        .rename(columns={"kendalls_w": "regime_mean_w"})
    )
    regime["family"] = regime["dataset"].map(family_of)
    family = (
        regime.groupby(["family", "metric"], as_index=False)["regime_mean_w"]
        .mean()
        .rename(columns={"regime_mean_w": "family_mean_w"})
    )
    family.to_csv(RESULTS / "cost_B_family_means.csv", index=False)

    pivot = family.pivot(index="family", columns="metric", values="family_mean_w").reindex(FAMILY_ORDER)
    if pivot.isna().any().any() or list(pivot.index) != FAMILY_ORDER:
        raise ValueError("Family x metric sensitivity matrix is incomplete")

    stat, omnibus_p = friedmanchisquare(*[pivot[m].values for m in METRICS])
    ranks = (-pivot[METRICS]).rank(axis=1, method="average")
    mean_ranks = ranks.mean(axis=0)
    base = pivot["piMCC"].values
    rows = []
    raw_pairs: list[tuple[str, float]] = []
    for metric in METRICS:
        values = pivot[metric].values
        differences = base - values
        if metric == "piMCC" or np.allclose(differences, 0.0):
            raw_p = 1.0
        else:
            raw_p = float(wilcoxon(differences, alternative="two-sided", method="auto").pvalue)
        if metric != "piMCC":
            raw_pairs.append((metric, raw_p))
        rows.append({
            "metric": metric,
            "mean_family_w": float(np.mean(values)),
            "mean_rank": float(mean_ranks[metric]),
            "vs_pi_wilcoxon_p": raw_p,
            "median_pi_minus_metric": float(np.median(differences)),
            "n_families": len(FAMILY_ORDER),
            "friedman_chi2": float(stat),
            "friedman_p": float(omnibus_p),
        })
    adjusted = holm_adjust(raw_pairs)
    for row in rows:
        row["vs_pi_holm_p"] = 1.0 if row["metric"] == "piMCC" else adjusted[row["metric"]]
    summary = pd.DataFrame(rows).sort_values(["mean_rank", "metric"])
    summary.to_csv(RESULTS / "cost_B_family_sensitivity.csv", index=False)

    report = [
        "Reference-prevalence stability: data-source-family sensitivity",
        f"Friedman chi2={stat:.6f}, p={omnibus_p:.10f}, k={len(METRICS)}, N={len(FAMILY_ORDER)}",
        "Families: " + ", ".join(FAMILY_ORDER),
        "Family aggregation gives each data-source family one block; it is a low-power sensitivity, not a replacement for the nine-regime primary analysis.",
        "",
    ]
    for row in rows:
        report.append(
            f"{row['metric']:12s} mean_W={row['mean_family_w']:.6f} "
            f"mean_rank={row['mean_rank']:.3f} raw_p_vs_pi={row['vs_pi_wilcoxon_p']:.6f} "
            f"holm_p={row['vs_pi_holm_p']:.6f}"
        )
    (RESULTS / "cost_B_family_sensitivity.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
