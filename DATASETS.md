# Dataset and Redistribution Notes

This package does not redistribute raw third-party data rows.

## Included

- Synthetic-regime generator parameters are recorded in
  `data_sample/manifests/q1_dataset_manifest.csv`.
- Split class counts are recorded in
  `data_sample/manifests/q1_split_manifest.csv`; the corrected Study B split is
  recorded separately in `data_sample/manifests/cost_B_split_manifest.csv`.
- Cache checksums for third-party derived caches are recorded in
  `data_sample/manifests/costmcc_cache_manifest_20260621.json` and
  `data_sample/manifests/q1_dataset_manifest.csv`.

## Source Notes

Access checked: 2026-07-17.

| Source | URL | Package decision |
|---|---|---|
| Breast Cancer Wisconsin Diagnostic | `https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html`; upstream UCI page `https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic` | Loaded through scikit-learn; UCI page lists DOI `10.24432/C5DW2B` and CC BY 4.0. |
| Credit Card Fraud Detection | `https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud` | The source page describes anonymized/PCA-transformed transactions but does not expose a reusable license in the public record checked here. Raw rows are not redistributed; users must obtain them from the source and comply with the current terms. |
| IoTID20 compact source | `https://www.kaggle.com/datasets/rohulaminlabid/iotid20-dataset` | The public record checked here does not establish redistribution permission. Raw rows are not redistributed; users must obtain them from the source and comply with the current terms. |

## Not Included

- Kaggle credit-card raw rows or `.npz` caches.
- IoTID20 raw rows or `.npz` caches.

## Positive-Class Definitions

- Breast cancer: scikit-learn's target is inverted so the positive class is
  malignant. The corrected manifest records 212 positives out of 569.
- IoTID20 compact: the project cache records Normal as the positive class.
  The cost ratio is a declared operating assumption and is not an externally
  elicited attack-response utility.

## Reproduction Requirement

To rerun fitting scripts rather than only regenerate summaries, place the
required caches under a `02_data/` directory matching the paths expected by
`code/cost_chunk.py`, or set `SOFTMCC_DATA_DIR` to the cache directory.
