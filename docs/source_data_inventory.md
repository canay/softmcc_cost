Date/time: 2026-06-21 15:47 +03:00
Tool: Codex
Model, if known: GPT-5 Codex
Operation ID: softmcc-cost-logged-remediation-20260621-142238

# Source Data Inventory

## 2026-06-22 Replication Package Redistribution Addendum

Evidence: the local replication package `github-SoftMCC_Cost/` excludes raw
third-party data rows and `.npz` caches. The package includes result CSV/TXT
outputs, durable logs, generated empirical figures, manifests, checksums,
environment notes, and source-data instructions. Package source notes were
checked on 2026-06-22: scikit-learn documents the Breast Cancer Wisconsin
Diagnostic loader and points to the UCI source; the UCI page lists DOI
`10.24432/C5DW2B` and CC BY 4.0. The credit-card source is the Kaggle
`mlg-ulb/creditcardfraud` page; the IoTID20 source is the Kaggle
`rohulaminlabid/iotid20-dataset` page, which surfaced as license-unknown during
package preparation.

Inference: the safest public repository decision is not to redistribute Kaggle
credit-card rows, IoTID20 rows, or derived `.npz` caches. Reviewers can verify
the result summaries/figures from included result CSVs, while full refit reruns
require users to obtain the raw/cached third-party inputs under the source
terms.

Interpretation: the data/code availability statement should point to the
`softmcc-cost` repository after public release and state that raw third-party
data are not included. No final public URL, release tag, or archival DOI should
be claimed until the author creates them.

---

This file records the project-local data state after the 2026-06-21 logged
remediation run. It supersedes the older note that raw data were retained only
in the archive.

## Evidence

- Active raw sources are present under `02_data/`:
  - `creditcard.csv`, 150,828,752 bytes, SHA-256
    `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
  - `IoTID20.csv`, 308,528,901 bytes, SHA-256
    `2b4df767b8fb0986cfb3f819ec13c4237e27789d4764de111ab0292758cc3749`.
- Cache-generation command:
  `python 03_experiments/scripts/prepare_dataset_caches.py --iot-total 50000`.
- Durable cache log:
  `03_experiments/logs/remediation_20260621-142238/PREP-CACHE-20260621-142238.metadata.json`.
- Cache manifest:
  `02_data/metadata/costmcc_cache_manifest_20260621.json`.
- `PREP-CACHE-20260621-142238.metadata.json` records that
  `creditcard_pi10.npz`, `creditcard_pi5.npz`, `iotid20_compact.npz`, and the
  cache manifest were absent before the command and present afterward with
  recorded hashes.

## Derived Caches

| Cache | Rows | Features | Class counts | Positive prevalence | SHA-256 |
|---|---:|---:|---|---:|---|
| `creditcard_pi10.npz` | 49,200 | 30 | 48,708 / 492 | 0.01000 | `4d7b03bd5493aef3b1dd725c93aa59cf51103f683cee788fd004b18a345183a4` |
| `creditcard_pi5.npz` | 98,400 | 30 | 97,908 / 492 | 0.00500 | `712034c2f8ebd37effa50d4bb0a96b86646111fc1f924b413bf1086b9f7630c0` |
| `creditcard_pi2.npz` | 24,600 | 30 | 24,108 / 492 | 0.02000 | `1a9ab0d60def0c404fad23277ba422ad479aac475276af16298f5b323cb6d4e5` |
| `iotid20_compact.npz` | 50,000 | 79 | 46,798 / 3,202 | 0.06404 | `6c7a2df8d91fdfc341fa9adcba1cfc2ea1ee15b6937ed9a50d65ecb26cf0ea1c` |

Credit-card caches use all positive rows plus deterministic negative
subsampling without replacement. The IoTID20 compact cache uses a deterministic
stratified subsample; in this manuscript's setup the positive class is
`Normal`, and identifier/time/label/category columns are dropped before numeric
feature export.

The cache manifest generated during the run labels newly created caches as
`overwritten`; this is a manifest-label defect in the pre-patch script. The
wrapper metadata is the controlling provenance evidence for creation status
because it records null `artifacts_before` hashes and the final artifact hashes.
The script has since been patched so future manifests distinguish `created`
from `overwritten`.

## Leakage And Preprocessing

Evidence: cache generation stores numeric features, labels, and source-row
indices only. It performs no target encoding, global scaling, model fitting, or
validation/test dependent preprocessing. The experiment code fits median
imputation inside each model pipeline; logistic regression additionally fits a
training-fold standard scaler inside the same pipeline.

Inference: the current cache and model pipeline design addresses the previously
flagged global preprocessing/leakage gap for the manuscript-facing rerun.

Interpretation: G05/G06/G07 may use these caches as technical evidence only
after the logged experiment run and manuscript/result consistency checks pass.
Dataset license and redistribution decisions remain separate human-confirmed
submission tasks and are not resolved by these technical hashes.
