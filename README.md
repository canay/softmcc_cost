# CoRe-SoftMCC

Reproducibility package for the manuscript *CoRe-SoftMCC: Cost- and
Reference-Prevalence-Parameterized Evaluation for Risk-Asymmetric Binary
Classification*.

Repository: [canay/softmcc_cost](https://github.com/canay/softmcc_cost)

Maintainer: [Özkan Canay, PhD](https://canay.sakarya.edu.tr/), Assistant
Professor, Faculty of Computer and Information Sciences, Sakarya University.

The paper studies CoRe-SoftMCC, one class-weighted, probability-valued SoftMCC
functional with two operational interfaces. A false-negative/false-positive
cost ratio defines cs-SoftMCC; a declared reference prevalence defines
$\pi$-MCC. The included verification proves and numerically checks their exact
mapping.

## Current evidence line

- `results/revision_20260717-081000/`: composite manuscript evidence. Study A,
  the cost-ratio sweep, and the decision curve are byte-identical to the adopted
  2026-06-22 baseline; Study B was rerun after correcting the declared split.
- `results/logged_20260622-030552/`: adopted baseline used for the unchanged
  result families and hash comparison.
- `results/q1_extended_20260622-040654/`: close-selector and calibration
  diagnostics; the historical directory name is retained for traceability.
- `logs/revision_20260717-081000/`: immutable command outputs and metadata for
  the corrected Study B run and analysis.
- `docs/revision_run_20260717-081000/`: run manifest, completion status, and
  resource report.

The corrected Study B contains 864 metric rows and a 108-row split manifest.
Its nine-regime omnibus comparison is significant, but no Holm-adjusted
comparison against $\pi$-MCC is retained. A four-data-source-family sensitivity
analysis is nonsignificant. These results do not support a general performance
or stability superiority claim.

## Contents

- `code/`: metric, experiment, analysis, table-generation, and verification
  scripts.
- `results/`: included result CSV/TXT evidence.
- `logs/`: stdout, stderr, and run metadata; log contents are preserved in
  portable text files.
- `figs/`: generated empirical plots from the packaged result evidence.
- `data_sample/manifests/`: dataset, cache, and split manifests; no raw
  third-party rows.
- `docs/`: replication boundary, result interpretation, run manifest, resource,
  and source-data notes.

This repository intentionally excludes the manuscript source, bibliography,
compiled paper, submission files, internal project state, and audit materials.
It contains only the public-safe code, data manifests, execution records, and
outputs needed to inspect or repeat the experiments.

## Quick verification

From the package root, create the pinned environment and run:

```powershell
python code/verify_theory.py
python code/verify_logged_remediation.py --stamp 20260622-030552
python code/verify_revision_evidence.py
```

`verify_revision_evidence.py` checks Study B shape and split proportions, the
four-family matrix, and SHA-256 equality of the result
families reused from the baseline. See `REPLICATION_STEPS.md` for regeneration
and full-refit instructions.

Raw Kaggle and IoTID20 rows are not redistributed. Dataset acquisition and
redistribution boundaries are documented in `DATASETS.md`.
