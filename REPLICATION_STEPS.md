# Replication Steps

## 1. Create the pinned environment

Install the versions in `requirements.txt` in a clean Python environment.

## 2. Verify the formal identities

```powershell
python code/verify_theory.py
```

Expected result: every proposition passes. Score identities should be on the
order of machine precision; the recorded maxima are `2.7e-16` for the standard
identities, `2.5e-16` for the exact cost--prevalence score map, and `2.7e-13`
for inverse parameter recovery.

## 3. Verify the packaged evidence

```powershell
python code/verify_logged_remediation.py --stamp 20260622-030552
python code/verify_revision_evidence.py
```

The first command validates the adopted baseline run and its portable logs.
The second checks the corrected Study B, the 52.5/22.5/25 split manifest, the
four-family sensitivity analysis, and hash equality for reused evidence.

## 4. Regenerate summaries and figures

```powershell
$env:SOFTMCC_RESULTS_DIR = (Resolve-Path "results/revision_20260717-081000").Path
$env:SOFTMCC_FIGS_DIR = (Resolve-Path "figs").Path
$env:SOFTMCC_Q1_RESULTS_DIR = (Resolve-Path "results/q1_extended_20260622-040654").Path
python code/cost_analysis.py
python code/sweep_analysis.py
python code/curve_analysis.py
python code/family_sensitivity.py
```

This regenerates analysis reports and empirical plots from the included CSV
evidence and does not refit candidate models.

## 5. Full model refit

Acquire the third-party inputs described in `DATASETS.md`, place compatible
caches under `02_data/`, or set `SOFTMCC_DATA_DIR`. Then run `cost_chunk.py` for
all nine declared regimes and twelve repeats, followed by the analysis commands
above. Study B must retain a validation partition for split parity but must not
use it for selection or stability scoring. A full refit should write to a new
result and log directory; do not replace the packaged evidence line.
