# Soft-count Matthews correlation coefficient profiles: replication repository

Code, configuration and results for the article *Soft-count Matthews correlation coefficient profiles: Identification, sharp risk bounds, and classifier choice under imprecise probability* by Özkan Canay.

The files of an earlier cost-analysis study remain in the git history at commit `99827b5`.

## Contents

| Folder | Content | Article |
|---|---|---|
| `code/`, `config/`, `results/` | audit on 12 OpenML datasets, negative controls, post-hoc checks, later counts, figures | Section 5, Supplementary Sections S2 and S7 |
| `information_resolution/` | resampling experiment on 120 saved panels and one synthetic panel | Section 5.5, Supplementary Section S3 |
| `near_match_regime_map/` | pairs matched on class means, Brier score or AUC; map over prevalences, costs and thresholds | Supplementary Sections S4 and S6 |
| `displacement/` | signed displacement of the supremum locations | Section 5.3, Supplementary Section S8 |

`DATASETS.md` lists the datasets, `ENVIRONMENT.md` the recorded versions, and `checksums.sha256` the SHA-256 value of
every file. `CHANGED_COPIES.json` names each file that differs from the file used in the study, with both SHA-256 values
and the change. These changes concern paths, labels and descriptions, not results.

## Quick start

The commands run from the repository root with Python 3.12 and write to `work/`. None of them downloads data.

```text
python -m pip install -r requirements.txt
python -m tarfile -e results/canonical_results_20260826.tar.gz work/main_run

python information_resolution/code/reproduce_panels.py unpack
python information_resolution/code/reproduce_panels.py run --jobs 4
python information_resolution/code/reproduce_panels.py aggregate
python information_resolution/code/reproduce_panels.py compare

python near_match_regime_map/code/near_match_gaps.py
python near_match_regime_map/code/aggregate_regime_map.py
python displacement/code/signed_displacement.py
python code/generate_redesign_figures.py
```

The second call of `reproduce_panels.py` computes the 121 panels and took about two minutes with four processes on a
desktop computer. `REPLICATION_STEPS.md` gives all commands, including the checks and a full audit with new model fits.

## Which file holds which result

Files marked (archive) are in `results/canonical_results_20260826.tar.gz`, and files marked (rerun) are written by the
commands above.

| Article | Result file | Script |
|---|---|---|
| Table 3 | `config/scientific_redesign_20260826_v2.json`, entry `dataset_manifest` | |
| Tables 4 and S9 | `run/aggregate/summary.json` (archive) | `code/scientific_redesign.py` |
| Table 5 | `run/aggregate/paired_dataset_tests.csv` (archive), `results/posthoc_sensitivity_20260826_v2/summary.json` | `code/scientific_redesign.py`, `code/posthoc_sensitivity_20260826.py` |
| Tables 6 and S4 | `information_resolution/results/sample_size_summary.csv` | `information_resolution/code/run_information_resolution.py`, `aggregate_cached.py`, `describe_verified_results.py` |
| Table S3 | `information_resolution/results/dataset_primary_absolute.csv` | as above |
| Gains and intervals in Section 5.5 | `information_resolution/results/dataset_primary.csv`, `information_resolution/verification/decision_independent_recompute.json` | as above, `verify_decision.py` |
| Family coverage | `information_resolution/results/family_coverage_mc_intervals.csv` | as above |
| Check of the bands in all cells, Section S3 | `information_resolution/results/identity_allcells.json` | `information_resolution/code/verify_identity_allcells.py` |
| Calibrated pair in the synthetic panel | `information_resolution/results/synthetic_pair_counts_20261223.txt` | `information_resolution/code/synthetic_pair_counts_20261223.py` |
| Figure 2 | analytic | `code/generate_redesign_figures.py` |
| Figure 3 | `run/aggregate/rank_collapse_dataset_summary.csv` (archive), `rank_tau_complete_case_dataset.csv` and `monotone_placebo_dataset.csv` in `results/posthoc_sensitivity_20260826_v2/` | `code/generate_redesign_figures.py` |
| Figure 4 | `run/aggregate/risk_width_dataset.csv` (archive), `results/posthoc_sensitivity_20260826_v2/near_match_maximum_summary.csv` | `code/generate_redesign_figures.py` |
| Table S1 and the checks in Section S2 | `run/aggregate/summary.json`, `run/aggregate/calibration_failures.csv`, `controls/STATUS.json` (archive), `results/posthoc_sensitivity_20260826_v2/summary.json` | `code/scientific_redesign.py`, `code/posthoc_sensitivity_20260826.py` |
| Table S2 | `results/posthoc_sensitivity_20260826_v2/near_match_maximum_summary.csv` | `code/posthoc_sensitivity_20260826.py` |
| Tables S5 and S6 | `near_match_regime_map/results/near_match_gaps.csv`, by dataset `near_match_dataset_level.csv` | `near_match_regime_map/code/near_match_gaps.py` |
| AUC rows of Table S5 (pair counts and one interval end) and the exact recount in Section S4 | `results/descriptive_counts_20261223/auc_exact_recount.json` | `code/auc_exact_recount_20261223.py` |
| Table S8 | `work/near_match_regime_map/regime_map_cells.csv` (rerun), rows `grid_summary` | `near_match_regime_map/code/aggregate_regime_map.py` |
| Table S10 | `displacement/results/treatment_summary.csv` | `displacement/code/signed_displacement.py` |
| Class means on the wrong side of the threshold (Section 5.5), positive displacements (Section S8) | `results/descriptive_counts_20261223/descriptive_counts.json` | `code/descriptive_counts_20261223.py` |
| Negative controls, Section 5.6 | `controls/aggregate/label_shuffle_dataset_summary.csv` and `resample_retrain_variation.csv` (archive), `results/descriptive_counts_20261223/control_ranges.json` | `code/scientific_redesign.py`, `code/control_ranges_20261223.py` |
| Near-match gaps in evaluation observations (Section 5.4), pairs available for matching (Section S4) | `results/descriptive_counts_20261223/recompute_tables.json` | `code/recompute_tables_20261223.py` |

Tables 1, 2 and S7 and Figure 1 hold no computed results.

## What is not here

| Output | Size | How to obtain it |
|---|---|---|
| rows of the OpenML datasets | | downloaded by a full audit, see `REPLICATION_STEPS.md` |
| `outcomes.npz`, `sample_estimates.npz` and `sample_counts.npz` of the 121 panels | 181 MB, 75 MB and 30 MB | `reproduce_panels.py run` gives the same counts, but not the same bytes; the SHA-256 values of the original files are in `information_resolution/verification/raw_verification_manifest.json` |
| `panel_metrics.csv` of the resampling experiment | 28 MB | `reproduce_panels.py aggregate` |
| `regime_map_cells.csv`, `regime_map_dataset_level.csv` | 0.3 and 1.4 MB | `near_match_regime_map/code/aggregate_regime_map.py` |
| rows and bootstrap arrays of the displacement | 0.9 MB | `signed_displacement.py`; SHA-256 values in `displacement/results/recorded_outputs_sha256.csv` |
| per-unit files of the main audit | | the rows are combined in the archive; the SHA-256 values of the 720 prediction files are in `information_resolution/inputs/forecast_units_sha256.csv` |

Design documents of the study are internal. Some records name them by file name and SHA-256 value.

## Notes on the records

- The scores in `run/aggregate/predictions.csv` (archive) carry fewer digits than the scores used in the resampling
  experiment. They differ by at most 1.2e-16, and no threshold rate changes. `information_resolution/inputs/` therefore holds
  the original scores of each panel.
- `verify_local_parity.py`, `verify_research_record.py`, `describe_verified_results.py`, `check_smoke.py` and the two shell
  scripts in `information_resolution/code/` belong to the original run and need files of the study archive. They are kept as
  records. `reproduce_panels.py compare` computes the tables of `describe_verified_results.py` again from the rerun.
- Run identifiers are shortened in some copies. Files that were fixed before the run keep their original identifiers.

## License

MIT, see `LICENSE`.
