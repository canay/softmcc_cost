# Replication steps

All commands run from the repository root with Python 3.12 and the packages of `requirements.txt`. They write to `work/`,
which git ignores. Set the environment variable `SOFTMCC_WORK` to use another folder. Steps 1 to 7 need no download.
Times in parentheses were measured on a desktop computer with eight threads.

## 1. Checks without data

```text
python code/scientific_redesign.py verify-theory --output work/theory --project-root .
python information_resolution/code/test_information_resolution.py
```

## 2. Results of the main audit

```text
python -m tarfile -e results/canonical_results_20260826.tar.gz work/main_run
python code/posthoc_sensitivity_20260826.py --main-dir work/main_run/run --output work/posthoc
```

The second command repeats the post-hoc checks and takes more than three minutes. Compare its output with `results/posthoc_sensitivity_20260826_v2/`.

## 3. Information-resolution experiment

```text
python information_resolution/code/reproduce_panels.py unpack
python information_resolution/code/reproduce_panels.py run --jobs 4        (105 s)
python information_resolution/code/reproduce_panels.py aggregate           (32 s)
python information_resolution/code/reproduce_panels.py compare
python information_resolution/code/verify_identity_allcells.py
python information_resolution/code/synthetic_pair_counts_20261223.py
```

`compare` checks the rerun against the published tables with tolerance 1e-12. The sampled counts are the same on every
platform, whereas averages can differ in the last digits. An independent recalculation of all values from the sampled
counts is possible with `python work/information_resolution/audit/verify_saved_evidence_cached.py`, which takes longer.
`aggregate_information_resolution.py` is the first version of the reduction. It holds the same formulas but reads the arrays
again at every access, so `aggregate` uses `aggregate_cached.py`, as the original run did.

## 4. Near-matched pairs and regime map

```text
python near_match_regime_map/code/near_match_gaps.py
python near_match_regime_map/code/aggregate_regime_map.py
```

Keep this order, because the second script asks for the record of the first. The two near-match tables should equal the
files in `near_match_regime_map/results/`. The ranges of Table S8 are the rows `grid_summary` of `regime_map_cells.csv`.

## 5. Displacement of the supremum locations

```text
python displacement/code/signed_displacement.py
```

The script compares its 15 output files with the recorded SHA-256 values.

## 6. Counts of 23 December 2026

```text
python code/descriptive_counts_20261223.py
python code/auc_exact_recount_20261223.py
python code/control_ranges_20261223.py
python code/recompute_tables_20261223.py
python code/recompute_details_20261223.py
```

These scripts need steps 2 and 3 (`unpack` is enough). The output belongs to `results/descriptive_counts_20261223/`.
`recompute_tables_20261223.py` also recomputes Tables 4 and 5 from the saved predictions without the analysis code.

## 7. Figures 2 to 4

```text
python code/generate_redesign_figures.py
```

## 8. Full audit with new model fits

```text
python code/prepare_full_run.py
python code/scientific_redesign.py run-compute --config config/scientific_redesign_20260826_v2.json --run-dir work/full_run --project-root work/design_files
python code/scientific_redesign.py aggregate-results --run-dir work/full_run
python code/scientific_redesign.py run-controls --config config/scientific_redesign_20260826_v2.json --run-dir work/full_controls --project-root work/design_files
python code/scientific_redesign.py aggregate-controls --run-dir work/full_controls
```

This step downloads the datasets from OpenML by the identifiers in the configuration. The first command writes placeholders
for ten internal design documents, whose SHA-256 values the main script records before a run. The model fits of the article
were made with `code/scientific_redesign_fit_20260826.py`. `code/scientific_redesign.py` differs from it only in a stricter
check of the numerical maximizer and in its aggregation.

Every file of this repository is listed with its SHA-256 value in `checksums.sha256`.
