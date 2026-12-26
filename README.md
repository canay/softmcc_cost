# Reported scores and misclassification cost: code and results

A table of probabilistic classifiers often gives only one score per classifier, such as the Brier score. This repository holds the code and the results of a study by Özkan Canay (Sakarya University) on what such scores guarantee about the misclassification cost at the threshold of a user, for calibrated and for miscalibrated classifiers and for the Matthews correlation coefficient with soft counts (SoftMCC). The reference to the article will be added after its publication.

The files of an earlier study on profiles of the soft-count Matthews correlation coefficient remain in the history of this repository at commit `c25faf3`.

## Reading a table of scores

`src/compare_scores.py` applies the comparison procedure of the article to any table of scores. The table is a CSV file with the columns `name` and `brier`. A column `softmcc` can take the place of `brier`, and a column `calibration_error` gives separate bounds on the calibration errors.

```
cd src
python compare_scores.py table.csv --prevalence 0.303 --threshold 0.4 --bound 0.01
```

The program prints, for every competitor of the best score, the thresholds at which the comparison is settled under calibration, the tolerance at the threshold of the user, and whether the competitor can be discarded with the given bound on the calibration errors. It also gives the bound on the loss from choosing the best score. The numbers are read as exact.

## Contents

| Path | Content |
|---|---|
| `protocol.md` | Protocol of the test, fixed before any model was fitted to the labels of the 28 datasets |
| `configs/` | Settings of the run and of the analysis without dataset 1053 |
| `data_inputs/data_records.json` | OpenML numbers, versions, sizes, and SHA-256 of the 28 data files |
| `src/` | All programs, and in `src/fonts/` the two typefaces of the figures |
| `run/main/units/` | Outcomes and predictions (four decimals) of the report and decision samples for the 140 splits, with the SHA-256 of every array |
| `run/main/analysis_*/` | Results of the planned analysis with 1,600 rows, with 400 rows, with the full report sample, and without dataset 1053 |
| `run/main/simulation/` | Results of the simulation |
| `run/exploratory/` | Results of the analyses that were made after the test |
| `run/published_example/` | Results for the published flare predictions, and for published predictions of recessions that the article does not report |
| `run/figures/` | Data figures of the article |
| `CHANGED_COPIES.json` | Files that differ from the files of the study, with both SHA-256 values and the kind of change |
| `SHA256SUMS` | Checksums of all files |

The protocol and the programs use the words of an earlier draft. A *forecast* is a classifier, the *risk* is the expected cost, an order *named by the rule* is a settled comparison, a *cell* is a comparison, the *exclusion rule* is the condition of Theorem 3(iii), and the *rival* is the skill rule.

## Programs

| Program | Purpose | Article |
|---|---|---|
| `rule_lib.py` | Formulas of the theorems | Section 3 |
| `compare_scores.py`, `check_compare_scores.py` | Procedure for a table of scores and its test | Section 4.1 |
| `verify_theory.py`, `verify_frontier.py`, `verify_text_arguments.py`, `verify_extensions.py` | Numerical checks of the theorems, propositions, and arguments in the text | Section 3 |
| `fetch_data.py`, `run_units.py` | Download of the datasets; splits, classifiers, recalibration, stored predictions | Section 4.2 |
| `analyse.py`, `simulate.py`, `make_tables.py` | Planned analysis, simulation, tables | Sections 5.2 to 5.5 |
| `recompute.py`, `compare_independent.py` | Second program for the main results, written from the protocol alone, and the comparison of both | Section 5.2 |
| `skill_domain.py`, `domain_counts.py` | Division of the comparisons by the skill of the competitor, with two implementations | Sections 5.2 and 5.3 |
| `covered_comparisons.py`, `coverage_sensitivity.py` | Settled comparisons that Theorem 3 covers, by estimator of the calibration error | Section 5.4 |
| `significant_but_open.py`, `exploratory.py` | Further counts after the test | Sections 5.2 and 5.3 |
| `softmcc_screening.py` | SoftMCC in the place of the skill score | Section 5.6 |
| `reported_costs.py`, `table_reported_costs.py` | Reports with costs at a few thresholds and their table | Section 5.7 |
| `published_example.py`, `flare_curves.py`, `calibrated_samples.py`, `recession_curves.py` | Published predictions | Section 5.1 |
| `figures_full_width.py` with `figure_tolerance.py` and `figure_fonts.py` | Data figures; the files `fig1_*` to `fig4_*` are Figures 2 to 5 of the article | |

## Repeating the results

`requirements.txt` gives the versions of the run (Python 3.12.3). The analyses need the stored predictions only. From the folder `src`:

```
python analyse.py --run ../run/main --config ../configs/main.json --out ../check/analysis_1600 --report-size 1600
python recompute.py --run ../run/main --config ../configs/main.json --out ../check/recompute.json --report-size 1600
python compare_independent.py ../check/analysis_1600/results.json ../check/recompute.json
python reported_costs.py --run ../run/main --out ../check/reported_costs.json
python softmcc_screening.py --run ../run/main --out ../check/softmcc_screening.json
python simulate.py --out ../check/simulation --panels 400 --seed 20261225
python make_tables.py --run ../run/main --records ../data_inputs/data_records.json --out ../check/tables
python figures_full_width.py --results ../run/main/analysis_1600 --flares ../run/published_example/flare_curves.npz --softmcc ../run/exploratory/softmcc_screening.json --out ../check/figures --fonts .
python check_compare_scores.py ../run/published_example/published_example.json
python verify_theory.py
python verify_extensions.py
```

`skill_domain.py`, `domain_counts.py`, `covered_comparisons.py`, `coverage_sensitivity.py`, `significant_but_open.py`, and `exploratory.py` need no arguments and write their results again to `run/exploratory/`.

The run itself needs the datasets. `fetch_data.py` downloads them from OpenML by the numbers in `data_inputs/ids.json`, and the run takes about six minutes on 24 cores:

```
python fetch_data.py --ids ../data_inputs/ids.json --out ../data
python run_units.py --config ../configs/main.json --data ../data --out ../check/main --workers 6 --threads 4
```

The flare and recession predictions come from the public replication package of Dimitriadis and Jordan (2023) for the article of Dimitriadis, Gneiting, Jordan, and Vogel (2024), https://github.com/TimoDimi/replication_triptych, and are not repeated here. `flare_curves.py`, `calibrated_samples.py`, and `recession_curves.py` read its files from the folder given with `--data`.

## Changes against the files of the study

Names of persons, computers, and tools, and paths of the project were removed from the protocol, the settings, and a few programs and records, and the identifier of the run was replaced by `main-run`. `CHANGED_COPIES.json` lists these files. The checksums of the settings that the files `unit.json` record are those of the original settings. No number was changed.

## License

MIT, see `LICENSE`. The two typefaces in `src/fonts/` are under the SIL Open Font License, see `src/fonts/OFL.txt`.
