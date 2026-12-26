# How far the guarantees reach: test of the exclusion rule and its calibration tolerance on 28 new datasets

Status: final text for the lock. No forecast of a listed dataset has been fitted with its real labels, and no rule has been applied to one.

## 1. Question

A reader knows forecasts of one outcome only through reported numbers, the prevalence and the Brier scores. The theorems say at which thresholds one forecast is certain to have the smaller cost risk, up to which calibration error this stays certain (the tolerance), and how much a choice by the smallest Brier score can lose. These statements hold for every compatible law. Data can answer what proof cannot:

1. Do orders read from estimated numbers hold on new cases, and does the tolerance tell which ones hold?
2. Do the two class means, the content of a SoftMCC profile, mark the thresholds at which the order of the Brier scores can be trusted?
3. How conservative are the guarantees on fitted forecasts, and how does the rule compare with simple differences of the skill scores?

No superiority over a simple difference is expected. On the development data the principal rival of section 7 did better at equal numbers of named orders. The comparison is reported whatever it shows.

Falsifiable difference to prior work. No source read up to 2026-12-24 gives, from Brier scores and a bound on the calibration error alone, a condition under which one forecast is certain to have the smaller cost risk at a threshold, or tests such a condition on data. Fifteen closest works were read.

## 2. What was known before the lock

- Development data 1: the twelve datasets of the audit of 2026-08-26. Development data 2: 29 binary tasks made from ten multi-class datasets (`make_dev_pool.py`), none of them a listed dataset or a variant of one. Simulated laws. All choices below were made with them. They are never reported as a test, only as development.
- Result on development data 2, for the record: at tolerance 0.05 the rule named 9.9% of the cells with 0.40% contradicted. At the same number of cells the principal rival of section 7 had 0.08%, the plain skill difference 0.47%, and the margin of the rule for exact calibration 0.04%. Clearly contradicted were 2.95% of the thresholds between the class means and 4.41% of those outside; sets of the same size around 1/2 and around the prevalence had 3.27% and 3.36%. On development data 1 the same shares were 1.30%, 3.77%, 1.03%, and 1.89%. The class means thus had no clear advantage over central thresholds, and none is expected.
- Of the listed datasets, only metadata, file integrity, row and duplicate counts and class shares were seen, and one technical run with permuted labels (job 7298040).

## 3. Datasets

Source: OpenML suites 99, 271, 334 and 337. Included: binary target, at least 8,000 distinct rows, at most 500 columns, not one of the twelve audited datasets. One version per dataset, the first in the suite order 99, 271, 334, 337; if its file cannot be retrieved, the next one. Tables above 200,000 rows are reduced to 200,000 by a seeded sample when they are downloaded. Rows without a target are dropped. Exact duplicates of all features and the target are dropped, the first occurrence stays. The rarer class is positive; with equal class counts it is the label that sorts last.

The rules give 28 datasets (OpenML numbers): 151, 1053, 1111, 1169, 1461, 1486, 1590, 4135, 23517, 41138, 41150, 41162, 42732, 42733, 42742, 42769, 44089, 44122, 44123, 44125, 44159, 45021, 45022, 45026, 45028, 45035, 45036, 45038. PhishingWebsites (5,849 distinct rows) is out. For albert, version 41147 returned HTTP 500 twice, so 45035 is used. The share of the positive class, which is the rarer one, is 0.50 in 12 datasets, between 0.42 and 0.50 in 4, and between 0.018 and 0.29 in 12. Dataset 1053 (jm1) comes from the same NASA collection as two audited datasets; all results are also given without it (section 8). The list was checked against the OpenML suites on 2026-12-24: 37 datasets meet the rules, PhishingWebsites and eight further versions of listed datasets are left out.

## 4. Forecasts

Five seeded splits per dataset (1729, 2718, 3141, 5772, 8119), 140 units. Blocks, stratified by outcome: development 40% (at most 10,000 rows), calibration 10% (at most 2,500), report 20% (at most 10,000), decision sample the remaining rows (at most 30,000). Rows within a block are in random order.

Model families and settings of the audit, without tuning: logistic regression, Gaussian naive Bayes, distance-weighted 25-nearest neighbours, random forest, extremely randomised trees, histogram gradient boosting. The only change is a cap of 50 one-hot columns per categorical feature. Each family gives three forecasts: raw, sigmoid and isotonic, recalibrated on the calibration block. A forecast is the score rounded to four decimals (half to even). A recalibration that fails is logged and its forecast is left out for all rows of the unit; a model that cannot be fitted stops the unit.

Stored per unit: outcomes and the 18 rounded scores (integers from 0 to 10,000; 65,535 marks a missing forecast; row 3m + c holds family m and treatment c in the orders above) for the report and the decision rows.

## 5. Definitions

Thresholds t: 0.02, 0.05, 0.1, 0.2, ..., 0.9 (eleven). A false negative costs 1 - t, a false positive t. A score acts as positive if it is at least t.

Reported numbers: the first 1,600 rows of the report block give the prevalence pi, the Brier score B of every forecast (sums in integers), and the class means a and b (mean score of positive and of negative rows). With V = pi(1 - pi), the skill score is 1 - B/V. If these rows hold one class only, the unit names nothing and its cells still count.

Risk: mean cost on the decision sample, compared between forecasts in integers (100 t is an integer).

Pair: two available forecasts of a unit, j with the smaller reported Brier score and k with the larger one. Pairs with equal reported scores name nothing. Cell: a pair at one threshold. Cells of pairs with equal scores count in the number of all cells (coverage of H1, denominator of R1) and are left out of the contradicted share of all cells, of H3 and of the rivals of section 7.

Rule. For r >= 0, a bound on the root-mean-square calibration error, let kappa = max{(1-t)/t, t/(1-t)}, h = (kappa - 1)/2, r_j = min(r, sqrt(B_j)) and

    U = B_j + h r_j^2 + r_j sqrt(kappa B_j + h^2 r_j^2).

Let beta = min{max(B_k - r^2, 0), V}, s = 1 - beta/V, a' = pi + (1 - pi)s, b' = pi - pi s, and let L be t beta/a' for t <= a'/2, (1-t) beta/(1-b') for t >= (1+b')/2, and [(1-t)pi + t(1-pi) - sqrt((t-pi)^2 + V s)]/2 between. The cell is *named at tolerance r* if U < L - 1e-12.

Contradicted: the risk of j on the decision sample is larger than that of k; equal risks are no contradiction. Clearly contradicted: the difference exceeds 2.326347874 standard errors of the paired difference (sample standard deviation of the row-wise cost differences divided by the root of the number of rows). A positive difference with a standard error of zero counts as clear.

Shares are ratios of sums over cells; counts of a dataset are summed over its five splits. The dataset is the independent unit.

## 6. Hypotheses

- **H1, performance target at tolerance 0.05.** Met if all four hold: at most 1% of the named cells are contradicted; the mean of the dataset shares is at most 1%; at least 90% of the datasets have a share of at most 1%; at least 2% of all cells are named. The second and the third part run over the datasets that name a cell, however few. If no cell is named, H1 is not met. A target, not a significance statement: a simulation showed that percentile intervals of such rare shares are far too narrow with 28 datasets. The exact one-sided 95% upper limit (Clopper-Pearson) for the proportion of datasets above 1% is given with it; it is 10.1% even if no dataset is above.
- **H2, the tolerance carries information.** For every dataset with at least 50 cells in both groups: contradicted share of the cells named at tolerance 0 but not at 0.02, minus that of the cells named at 0.05. One-sided Wilcoxon signed-rank test that the dataset differences are positive. H2 says that a larger tolerance goes with fewer contradicted orders. Whether another margin does the same is answered by R1 and the bins of section 8, not by H2.
- **H3, the class means mark the thresholds.** Pairs with B_j < V that have at least one threshold strictly between b_j and a_j and at least one outside. For every pair, the share of clearly contradicted thresholds outside minus the share between; the mean over the pairs of a dataset, all splits together, is the dataset value. One-sided Wilcoxon signed-rank test that the dataset values are positive. H3 alone does not separate the class means from the centre of the threshold range; the reference sets of section 8 show how much of the contrast remains.

H2 and H3 are each supported if p < 0.025 and the mean of the dataset values is positive. Differences below 1e-12 in absolute value count as zero and are taken out first; `scipy.stats.wilcoxon` with its default method is then applied to the rest, which is the exact test for up to 50 values without ties. With fewer than five nonzero differences no p-value is given and the hypothesis counts as not supported. A mean in the other direction is reported as such.

## 7. Principal comparison R1, two-sided, no direction predicted

Rival: difference of the skill scores with negative skill set to zero, only at thresholds strictly between the class means that B_j and pi imply under calibration, b = B_j/(1-pi) and a = 1 - B_j/pi. One common cut over all datasets names as many cells as the rule does at tolerance 0.05; ties at the cut enter with the same fraction. If the rival has fewer cells than that, it names all of them. Reported: both contradicted shares, their difference (rival minus rule), its percentile interval (descriptive), and the two-sided signed-rank p-value, by the same call as in section 6, of the dataset values (contradicted cells named by the rival minus those named by the rule, divided by the number of all cells of the dataset). With fewer than six nonzero values this p-value cannot fall below 0.05.

If the rival has an equal or smaller contradicted share, results, discussion and conclusion say that a skill difference, truncated at zero and restricted to the thresholds between the implied class means, did as well or better on fitted forecasts. The sentence depends on the two shares only. The same is said of the margin for exact calibration (section 8) if its share is not larger than that of the rule. The advantage left to the rule is then its guarantee, which needs no cut chosen from data.

## 8. Descriptive results, fixed in advance

- Named cells and pairs, contradicted and clearly contradicted shares, at tolerances 0, 0.02, 0.05 and 0.10; the bins between them; for all pairs, pairs with a raw forecast, and pairs of recalibrated forecasts. A pair is named if one of its cells is. Share of the clearly ordered cells (difference beyond 2.326 standard errors in either direction) that the rule names at each tolerance, whatever the direction of the measured difference. The third part of H1 also for the datasets with at least 100 named cells.
- Reference sets for H3: for every pair of H3 the same number of thresholds nearest to 1/2, and nearest to pi (ties to the lower threshold). The contrast of H3 is given for both sets, and the share of clearly contradicted thresholds in each set is compared with that between the class means (reference minus class means, dataset means, two-sided test as in section 6), whatever it shows.
- The other rivals at the same number of cells: plain skill difference; the same with negative skill set to zero; ratio of Brier scores; margin of the rule for exact calibration, that is, L at r = 0 minus the smaller of B_j and the cost of the better constant decision. Fixed cuts of 0.05, 0.10 and 0.20 on the difference of section 7.
- Position of the measured risk between the lower and the upper end of the calibrated theorem, and the share of risks outside these ends, by treatment. All numbers are those of the decision sample.
- Root-mean-square calibration errors on the decision sample (ten equal-count bins, bias-corrected, truncated at zero) by family and treatment.
- Choice by the smallest reported Brier score: excess risk over the best of the 18 forecasts and the two constant decisions, against the bound of the theorem on choice, with the reported numbers for choice and bound and the decision sample for the risks. The same for the cautious choice, which takes the constant decision wherever the upper risk at tolerance 0.05 exceeds its cost.
- Sensitivity: report samples of 400 rows and the full report block. Each dataset left out once: largest p of H2 and of H3 (1 if there is no p-value), largest pooled share of H1. Without dataset 1053: `analyse.py` with `configs/main_without_1053.json`, so that the cut of R1 is computed anew.

## 9. Simulation with known laws

`simulate.py --out <folder> --panels 400 --seed 20261225`. Eight forecasts per panel, nine thresholds from 0.1 to 0.9, report samples of 400, 1,600 and 6,400 rows, scores independent or driven by one common variable given the outcome. Smooth design: Beta laws with logit-linear distortion. Adversarial design: extremal laws of the theorem near the border of an exclusion. Here a named order counts as false if the true risks are equal or reversed. Expected: no false order with the true numbers (theorem), and false orders in at most 5% of the panels for simultaneous limits of three standard errors with valid calibration errors (17 limits, normal approximation; a larger share with 400 rows is reported as a limit of the approximation). In the adversarial design the true calibration errors reach 0.08, beyond the tolerance of 0.05. How often orders are false when the calibration error is ignored is the finding.

## 10. After the run

Every result listed here is reported, also if a hypothesis fails. A failed hypothesis is not reopened, and no setting changes after the lock. A technical failure is repaired without looking at results and is recorded; a changed method needs a new change ID. Exploratory additions are marked as such and cannot change a verdict.

Kill criteria for the text: fewer than 1% of the cells named at 0.05, or more than 5% of the named cells contradicted. The tolerance is then reported as empty or as unreliable for estimated numbers, and the article keeps the theorems only.

## 11. Execution

Host: a high-performance computing cluster, one container image: python 3.12.3, scikit-learn 1.9.0, numpy 2.4.6, scipy 1.17.1, pandas 3.0.3, the versions of the audit. The audit ran on aarch64, this run on x86_64; the two are not compared numerically.

atomic_unit: one dataset and one split seed
planned_unit_count: 140
checkpoint_path_and_schema: `out/main/units/d<id>_s<seed>/scores.npz` and `unit.json` with the SHA-256 of scores, code, configuration and data
atomic_write_strategy: temporary file, then rename
resume_command: the same command; finished units are validated and skipped
interruption_smoke_evidence: job 7298028, killed after one unit, resumed, all arrays and files equal to the uninterrupted run
heartbeat: `heartbeat.jsonl` every 60 seconds with the CPU seconds of the process tree; `progress.json`
eta_basis_and_margin: technical run, 28 units in 1.0 minute on 24 cores; 140 units in about 6 minutes; wall limit 2 hours
local_delivery_and_verification_rule: tar over ssh, SHA-256 of every score file against `unit.json`
partial_result_promotion_policy: prohibited

Commands, in the image of the run (SHA-256 in the lineage candidate): `jobs/main.slurm`, that is `run_units.py --config main.json --data <data> --out <run> --workers 6 --threads 4`, then `analyse.py --run <run> --config main.json --out <folder> --report-size 1600` (also 400 and 1,000,000, which stands for the full block, and once with `main_without_1053.json`), then the simulation.

Independent check: a second program, written from sections 3 to 7 of this protocol alone and without sight of `analyse.py` (`recompute.py`), recomputes the numbers of H1, H2, H3 and R1 from the stored scores. On both development runs it gave the same counts, shares and means. `src/compare_independent.py` compares the two outputs. Any difference in a count is resolved before a number enters the article.

Locked files (SHA-256 in the lineage candidate `exclusion_tolerance_candidate_20261224.json`): `configs/main.json`, `configs/main_without_1053.json`, `src/run_units.py`, `src/rule_lib.py`, `src/analyse.py`, `src/simulate.py`, `src/fetch_data.py`, `src/verify_theory.py`, `jobs/main.slurm`, `data_inputs/data_records.json` with the 28 data files, the image, and the second program.

`experiment_freeze.py --phase prelaunch` is run on the contract of this run before the start.
