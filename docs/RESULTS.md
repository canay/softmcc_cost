# Current Results and Evidence Boundary

## Evidence line

The manuscript-facing composite result directory is
`results/revision_20260717-081000/`. Study A, the cost-ratio sweep, and the
decision-curve CSVs are byte-identical to
`results/logged_20260622-030552/`. Study B was refitted after the implementation
was corrected to the declared 52.5/22.5/25 train-fit/reserved-validation/test
partition. The validation partition is not used for Study B selection or
stability scoring.

The corrected evidence contains:

- 864 Study B rows: 9 regimes x 12 repeats x 8 metrics;
- 108 split-manifest rows: 9 regimes x 12 repeats;
- no duplicate dataset/repeat/metric rows and no missing Kendall's W values;
- six prevalence-grid points in every Study B row;
- a four-data-source-family sensitivity matrix.

## Formal verification

The weighted soft-count MCC kernel has two exactly equivalent operational
parameterizations. For empirical prevalence $\pi$,

`pi0 = c_fn*pi / (c_fn*pi + c_fp*(1-pi))`.

The score identity holds within `2.5e-16`; inverse parameter recovery holds
within `2.7e-13`. All other reductions and range checks pass within `2.7e-16`.

## Cost-sensitive model selection

The cost-selection results are unchanged by the Study B correction. Brier has
the lowest mean selection regret (`0.0044`), followed by cs-SoftMCC (`0.0050`).
The nine-regime Friedman test is nonsignificant (`chi2=9.89`, `p=0.195`), and
no Holm-adjusted close-selector comparison supports cs-SoftMCC superiority.
Threshold-integrated decision-curve regret is also close: Brier `0.00050` and
cs-SoftMCC `0.00051`.

## Corrected prevalence-grid stability

The primary regime-block Friedman result is `chi2=25.029`, `p=0.0007498`
(`k=8`, `N=9`, Nemenyi `CD=3.500`). Mean Kendall's W is:

- SoftMCC: `0.919`
- cs-SoftMCC: `0.914`
- pi-MCC: `0.907`
- Brier: `0.881`
- F1@0.5: `0.870`
- MCC@0.5: `0.866`
- AUROC: `0.829`
- AUPRC: `0.779`

No Holm-adjusted comparison against pi-MCC is retained. The smallest adjusted
value is `0.137` for AUPRC.

## Data-source-family sensitivity

The nine regimes derive from four data-source families: breast cancer,
controlled synthetic data, credit-card fraud, and IoTID20. Giving each family
one block yields `chi2=9.083333`, `p=0.2467283187` (`k=8`, `N=4`). All
Holm-adjusted comparisons against pi-MCC equal `1.0`. Family-averaged W is
`0.918` for SoftMCC, `0.886` for cs-SoftMCC, and `0.872` for pi-MCC.

## Supported interpretation

The evidence supports one transparent class-weighted metric family with cost
and reference-prevalence interfaces. It does not support treating them as two
independent metrics, claiming a general model-selection advantage, or claiming
a prevalence-stability improvement that generalizes across data sources.
