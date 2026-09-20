# Datasets

Twelve public OpenML binary-classification datasets. The table is the one printed in the
manuscript; `n` is the dataset size, `features` the feature count and `prevalence` the positive
class share.

| Dataset | OpenML ID | n | Features | Prevalence |
|---|---|---|---|---|
| credit-g | 31 | 1,000 | 20 | 0.300 |
| diabetes | 37 | 768 | 8 | 0.349 |
| spambase | 44 | 4,601 | 57 | 0.394 |
| banknote-authentication | 1462 | 1,372 | 4 | 0.445 |
| phoneme | 1489 | 5,404 | 5 | 0.294 |
| qsar-biodeg | 1494 | 1,055 | 41 | 0.337 |
| ilpd | 1480 | 583 | 10 | 0.286 |
| wdbc | 1510 | 569 | 30 | 0.373 |
| pc1 | 1068 | 1,109 | 21 | 0.069 |
| kc1 | 1067 | 2,109 | 21 | 0.155 |
| mammography | 310 | 11,183 | 6 | 0.023 |
| churn | 40701 | 5,000 | 20 | 0.141 |

Raw rows are not redistributed here. The target orientation and the OpenML version were fixed in
the data manifest before execution; both are recorded in
`config/scientific_redesign_20260826_v2.json` and in the run manifest inside
`results/canonical_results_20260826.tar.gz`.
