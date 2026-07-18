# Artifact Boundary

Evidence:
- The package contains the adopted baseline, the corrected composite result
  line, and close-selector/calibration diagnostics.
- Durable run metadata and stdout/stderr logs are copied under `logs/`.
- Dataset and split manifests, including the corrected Study B split manifest,
  are copied under `data_sample/manifests/`.

Inference:
- Reviewers can verify the reported result summaries and empirical plots, the exact formal map,
  the Study B split, and unchanged-baseline hashes without receiving raw
  third-party data rows.
- A complete refit rerun requires the original raw/cached datasets and license
  compliance outside this package.

Interpretation:
- The package is the public replication repository at
  `https://github.com/canay/softmcc_cost`. It intentionally excludes manuscript,
  bibliography, compiled-paper, submission, and internal workflow files.
