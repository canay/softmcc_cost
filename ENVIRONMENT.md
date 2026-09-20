# Environment

## Canonical main run

Python 3.12.3, NumPy 2.4.6, pandas 3.0.3, SciPy 1.17.1, scikit-learn 1.9.0, SymPy 1.14.0.

The locked configuration SHA-256 begins `87F27BFF`, the fit script hash begins `F82B4DCA`, and
the final aggregate script hash begins `8BCA2F9C`. Complete hashes are in the `SHA256SUMS.txt`
files inside `results/canonical_results_20260826.tar.gz` and in
`results/posthoc_sensitivity_20260826_v2/SHA256SUMS.txt`.

## Information-resolution extension

Linux on aarch64 with Python 3.12.3, NumPy 2.4.6 and pandas 3.0.3, with CPU affinity restricted
to two cores. Its run manifest and admission freeze are under `information_resolution/`.

`requirements.txt` pins the package versions recorded on the run host plus the plotting
dependency used locally. Workstation-specific paths and host labels are not published.
