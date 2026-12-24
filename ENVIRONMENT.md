# Environment

| Part | Date | Platform and versions as recorded |
|---|---|---|
| Main audit, negative controls, post-hoc checks | 26 August 2026 | Linux; Python 3.12.3, NumPy 2.4.6, pandas 3.0.3, SciPy 1.17.1, scikit-learn 1.9.0, SymPy 1.14.0 |
| Information-resolution experiment | 4 September 2026 | Linux on aarch64, two processor cores; Python 3.12.3, NumPy 2.4.6, pandas 3.0.3, psutil 7.2.2 |
| Check of the bands in all cells, near-matched pairs, regime map | 21 September 2026 | Windows on x86-64; Python 3.12.7; library versions were not recorded |
| Displacement of the supremum locations | 28 September 2026 | Windows on x86-64; Python 3.12, NumPy 2.5.2 |
| Counts | 23 December 2026 | Windows on x86-64; versions were not recorded |

`requirements.txt` gives the versions of the first two parts and Matplotlib 3.11.1 for the figures.

The scripts of this repository were run again on 24 December 2026 on Windows (x86-64) with Python 3.12.12, NumPy 2.3.5,
pandas 2.3.3, SciPy 1.18.0, scikit-learn 1.9.0, SymPy 1.14.0, Matplotlib 3.11.1 and psutil 7.1.3. The model fits were not
repeated.

The SHA-256 value of the locked configuration begins with `87F27BFF`, that of the script used for the model fits
(`code/scientific_redesign_fit_20260826.py`) with `F82B4DCA`, and that of the final aggregation script
(`code/scientific_redesign.py`) with `8BCA2F9C`. The complete values are in `checksums.sha256`, in the run manifest inside
`results/canonical_results_20260826.tar.gz` and in `results/posthoc_sensitivity_20260826_v2/SHA256SUMS.txt`.
