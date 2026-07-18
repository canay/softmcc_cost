# Resource Report

- execution route: local CPU, same Miniforge environment as the adopted 2026-06-22 evidence line
- platform: Windows 11 (`Windows-11-10.0.26200-SP0`, AMD64)
- logical cores visible to Python: 8
- Python: 3.12.12 (conda-forge build)
- NumPy: 2.4.6
- pandas: 2.2.3
- SciPy: 1.16.3
- scikit-learn: 1.8.0
- Matplotlib: 3.10.7
- wall-clock interval: 2026-07-17 05:08:44--05:45:23 UTC (about 36.7 minutes)
- GPU: not requested or used by the experiment protocol
- explicit RAM limit / peak-memory instrumentation: not configured; no value is inferred
- explicit worker/thread cap: not configured; no value is inferred

Nine fit logs contain the same non-fatal joblib warning that physical-core
detection returned zero and logical-core detection was used instead. All 15
logged commands nevertheless ended with exit code 0; the warning is preserved
in the immutable stderr logs.
