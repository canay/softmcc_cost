# Information-resolution experiment: status

The experiment ran on 4 September 2026 on a Linux host and is complete. All 121 units finished, namely 120 panels (12
datasets, ten splits) and one synthetic panel. Both criteria that were fixed before the run are met.

- `config/design.json` holds the design, and `admission_freeze.json` lists the files that were fixed before the run.
- The first reduction of the outputs was stopped, because it decompressed the same arrays again at every access. It was
  finished from the same saved arrays with `code/aggregate_cached.py`, which reads each array once. No formula, seed,
  criterion or sample changed.
- An independent program recalculated all values from the saved samples: 78,538,680 comparisons with a largest difference of
  2.2e-15 (`verification/independent_verification.json`). A second one recalculated the primary results and both criteria
  (`verification/decision_independent_recompute.json`).
- `verification/local_parity_20260904.json` records that the copied files equal the files of the run.

`code/reproduce_panels.py` repeats the experiment from the files of this repository. Some records name documents of the study
archive that are not published.
