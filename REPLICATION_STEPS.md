# Replication steps

1. Create an environment from `requirements.txt` with Python 3.12.
2. Verify the theory layer without any download:
   `python code/scientific_redesign.py verify-theory --output verification/theory --project-root .`
3. For the full audit, run `code/scientific_redesign.py` against
   `config/scientific_redesign_20260826_v2.json`. The datasets are acquired from OpenML by the
   identifiers in that configuration; raw rows are not shipped here.
4. Reproduce the post-hoc safeguards with `code/posthoc_sensitivity_20260826.py`; compare the
   outputs against `results/posthoc_sensitivity_20260826_v2/` using its `SHA256SUMS.txt`.
5. Rebuild the manuscript figures with `code/generate_redesign_figures.py`.
6. For the resampling extension, read `information_resolution/STATUS.md` and
   `information_resolution/RUN_MANIFEST.json`; the descriptive outputs the manuscript reports are
   in `information_resolution/results/`, and the verification scripts that checked them are in
   `information_resolution/code/`.

Every tracked file in this repository is listed with its SHA-256 in `checksums.sha256`.
