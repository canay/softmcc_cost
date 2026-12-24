"""Prepares a full rerun of the main audit: python code/prepare_full_run.py

scientific_redesign.py records the SHA-256 values of ten design documents in its run manifest and stops if one of them is
missing. The documents are internal and are not published, and no computation reads them. This script writes a one-line
placeholder for each, so that a new run can start. The values of the original run are in run/RUN_MANIFEST.json inside
results/canonical_results_20260826.tar.gz.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("SOFTMCC_WORK", ROOT / "work")).resolve()

names = json.loads((ROOT / "config/scientific_redesign_20260826_v2.json").read_text(encoding="utf-8"))["design_files"]
for name in names:
    target = WORK / "design_files" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("Internal design document of the study, not published. Placeholder for a new run.\n", encoding="utf-8", newline="\n")
print("%d placeholders written; use --project-root %s" % (len(names), WORK / "design_files"))
