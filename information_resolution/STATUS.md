# Information-resolution extension

## Current closure — COMPLETED_VERIFIED

2026-09-04: 121/121 units complete; independent numerical and primary/C1/C2
recalculation PASS; local archive/raw/source parity PASS. Both prespecified
criteria pass. All owned VPS processes exited. Do not relaunch the experiment.
Canonical evidence is under local_recovery_20260904/, with the byte-identical
decision_independent_recompute.json at its root for correct relative binding.
Run-root local_parity_20260904.json and binding_layout_verification_20260904.json
verify the recovery. Original analysis143/cached recovery0 records are intact;
no frozen math or output was overwritten. Full report:
MD/04_analysis/information_resolution_results_20260904.md. New science has not
been integrated into the manuscript. The earlier running notes below are
historical; title/abstract/Fig1, all old results and public repository unchanged.

## Historical launch record

Tool: Codex. Date: 2026-09-04. Paper: softmcc_cost.
Project root: C:/DOCS/AKADEMIK/CALISMALAR/60_GONDERILDI/SCI-softmcc_cost.
Run slug: information_resolution.
Local folder: experiments/2026-09-04_codex_vps_information_resolution.
Remote folder: <run-root>/2026-09-04_codex_vps_information_resolution.

State at 2026-09-04 13:03 TRT: RUNNING on VPS, wrapper PID 891876,
supervisor PID 891958; 12/121 completed at live check. Script src/run_information_resolution.py
uses configs/design.json. 121 panels, 200 replicates, five sample sizes, two CPU
cores, no GPU. Source predictions are hash-bound; no training or public release.
Measured first twelve panels 29.4 seconds; provisional main ETA 5–10 minutes,
plus verification and sync. Durability smoke and frozen hash check passed.
Read main/STATUS.json before any retry. Raw outputs are not manuscript evidence before local
parity and independent numeric verification.

Commands: remote_smoke.sh, then remote_main.sh; the latter requires the former's
PASS, computes, reduces saved output and independently verifies saved counts.
State/heartbeat: main/STATUS.json, main/heartbeat.jsonl. Logs: logs/.

Final G07 also requires bound decision-level recalculation. The frozen numeric
verifier alone lacks the new central raw_input_digest/verified_artifacts fields.
Add a separate decision auditor; do not hotpatch frozen production code.
