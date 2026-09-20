#!/usr/bin/env bash
set -euo pipefail
: "${RUN_ROOT:?set RUN_ROOT to the experiments directory on the run host}"
run_root=${RUN_ROOT}/2026-09-04_codex_vps_information_resolution
cd "$run_root"
mkdir -p logs
exec > >(tee -a logs/remote_main_cli.log) 2>&1
phase=preflight
finish() {
  result=$?
  printf '{"phase":"%s","exit_code":%s,"ended_at":"%s"}\n' "$phase" "$result" "$(date -Is)" > pipeline_terminal.json
  if [ "$result" -ne 0 ]; then
    timeout 5 mesaj "softmcc_cost information_resolution ${phase}_FAILED rc=$result; see logs/remote_main_cli.log" || true
  fi
}
trap finish EXIT
date -Is
printf 'run=%s pid=%s cwd=%s\n' information_resolution_main "$$" "$PWD"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python3 src/check_smoke.py
phase=COMPUTE
nice -n 10 taskset -c 0-1 python3 src/run_information_resolution.py run --output main
phase=ANALYSIS
nice -n 10 taskset -c 0-1 python3 src/aggregate_information_resolution.py --output main
phase=INDEPENDENT_VERIFICATION
nice -n 10 taskset -c 0-1 python3 src/verify_saved_evidence.py --output main
phase=COMPLETE
timeout 5 mesaj 'softmcc_cost information_resolution compute and independent verification complete; local parity pending' || true
date -Is
