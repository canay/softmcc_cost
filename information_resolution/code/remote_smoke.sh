#!/usr/bin/env bash
set -euo pipefail
: "${RUN_ROOT:?set RUN_ROOT to the experiments directory on the run host}"
run_root=${RUN_ROOT}/2026-09-04_codex_vps_information_resolution
cd "$run_root"
mkdir -p logs
exec > >(tee -a logs/remote_smoke_cli.log) 2>&1
date -Is
hostname
printf 'run=%s pid=%s cwd=%s\n' information_resolution_smoke "$$" "$PWD"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python3 src/test_information_resolution.py
set +e
nice -n 10 taskset -c 0-1 python3 src/run_information_resolution.py run --output smoke_interrupted --smoke --stop-after 2
smoke_rc=$?
set -e
test "$smoke_rc" -eq 75
cp smoke_interrupted/STATUS.json smoke_controlled_stop.json
nice -n 10 taskset -c 0-1 python3 src/run_information_resolution.py run --output smoke_interrupted --smoke --resume --dry-run
nice -n 10 taskset -c 0-1 python3 src/run_information_resolution.py run --output smoke_interrupted --smoke --resume
nice -n 10 taskset -c 0-1 python3 src/run_information_resolution.py run --output smoke_reference --smoke
python3 src/check_smoke.py
date -Is
