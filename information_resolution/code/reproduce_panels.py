"""Rerun the information-resolution experiment from the files of this repository.

    python information_resolution/code/reproduce_panels.py unpack
    python information_resolution/code/reproduce_panels.py run --jobs 4
    python information_resolution/code/reproduce_panels.py aggregate
    python information_resolution/code/reproduce_panels.py compare

This file was written for the repository and was not part of the original run. It holds no formula of the experiment:
every number comes from run_information_resolution.py, which was frozen before the run (SHA-256 in admission_freeze.json)
and is used unchanged. Three things differ from the original command line.

- The class-wise scores of a panel are read from inputs/panel_populations_20260904.tar.gz. The original run read them from
  720 prediction files of the main run, which are listed with their SHA-256 values in inputs/forecast_units_sha256.csv.
- The freeze check covers the frozen files that are published here.
- Panels can run in parallel and on any platform. The original run used Linux on aarch64 (ENVIRONMENT.md).

The sampled counts are the same as in the original run. Averages can differ in the last digits between platforms, so
"compare" uses the tolerance 1e-12. Everything is written to work/information_resolution, in the folder layout of the
original run. Set the environment variable SOFTMCC_WORK to use another folder than work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import shutil
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
BASE = CODE.parent
WORK = Path(os.environ.get("SOFTMCC_WORK", BASE.parent / "work")).resolve() / "information_resolution"
FROZEN = ("run_information_resolution.py", "test_information_resolution.py", "check_smoke.py", "verify_saved_evidence.py")
LAYOUT = {"configs/design.json": BASE / "config/design.json", "admission_freeze.json": BASE / "admission_freeze.json"}
LAYOUT.update({"src/" + name: CODE / name for name in FROZEN})
LAYOUT.update({"audit/" + name: CODE / name for name in ("aggregate_cached.py", "verify_saved_evidence_cached.py", "verify_decision.py")})


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def unpack():
    """Place the scripts and the published scores in the layout of the original run and check their SHA-256 values."""
    frozen = {name.split("/", 2)[2]: value for name, value in read_json(BASE / "admission_freeze.json")["files"].items()
              if name.startswith("experiments/")}
    bound = 0
    for place, source in LAYOUT.items():
        target = WORK / place
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if place in frozen:
            assert digest(target) == frozen[place], "differs from the frozen file: " + place
            bound += 1
    recorded = {item["path"]: item["sha256"] for item in read_json(BASE / "verification/raw_verification_manifest.json")["files"]}
    with tarfile.open(BASE / "inputs/panel_populations_20260904.tar.gz") as package:
        package.extractall(WORK / "stored", filter="data")
    units = sorted((WORK / "stored/main/units").iterdir())
    for unit in units:
        path = unit / "attempt_001/population.npz"
        assert digest(path) == recorded[path.relative_to(WORK / "stored").as_posix()], "differs from the original run: " + unit.name
    print("%d frozen files and the scores of %d panels agree with their recorded SHA-256 values" % (bound, len(units)))


def load_runner():
    """The frozen script as a module, with the published scores as its input."""
    sys.path.insert(0, str(WORK / "src"))
    import run_information_resolution as runner

    def population(panel, cfg):
        if panel == "synthetic":
            return runner.synthetic_population()
        folder = WORK / "stored/main/units" / panel / "attempt_001"
        meta = read_json(folder / "metadata.json")
        names = ("unit_id", "data_id", "seed", "source_prevalence", "columns", "population_kind", "evaluation_indices",
                 "input_hashes", "unavailable_columns")
        with np.load(folder / "population.npz", allow_pickle=False) as stored:
            return stored["p0"], stored["p1"], stored["w0"], stored["w1"], {name: meta[name] for name in names}

    runner.population = population
    runner.verify_freeze = lambda: runner.digest(runner.ROOT / "admission_freeze.json")
    return runner


def one(panel):
    """One panel through the worker command of the frozen script; a valid earlier result is kept."""
    runner = load_runner()
    frozen = runner.verify_freeze()
    if runner.valid_attempt(WORK / "main", panel, frozen):
        return panel, 0.0
    unit = WORK / "main/units" / panel
    attempt = unit / ("attempt_%03d" % (len(list(unit.glob("attempt_*"))) + 1))
    start = time.monotonic()
    sys.argv = ["run_information_resolution.py", "worker", "--panel", panel, "--attempt", str(attempt)]
    assert runner.main() == 0
    runner.validate_attempt(attempt, frozen)
    return panel, time.monotonic() - start


def run(selected, jobs):
    runner = load_runner()
    cfg = read_json(WORK / "configs/design.json")
    plan = runner.panels(cfg)
    chosen = selected or plan
    assert set(chosen) <= set(plan), "unknown panel"
    start = time.monotonic()
    with ProcessPoolExecutor(jobs) as pool:
        for number, (panel, seconds) in enumerate(pool.map(one, chosen), 1):
            print("%3d/%d %s %.1f s" % (number, len(chosen), panel, seconds), flush=True)
    done = [panel for panel in plan if list((WORK / "main/units" / panel).glob("attempt_*/completed.json"))]
    if len(done) == len(plan):
        runner.atomic_json(WORK / "main/STATUS.json", {"status": "COMPLETED", "exit_code": 0, "smoke": False,
                           "run_id": cfg["run_id"], "planned_atomic_units": len(plan), "completed_atomic_units": len(done),
                           "written_by": "reproduce_panels.py"})
    print("%d of %d panels are complete; this call took %.0f s" % (len(done), len(plan), time.monotonic() - start))


def aggregate():
    """The published reduction script on the rerun."""
    load_runner()
    sys.argv = ["aggregate_cached.py", "--output", "main"]
    runpy.run_path(str(WORK / "audit/aggregate_cached.py"), run_name="__main__")


def compare():
    """The rerun against the published results, tolerance 1e-12."""
    frame = pd.read_csv(WORK / "main/processed_outputs/panel_metrics.csv")
    base = frame[(frame.data_id != -1) & (frame.prevalence_role == "source") & (frame.cost == "symmetric") & (frame.threshold == .5)]
    metrics = ["width_mean", "certified_pair_fraction", "erroneous_pair_fraction", "family_coverage"]
    dataset = base.groupby(["sample_n", "method", "data_id"])[metrics].mean()
    keys = ["unit_id", "sample_n", "method", "prevalence_role", "prevalence", "cost"]
    tables = {"sample_size_summary.csv": dataset.groupby(["sample_n", "method"]).mean().reset_index(),
              "dataset_primary_absolute.csv": dataset.loc[3200].reset_index(),
              "dataset_primary.csv": pd.read_csv(WORK / "main/processed_outputs/dataset_primary.csv"),
              "family_coverage_mc_intervals.csv": frame.drop_duplicates(keys)[keys + ["family_coverage", "family_coverage_mc_se"]]}
    worst = {}
    for name, got in tables.items():
        want = pd.read_csv(BASE / "results" / name)[list(got.columns)]
        assert len(want) == len(got), name
        gap = 0.0
        for column in got.columns:
            new, old = got[column].to_numpy(), want[column].to_numpy()
            if got[column].dtype.kind in "if":
                gap = max(gap, float(np.abs(new - old).max()))
            else:
                assert (new == old).all(), (name, column)
        worst[name] = gap
        print("%-34s %6d rows, largest difference %.1e" % (name, len(got), gap))
    decision = read_json(WORK / "main/processed_outputs/decision.json")
    recorded = np.array(read_json(BASE / "verification/decision_independent_recompute.json")["bootstrap_95"])
    worst["intervals"] = float(np.abs(np.column_stack([decision["C1"]["bootstrap_95"], decision["C2"]["bootstrap_95"]]) - recorded).max())
    print("%-34s %6d ends, largest difference %.1e" % ("bootstrap intervals of the gains", 4, worst["intervals"]))
    assert max(worst.values()) < 1e-12, worst
    print("the rerun agrees with the published results")


def main():
    parser = argparse.ArgumentParser(description="Rerun the information-resolution experiment from this repository.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("unpack", help="place scripts and scores in the layout of the original run")
    again = commands.add_parser("run", help="compute the panels")
    again.add_argument("--jobs", type=int, default=1)
    again.add_argument("--panels", nargs="*", help="for example synthetic d31_s1729; default all 121")
    commands.add_parser("aggregate", help="reduce the panels to the result tables")
    commands.add_parser("compare", help="compare with the published results")
    args = parser.parse_args()
    if args.command == "run":
        run(args.panels, args.jobs)
    else:
        {"unpack": unpack, "aggregate": aggregate, "compare": compare}[args.command]()


if __name__ == "__main__":
    main()
