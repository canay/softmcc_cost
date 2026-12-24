"""Hash-bound empirical-population information-resolution experiment.

No retraining or manuscript mutation. Population score rows come from the
accepted v2 run. Sample counts preserve paired model dependence and support
independent recalculation. All scientific parameters are in configs/design.json.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from fractions import Fraction as F

import numpy as np
import pandas as pd
import psutil

METHODS = ["oracle_profile", "sample_profile", "profile_confidence", "profile_plus_tails"]
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def append_event(path, obj):
    with Path(path).open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def panels(cfg):
    return ["synthetic"] + [f"d{d}_s{s}" for d in cfg["datasets"] for s in cfg["seeds"]]


def smoke_panels(cfg):
    return ["synthetic", f"d{cfg['datasets'][0]}_s{cfg['seeds'][0]}",
            f"d{cfg['datasets'][1]}_s{cfg['seeds'][0]}"]


def prepare():
    """Read-only input inspection and a new immutable admission manifest."""
    cfg = read_json(ROOT / "configs/design.json")
    source = PROJECT / cfg["source_run"]
    assert digest(source / "locked_config.json") == cfg["source_config_sha256"]
    old = read_json(source / "locked_config.json")
    assert cfg["datasets"] == old["datasets"] and cfg["seeds"] == old["seeds"]
    assert cfg["models"] == list(old["models"])
    inputs = {}
    for panel in panels(cfg)[1:]:
        for model in cfg["models"]:
            unit = source / "shards" / f"{panel}_{model}"
            rec = read_json(unit / "checkpoint_record.json")
            assert rec["meta"]["status"] in ("complete", "complete_with_cell_failures")
            path = unit / "predictions.csv"
            observed = digest(path)
            assert observed == rec["sha256"]["predictions.csv"].lower()
            inputs[path.relative_to(PROJECT).as_posix()] = {
                "sha256": observed, "bytes": path.stat().st_size,
                "rows": rec["meta"]["prediction_rows"],
                "checkpoint_sha256": digest(unit / "checkpoint_record.json")}
    out = ROOT / "input_manifest.json"
    if out.exists():
        assert read_json(out)["inputs"] == inputs, "Existing input freeze differs"
    else:
        atomic_json(out, {"created_at": now(), "source_run": cfg["source_run"], "inputs": inputs})
    print(json.dumps({"status": "PASS", "inputs": len(inputs), "sha256": digest(out)}))


def freeze():
    paths = [ROOT / "configs/design.json", ROOT / "input_manifest.json",
             PROJECT / "MD/02_design/information_resolution_protocol_20260904.md",
             PROJECT / "MD/01_literature/closest_prior_work_20260904.md"]
    paths += sorted((ROOT / "src").glob("*.py"))
    paths += sorted(ROOT.glob("*.sh"))
    bound = {p.relative_to(PROJECT).as_posix(): digest(p) for p in paths}
    out = ROOT / "admission_freeze.json"
    if out.exists():
        assert read_json(out)["files"] == bound, "Do not overwrite an existing freeze"
    else:
        atomic_json(out, {"created_at": now(), "status": "FROZEN_BEFORE_RUN", "files": bound})
    print(json.dumps({"status": "PASS", "files": len(bound), "sha256": digest(out)}))


def verify_freeze():
    frozen = read_json(ROOT / "admission_freeze.json")
    for relative, sha in frozen["files"].items():
        assert digest(PROJECT / relative) == sha, f"Frozen input drift: {relative}"
    return digest(ROOT / "admission_freeze.json")


def synthetic_population():
    # Independent conditional coupling preserves both calibrated marginal laws.
    pa, wa = [F(1, 5), F(4, 5)], [F(1, 2), F(1, 2)]
    pb, wb = [F(0), F(1, 2), F(1)], [F(9, 50), F(16, 25), F(9, 50)]
    for support, weights, expected_error in [(pa, wa, F(1, 5)), (pb, wb, F(8, 25))]:
        assert sum(p*w for p, w in zip(support, weights)) == F(1, 2)
        assert sum(p*(1-p)*w for p, w in zip(support, weights)) == F(4, 25)
        assert sum(min(p, 1-p)*w for p, w in zip(support, weights)) == expected_error
        assert sum(p*p*w for p, w in zip(support, weights))/F(1,2) == F(17,25)
    matrices, probabilities = [], []
    for y in [0, 1]:
        rows, probs = [], []
        for a, wa0 in zip(pa, wa):
            for b, wb0 in zip(pb, wb):
                w = wa0 * (a if y else 1-a) * 2 * wb0 * (b if y else 1-b) * 2
                if w:
                    rows.append([float(a), float(b), float(y), 0.5])
                    probs.append(float(w))
        assert math.isclose(sum(probs), 1.0)
        matrices.append(np.array(rows))
        probabilities.append(np.array(probs))
    return matrices[0], matrices[1], probabilities[0], probabilities[1], {
        "unit_id": "synthetic", "data_id": -1, "seed": 0, "source_prevalence": 0.5,
        "columns": ["calibrated_two_atom", "calibrated_three_atom", "perfect", "constant_half"],
        "population_kind": "exact_finite_joint_law", "input_hashes": {}}


def population(panel, cfg):
    if panel == "synthetic":
        return synthetic_population()
    data_id, seed = (int(x[1:]) for x in panel.split("_"))
    inputs = read_json(ROOT / "input_manifest.json")["inputs"]
    cols, ys, identities, hashes = [], None, [], {}
    source = PROJECT / cfg["source_run"]
    for model in cfg["models"]:
        path = source / "shards" / f"{panel}_{model}" / "predictions.csv"
        relative = path.relative_to(PROJECT).as_posix()
        sha = digest(path)
        assert sha == inputs[relative]["sha256"]
        frame = pd.read_csv(path, float_precision="round_trip")
        assert len(frame) == inputs[relative]["rows"]
        assert set(frame.data_id) == {data_id} and set(frame.seed) == {seed}
        hashes[relative] = sha
        assert "raw" in set(frame.calibration)
        for cal in cfg["calibrations"]:
            cell = frame[frame.calibration == cal].sort_values("source_index")
            if cell.empty:
                continue  # Existing failure, fixed before this study.
            assert not cell.source_index.duplicated().any()
            current_y = cell[["source_index", "y"]].to_numpy(dtype=np.int64)
            if ys is None:
                ys = current_y
            assert np.array_equal(current_y, ys), "Unpaired evaluation rows"
            values = cell.p.to_numpy()
            assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
            cols.append(values)
            identities.append(model + ":" + cal)
    mat = np.column_stack(cols)
    y = ys[:, 1]
    p0, p1 = mat[y == 0], mat[y == 1]
    assert len(p0) and len(p1)
    return p0, p1, np.full(len(p0), 1/len(p0)), np.full(len(p1), 1/len(p1)), {
        "unit_id": panel, "data_id": data_id, "seed": seed,
        "source_prevalence": float(y.mean()), "columns": identities,
        "population_kind": "conditional_empirical_population",
        "evaluation_indices": ys[:, 0].tolist(), "input_hashes": hashes,
        "unavailable_columns": sorted(set(m+":"+c for m in cfg["models"] for c in cfg["calibrations"]) - set(identities))}


def mean_tail_bounds(a_low, a_high, b_low, b_high, thresholds):
    t = np.asarray(thresholds)
    return (np.maximum(0, 1-a_high[..., None]/t),
            np.minimum(1, (1-a_low[..., None])/(1-t)),
            np.maximum(0, (b_low[..., None]-t)/(1-t)),
            np.minimum(1, b_high[..., None]/t))


def summarize_sets(bounds, truth_fnr, truth_fpr, prevalences, thresholds):
    """Output dimensions: replicate, prevalence, cost, threshold."""
    fnl, fnu, fpl, fpu = bounds
    rep, model_count, nt = fnl.shape
    width = np.empty((rep, len(prevalences), 2, nt))
    cert = np.empty_like(width)
    false_cert = np.empty_like(width)
    coverage = np.empty((rep, len(prevalences), 2), dtype=bool)
    pair_i, pair_j = np.triu_indices(model_count, 1)
    for qi, q in enumerate(prevalences):
        for ci in range(2):
            cfn = np.ones(nt) if ci == 0 else 1-np.array(thresholds)
            cfp = np.ones(nt) if ci == 0 else np.array(thresholds)
            low = q*cfn*fnl + (1-q)*cfp*fpl
            high = q*cfn*fnu + (1-q)*cfp*fpu
            true = q*cfn*truth_fnr + (1-q)*cfp*truth_fpr
            assert np.all(low <= high + 1e-12)
            width[:, qi, ci] = (high-low).mean(axis=1)
            coverage[:, qi, ci] = ((low <= true+1e-12) & (high >= true-1e-12)).all(axis=(1, 2))
            ij = high[:, pair_i] < low[:, pair_j]-1e-12
            ji = high[:, pair_j] < low[:, pair_i]-1e-12
            cert[:, qi, ci] = (ij | ji).mean(axis=1)
            bad = (ij & (true[pair_i] >= true[pair_j]-1e-12)) | (ji & (true[pair_j] >= true[pair_i]-1e-12))
            false_cert[:, qi, ci] = bad.mean(axis=1)
    return width, cert, false_cert, coverage


def compute(panel, attempt, exercise_liveness=0):
    start = time.monotonic()
    cfg = read_json(ROOT / "configs/design.json")
    freeze_sha = verify_freeze()
    p0, p1, w0, w1, meta = population(panel, cfg)
    t = np.array(cfg["thresholds"])
    fn = (p1[..., None] < t).astype(float)
    fp = (p0[..., None] >= t).astype(float)
    a, b = w1 @ p1, w0 @ p0
    tf = np.einsum("n,nmt->mt", w1, fn)
    tp = np.einsum("n,nmt->mt", w0, fp)
    rep, sizes = cfg["replicates"], cfg["sample_sizes"]
    m = p0.shape[1]
    q = [meta["source_prevalence"]] + cfg["target_prevalences"]
    all_c0, all_c1, ah, bh, fh, ph = [], [], [], [], [], []
    widths, certs, wrongs, coverages, epsilons = [], [], [], [], []
    for n in sizes:
        n1 = max(1, min(n-1, math.floor(n*meta["source_prevalence"])))
        n0 = n-n1
        generator = np.random.default_rng(np.random.SeedSequence([cfg["analysis_seed"], meta["data_id"]+1, meta["seed"], n]))
        c0 = generator.multinomial(n0, w0, size=rep).astype(np.int32)
        c1 = generator.multinomial(n1, w1, size=rep).astype(np.int32)
        aa, bb = (c1 @ p1)/n1, (c0 @ p0)/n0
        ff = (c1 @ fn.reshape(len(p1), -1)).reshape(rep, m, len(t))/n1
        pp = (c0 @ fp.reshape(len(p0), -1)).reshape(rep, m, len(t))/n0
        e0 = math.sqrt(math.log(4*cfg["family_size"]/cfg["alpha"])/(2*n0))
        e1 = math.sqrt(math.log(4*cfg["family_size"]/cfg["alpha"])/(2*n1))
        oracle = tuple(np.broadcast_to(v, (rep, m, len(t))) for v in mean_tail_bounds(a, a, b, b, t))
        plugin = mean_tail_bounds(aa, aa, bb, bb, t)
        mean_ci = mean_tail_bounds(np.maximum(0, aa-e1), np.minimum(1, aa+e1),
                                   np.maximum(0, bb-e0), np.minimum(1, bb+e0), t)
        tail_ci = (np.maximum(mean_ci[0], np.maximum(0, ff-e1)),
                   np.minimum(mean_ci[1], np.minimum(1, ff+e1)),
                   np.maximum(mean_ci[2], np.maximum(0, pp-e0)),
                   np.minimum(mean_ci[3], np.minimum(1, pp+e0)))
        assert np.all(plugin[0] <= ff+1e-12) and np.all(plugin[1] >= ff-1e-12)
        assert np.all(plugin[2] <= pp+1e-12) and np.all(plugin[3] >= pp-1e-12)
        values = [summarize_sets(s, tf, tp, q, t) for s in [oracle, plugin, mean_ci, tail_ci]]
        widths.append(np.stack([x[0] for x in values], axis=1))
        certs.append(np.stack([x[1] for x in values], axis=1))
        wrongs.append(np.stack([x[2] for x in values], axis=1))
        coverages.append(np.stack([x[3] for x in values], axis=1))
        all_c0.append(c0); all_c1.append(c1)
        ah.append(aa); bh.append(bb); fh.append(ff); ph.append(pp)
        epsilons.append([e0,e1])
    # Engineering smoke only: real CPU work lets the external sampler observe
    # in-flight descendant CPU twice. It produces no scientific output.
    until = time.monotonic() + exercise_liveness
    while time.monotonic() < until:
        v = np.arange(10000, dtype=float)
        np.dot(v, v)
    attempt = Path(attempt)
    atomic_npz(attempt / "population.npz", p0=p0, p1=p1, w0=w0, w1=w1, a=a, b=b, fnr=tf, fpr=tp)
    atomic_npz(attempt / "sample_counts.npz", c0=np.stack(all_c0), c1=np.stack(all_c1))
    atomic_npz(attempt / "sample_estimates.npz", a=np.stack(ah), b=np.stack(bh), fnr=np.stack(fh), fpr=np.stack(ph), epsilon=np.array(epsilons))
    atomic_npz(attempt / "outcomes.npz", width=np.stack(widths), certified=np.stack(certs), wrong=np.stack(wrongs), family_covered=np.stack(coverages))
    meta.update({"sample_sizes": sizes, "replicates": rep, "thresholds": t.tolist(),
                 "prevalences": q, "methods": METHODS, "freeze_sha256": freeze_sha,
                 "zero_profile_columns": [meta["columns"][j] for j in range(m) if a[j] == b[j]],
                 "zero_profile_scope": "two means retained; common mean is extra information at a=b",
                 "array_dimension_order": "sample_size,replicate,method,prevalence,cost,threshold (coverage omits threshold)",
                 "elapsed_seconds": time.monotonic()-start})
    atomic_json(attempt / "metadata.json", meta)
    return {"elapsed_seconds": meta["elapsed_seconds"], "model_count": m,
            "outputs": {p.name: digest(p) for p in attempt.iterdir() if p.suffix in (".json", ".npz") and p.name != "attempt_status.json"}}


def validate_attempt(path, frozen):
    record = read_json(path / "completed.json")
    assert record["status"] == "completed" and record["exit_code"] == 0
    assert record["freeze_sha256"] == frozen
    for name, sha in record["outputs"].items():
        assert digest(path / name) == sha
    cfg = read_json(ROOT / "configs/design.json")
    k, r = len(cfg["sample_sizes"]), cfg["replicates"]
    with np.load(path / "outcomes.npz", allow_pickle=False) as arr:
        assert arr["width"].shape == (k,r,4,4,2,9)
        for name in arr.files:
            assert np.isfinite(arr[name]).all()
    with np.load(path / "sample_counts.npz", allow_pickle=False) as arr:
        assert arr["c0"].shape[:2] == (k,r) and arr["c1"].shape[:2] == (k,r)
        assert (arr["c0"] >= 0).all() and (arr["c1"] >= 0).all()
        for i,n in enumerate(cfg["sample_sizes"]):
            assert ((arr["c0"][i].sum(axis=1) + arr["c1"][i].sum(axis=1)) == n).all()
    return record


def valid_attempt(out, panel, frozen):
    paths = sorted((out / "units" / panel).glob("attempt_*/completed.json"), reverse=True)
    if not paths:
        return None
    # Never silently prefer older success after a corrupted newer completion.
    path = paths[0].parent
    try:
        validate_attempt(path, frozen)
        return path
    except (AssertionError, OSError, ValueError, KeyError):
        return None


def notify(out, message):
    tool = shutil.which("mesaj")
    if not tool:
        append_event(out / "journal.jsonl", {"at":now(), "notification":"unavailable", "message":message})
        return
    try:
        result = subprocess.run([tool, "softmcc_cost " + message], capture_output=True, timeout=5)
        append_event(out / "journal.jsonl", {"at":now(), "notification_exit":result.returncode, "message":message})
    except Exception as exc:
        append_event(out / "journal.jsonl", {"at":now(), "notification_error":str(exc), "message":message})


def run(args):
    cfg = read_json(ROOT / "configs/design.json")
    frozen = verify_freeze()
    assert platform.system() == "Linux" and platform.python_version() == "3.12.3", "Canonical run requires Linux Python 3.12.3"
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(out).free/2**30 >= cfg["minimum_disk_gib"]
    assert psutil.virtual_memory().available/2**30 >= cfg["minimum_available_ram_gib"]
    plan = smoke_panels(cfg) if args.smoke else panels(cfg)
    prior = {p:valid_attempt(out, p, frozen) for p in plan}
    if args.dry_run:
        print(json.dumps({"planned":len(plan), "validated_reuse":[p for p in plan if prior[p]], "pending":[p for p in plan if not prior[p]]}))
        return 0
    if any(prior.values()) and not args.resume:
        raise RuntimeError("Existing completion requires --resume")
    lock = out / "supervisor.lock.json"
    if lock.exists():
        saved = read_json(lock)
        try:
            proc = psutil.Process(saved["pid"])
            alive = abs(proc.create_time()-saved["process_create_time"]) < 1
        except psutil.NoSuchProcess:
            alive = False
        if alive:
            raise RuntimeError("Supervisor already alive")
        os.replace(lock, out / f"supervisor.stale.{time.time_ns()}.json")
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"pid":os.getpid(), "process_create_time":psutil.Process().create_time()}, stream)
    start, started = time.monotonic(), now()
    completed, reused = [], []
    child = None
    last_checkpoint = None
    environment = {"at":started,"host":platform.node(),"os":platform.platform(),"architecture":platform.machine(),
                   "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"psutil":psutil.__version__,
                   "pid":os.getpid(),"affinity":psutil.Process().cpu_affinity(),"disk_free_bytes":shutil.disk_usage(out).free,
                   "ram_available_bytes":psutil.virtual_memory().available,"command":sys.argv,"smoke":args.smoke}
    atomic_json(out / f"environment.{time.time_ns()}.json", environment)
    def status(state, code, **extra):
        atomic_json(out / "STATUS.json", {"status":state,"exit_code":code,"updated_at":now(),"started_at":started,
                    "run_id":cfg["run_id"],"smoke":args.smoke,"pid":os.getpid(),"freeze_sha256":frozen,
                    "planned_atomic_units":len(plan),"completed_atomic_units":len(completed),
                    "completed_unit_ids":completed,"skipped_validated":reused,"elapsed_seconds":time.monotonic()-start, **extra})
    def signal_handler(signum, frame):
        raise InterruptedError(f"signal {signum}")
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    code, final_state = 1, "FAILED"
    try:
        status("RUNNING", None)
        notify(out, f"STARTED {args.output} {platform.node()} PID {os.getpid()} units {len(plan)}")
        for panel in plan:
            assert shutil.disk_usage(out).free/2**30 >= cfg["minimum_disk_gib"]
            assert psutil.virtual_memory().available/2**30 >= cfg["minimum_available_ram_gib"]
            if prior[panel] is not None:
                completed.append(panel); reused.append(panel)
                append_event(out / "journal.jsonl", {"at":now(),"unit_id":panel,"status":"skipped_validated","path":str(prior[panel])})
                continue
            unitroot = out / "units" / panel
            unitroot.mkdir(parents=True, exist_ok=True)
            attempt = unitroot / f"attempt_{len(list(unitroot.glob('attempt_*')))+1:03d}"
            attempt.mkdir()
            attempt_id = attempt.name
            unitstart, unitat = time.monotonic(), now()
            base = {"unit_id":panel,"run_id":cfg["run_id"],"attempt_id":attempt_id,"freeze_sha256":frozen,"started_at":unitat}
            atomic_json(attempt / "attempt_status.json", {**base,"status":"running"})
            if args.stop_after and len(completed) >= args.stop_after:
                atomic_json(attempt / "attempt_status.json", {**base,"status":"cancelled","reason":"controlled_interruption_smoke","exit_code":75})
                final_state, code = "CONTROLLED_STOP", 75
                break
            command = [sys.executable, str(Path(__file__).resolve()), "worker", "--panel",panel,"--attempt",str(attempt)]
            if args.smoke:
                command += ["--exercise-liveness","6"]
            with (attempt / "worker.log").open("wb") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                append_event(out / "journal.jsonl", {**base,"at":now(),"worker_pid":child.pid,"command":command})
                interval = 2 if args.smoke else cfg["heartbeat_seconds"]
                while child.poll() is None:
                    elapsed = time.monotonic()-unitstart
                    if elapsed > cfg["per_unit_timeout_seconds"] or time.monotonic()-start > cfg["whole_run_timeout_seconds"]:
                        raise TimeoutError(panel)
                    try:
                        worker = psutil.Process(child.pid)
                        tree = [worker] + worker.children(recursive=True)
                        sampled, cpu, rss = [], 0.0, 0
                        for proc in tree:
                            try:
                                times = proc.cpu_times()
                                cpu += times.user + times.system
                                rss += proc.memory_info().rss
                                sampled.append(proc.pid)
                            except psutil.NoSuchProcess:
                                pass
                        hb = {"timestamp":now(),"run_id":cfg["run_id"],"unit_id":panel,"attempt_id":attempt_id,
                              "pid":child.pid,"wrapper_pid":os.getpid(),"phase":"compute" if not args.smoke else "compute_and_liveness_smoke",
                              "phase_started_at":unitat,"unit_elapsed_seconds":elapsed,"completed_atomic_units":len(completed),
                              "planned_atomic_units":len(plan),"last_durable_checkpoint_at":last_checkpoint,
                              "sampled_pids":sampled,"process_tree_cpu_seconds":cpu,"process_tree_rss_bytes":rss,
                              "wrapper_cpu_seconds":sum(psutil.Process().cpu_times()[:2])}
                        append_event(out / "heartbeat.jsonl",hb)
                        status("RUNNING",None,active_unit=panel,active_worker_pid=child.pid,last_heartbeat=hb["timestamp"])
                    except psutil.NoSuchProcess:
                        pass
                    try:
                        child.wait(timeout=interval)
                    except subprocess.TimeoutExpired:
                        pass
                rc = child.returncode
                child = None
            if rc != 0:
                atomic_json(attempt / "attempt_status.json", {**base,"status":"failed","exit_code":rc,"ended_at":now()})
                raise RuntimeError(f"worker {panel} exited {rc}")
            validate_attempt(attempt, frozen)
            atomic_json(attempt / "attempt_status.json", {**base,"status":"completed","exit_code":0,"ended_at":now()})
            completed.append(panel)
            last_checkpoint = now()
            append_event(out / "journal.jsonl", {**base,"at":last_checkpoint,"status":"completed","path":str(attempt)})
            status("RUNNING",None)
            print(f"completed {len(completed)}/{len(plan)} {panel}", flush=True)
            if len(completed) % 30 == 0:
                notify(out, f"MILESTONE {args.output} {len(completed)}/{len(plan)}")
        else:
            final_state, code = "COMPLETED", 0
    except TimeoutError:
        final_state, code = "TIMED_OUT", 124
        traceback.print_exc()
    except InterruptedError:
        final_state, code = "TERMINATED", 143
        traceback.print_exc()
    except Exception:
        traceback.print_exc()
    finally:
        if child is not None and child.poll() is None:
            # Only this supervisor's own worker tree is touched.
            descendants = psutil.Process(child.pid).children(recursive=True)
            child.terminate()
            for proc in descendants:
                try: proc.terminate()
                except psutil.NoSuchProcess: pass
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        if final_state in ("FAILED", "TIMED_OUT", "TERMINATED") and 'attempt' in locals():
            atomic_json(attempt / "attempt_status.json", {**base,"status":final_state.lower(),"exit_code":code,"ended_at":now()})
        status(final_state,code)
        notify(out, f"{final_state} {args.output} {len(completed)}/{len(plan)} rc {code}")
        # The lock is our own disposable coordination file; retain it as history.
        os.replace(lock, out / f"supervisor.closed.{time.time_ns()}.json")
    return code


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command",required=True)
    sub.add_parser("prepare"); sub.add_parser("freeze")
    worker = sub.add_parser("worker")
    worker.add_argument("--panel",required=True); worker.add_argument("--attempt",required=True)
    worker.add_argument("--exercise-liveness",type=float,default=0)
    runp = sub.add_parser("run")
    runp.add_argument("--output",default="main"); runp.add_argument("--resume",action="store_true")
    runp.add_argument("--smoke",action="store_true"); runp.add_argument("--stop-after",type=int,default=0)
    runp.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    if args.command == "prepare": prepare(); return 0
    if args.command == "freeze": freeze(); return 0
    if args.command == "run": return run(args)
    if args.command == "worker":
        started = now()
        details = compute(args.panel,args.attempt,args.exercise_liveness)
        atomic_json(Path(args.attempt) / "completed.json", {"status":"completed","exit_code":0,"started_at":started,
                    "completed_at":now(),"unit_id":args.panel,"attempt_id":Path(args.attempt).name,
                    "run_id":read_json(ROOT / "configs/design.json")["run_id"],"pid":os.getpid(),
                    "freeze_sha256":digest(ROOT / "admission_freeze.json"), **details})
        return 0


if __name__ == "__main__":
    sys.exit(main())
