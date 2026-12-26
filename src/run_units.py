"""Fits the forecasts of one experiment and stores them. No rule, risk or comparison is computed here.

python run_units.py --config config.json --data <data folder> --out <run folder> [--workers N] [--threads N] [--only d1590_s1729,...] [--stop-after N] [--plan]

Unit: one dataset and one split seed. Steps of a unit: drop exact duplicate rows, stratified split into development, calibration, report and decision rows, fit the six
model families on the development rows, recalibrate on the calibration rows, round every score to four decimals, store the scores of the report and the decision rows.
Model families, hyperparameters, preprocessing and recalibration are those of the audit of 2026-08-26; the one change is a cap on the number of
one-hot columns of a categorical feature.

A finished unit is skipped when unit.json names the SHA-256 of the stored scores and of the code and configuration in use. Heartbeats go to heartbeat.jsonl, the state to progress.json.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING = 65535
FAMILIES = ("logistic_l2", "gaussian_nb", "knn_distance", "random_forest", "extra_trees", "hist_gradient_boosting")
TREATMENTS = ("raw", "sigmoid", "isotonic")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(path, text):
    tmp = path.with_name(path.name + ".tmp%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# models, preprocessing and recalibration of the audit
def fit_sigmoid(p_cal, y_cal):
    x = logit(np.clip(p_cal, 1e-12, 1.0 - 1e-12))

    def objective(theta):
        pred = np.clip(expit(theta[0] + theta[1] * x), 1e-15, 1.0 - 1e-15)
        return float(-np.mean(y_cal * np.log(pred) + (1.0 - y_cal) * np.log(1.0 - pred)) + 1e-8 * float(np.dot(theta, theta)))

    fit = minimize(objective, np.array([0.0, 1.0]), method="L-BFGS-B", bounds=[(-20.0, 20.0), (-20.0, 20.0)])
    if (not fit.success) or (not np.all(np.isfinite(fit.x))):
        raise RuntimeError("sigmoid calibration failed: %s" % fit.message)
    return float(fit.x[0]), float(fit.x[1])


def recalibrate(method, p_cal, y_cal, p):
    if method == "raw":
        return np.clip(p, 0.0, 1.0)
    if method == "sigmoid":
        a, b = fit_sigmoid(p_cal, y_cal)
        return np.clip(expit(a + b * logit(np.clip(p, 1e-12, 1.0 - 1e-12))), 0.0, 1.0)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    return np.clip(np.asarray(iso.fit(p_cal, y_cal).predict(p), dtype=float), 0.0, 1.0)


def model_for(name, params, seed, n_jobs):
    if name == "logistic_l2":
        return LogisticRegression(C=params["C"], max_iter=params["max_iter"], solver="lbfgs", random_state=seed)
    if name == "gaussian_nb":
        return GaussianNB()
    if name == "knn_distance":
        return KNeighborsClassifier(n_neighbors=params["n_neighbors"], weights=params["weights"], n_jobs=n_jobs)
    if name == "random_forest":
        return RandomForestClassifier(**params, n_jobs=n_jobs, random_state=seed, class_weight=None)
    if name == "extra_trees":
        return ExtraTreesClassifier(**params, n_jobs=n_jobs, random_state=seed, class_weight=None)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(**params, random_state=seed)
    raise ValueError(name)


def make_pipeline(x, model_name, model, max_categories):
    numeric = list(x.select_dtypes(include=[np.number, "bool"]).columns)
    categorical = [c for c in x.columns if c not in numeric]
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if model_name in {"logistic_l2", "gaussian_nb", "knn_distance"}:
        steps.append(("scale", StandardScaler()))
    parts = []
    if numeric:
        parts.append(("numeric", Pipeline(steps), numeric))
    if categorical:
        parts.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                               ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=max_categories, sparse_output=False))]), categorical))
    return Pipeline([("preprocess", ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)), ("model", model)])


# split
def sizes(n, cfg):
    s = {k: min(int(cfg["split"][k]["cap"]), int(np.floor(cfg["split"][k]["share"] * n))) for k in ("development", "calibration", "report")}
    s["decision"] = min(int(cfg["split"]["decision"]["cap"]), n - sum(s.values()))
    return s


def split(y, cfg, seed, did):
    """Stratified blocks of fixed size; within every block the rows are in random order, so a leading part of the report block is a smaller report sample."""
    g = np.random.default_rng([seed, did])
    s = sizes(len(y), cfg)
    pos, neg = g.permutation(np.flatnonzero(y == 1)), g.permutation(np.flatnonzero(y == 0))
    out, done, i = {}, 0, 0
    for k in ("development", "calibration", "report", "decision"):
        done += s[k]
        a = done * len(pos) // len(y)                 # positives in all blocks up to this one, so that rounding never asks for more rows than there are
        out[k] = g.permutation(np.concatenate([pos[i:a], neg[done - s[k] - i:done - a]]))
        i = a
        assert len(out[k]) == s[k]
    assert len(np.unique(np.concatenate(list(out.values())))) == sum(s.values()) <= len(y)
    return out


def run_unit(did, seed, cfg, data, out, threads, ident):
    warnings.filterwarnings("ignore")
    from threadpoolctl import threadpool_limits
    t0, name = time.time(), "d%d_s%d" % (did, seed)
    d = out / "units" / name
    d.mkdir(parents=True, exist_ok=True)
    b = pd.read_pickle(data / ("d%d.pkl" % did))
    x, y = b["x"].copy(), b["y"].astype(np.int8)
    keep = ~x.assign(_target_=y).duplicated().to_numpy()
    x, y = x[keep].reset_index(drop=True), y[keep]
    if len(y) < cfg["minimum_distinct_rows"]:
        raise ValueError("%s: %d distinct rows, below the limit" % (name, len(y)))
    if cfg.get("technical_label_permutation"):          # technical test of the pipeline on data whose results must not be seen yet
        y = np.random.default_rng([seed, did, 1]).permutation(y)
    rows = split(y, cfg, seed, did)
    P = {k: np.full((len(FAMILIES) * len(TREATMENTS), len(rows[k])), MISSING, np.uint16) for k in ("report", "decision")}
    log, times = [], {}
    with threadpool_limits(limits=threads):
        for m, family in enumerate(FAMILIES):
            t1 = time.time()
            pipe = make_pipeline(x.iloc[rows["development"]], family, model_for(family, cfg["models"][family], seed, threads), cfg["max_categories"])
            pipe.fit(x.iloc[rows["development"]], y[rows["development"]])
            if family in ("random_forest", "extra_trees"):
                pipe[-1].n_jobs = 1                       # threads would add the trees in a varying order, which can move the fourth decimal
            p = {k: np.asarray(pipe.predict_proba(x.iloc[rows[k]])[:, 1], dtype=float) for k in ("calibration", "report", "decision")}
            times[family] = round(time.time() - t1, 2)
            for c, method in enumerate(TREATMENTS):
                try:
                    q = {k: recalibrate(method, p["calibration"], y[rows["calibration"]].astype(float), p[k]) for k in ("report", "decision")}
                    assert all(np.isfinite(v).all() for v in q.values())
                except Exception as e:  # noqa: BLE001 - a failed calibrator is recorded and leaves its forecast missing
                    log.append({"family": family, "treatment": method, "detail": repr(e)})
                    continue
                for k in q:
                    P[k][3 * m + c] = np.rint(q[k] * 10000).astype(np.uint16)
    f = d / "scores.npz"
    tmp = d / ("scores.tmp%d.npz" % os.getpid())
    np.savez_compressed(tmp, y_report=y[rows["report"]].astype(np.uint8), y_decision=y[rows["decision"]].astype(np.uint8), p_report=P["report"], p_decision=P["decision"])
    os.replace(tmp, f)
    rec = {"unit": name, "status": "complete", "data_id": did, "seed": seed, "labels_permuted": bool(cfg.get("technical_label_permutation")), "rows_distinct": int(len(y)), "rows_dropped_as_duplicates": int((~keep).sum()), "sizes": {k: len(v) for k, v in rows.items()},
           "positives": {k: int(y[v].sum()) for k, v in rows.items()}, "row_index_sha256": {k: sha_bytes(np.asarray(v, np.int64).tobytes()) for k, v in rows.items()}, "calibration_failures": log,
           "seconds": round(time.time() - t0, 1), "seconds_by_family": times, "scores_sha256": sha(f), "scores_bytes": f.stat().st_size, "data_sha256": sha(data / ("d%d.pkl" % did)), "threads": threads, "pid": os.getpid(), "finished_at": now(), **ident}
    write(d / "unit.json", json.dumps(rec, indent=1) + "\n")
    return rec


def finished(out, name, ident):
    f, s = out / "units" / name / "unit.json", out / "units" / name / "scores.npz"
    if not (f.exists() and s.exists()):
        return None
    try:
        r = json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return None
    ok = r.get("status") == "complete" and all(r.get(k) == v for k, v in ident.items()) and r.get("scores_sha256") == sha(s)
    return r if ok else None


def tree_cpu():
    """CPU seconds of this process and its children, from /proc (Linux) or os.times()."""
    try:
        tick, total, pids = os.sysconf("SC_CLK_TCK"), 0.0, []
        parents, cpu = {}, {}
        for p in Path("/proc").iterdir():
            if p.name.isdigit():
                try:
                    a = (p / "stat").read_text().rsplit(")", 1)[1].split()
                except OSError:
                    continue
                parents[int(p.name)], cpu[int(p.name)] = int(a[1]), (int(a[11]) + int(a[12])) / tick
        todo = [os.getpid()]
        while todo:
            q = todo.pop()
            pids.append(q)
            total += cpu.get(q, 0.0)
            todo += [k for k, v in parents.items() if v == q]
        return round(total, 1), len(pids)
    except (OSError, AttributeError, ValueError):
        a = os.times()
        return round(a.user + a.system + a.children_user + a.children_system, 1), 1


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config", type=Path, required=True)
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--only", default="")
    a.add_argument("--stop-after", type=int, default=0, help="interruption test: kill the workers and leave after N new units")
    a.add_argument("--plan", action="store_true", help="print which units are kept and which would run")
    a = a.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    ident = {"code_sha256": sha(Path(__file__).resolve()), "config_sha256": sha(a.config)}
    units = [(int(d), int(s)) for d in cfg["datasets"] for s in cfg["seeds"]]
    if a.only:
        want = set(a.only.split(","))
        units = [u for u in units if "d%d_s%d" % u in want]
        assert len(units) == len(want), "unknown unit in --only"
    kept = [u for u in units if finished(a.out, "d%d_s%d" % u, ident)]
    todo = [u for u in units if u not in kept]
    print("planned %d, kept after validation %d, to run %d" % (len(units), len(kept), len(todo)), flush=True)
    if a.plan:
        print(json.dumps({"kept": ["d%d_s%d" % u for u in kept], "to_run": ["d%d_s%d" % u for u in todo]}))
        return 0
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(), "node": platform.node(), "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    with open(a.out / "run_journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "start", "at": now(), "planned": len(units), "kept": len(kept), "workers": a.workers, "threads": a.threads, "argv": sys.argv[1:], **env, **ident}) + "\n")
    state = {"done": len(kept), "failed": {}, "new": 0}
    t0, stop = time.time(), threading.Event()

    def beat():
        n = 0
        while not stop.is_set():
            cpu, k = tree_cpu()
            left = len(units) - state["done"]
            eta = None if not state["new"] else round((time.time() - t0) / state["new"] * left / 60, 1)
            line = {"timestamp": now(), "run_id": cfg["run_id"], "pid": os.getpid(), "process_tree_cpu_seconds": cpu, "processes": k, "elapsed_seconds": round(time.time() - t0, 1), "completed_atomic_units": state["done"], "planned_atomic_units": len(units), "failed": len(state["failed"])}
            with open(a.out / "heartbeat.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
                f.flush()
            write(a.out / "progress.json", json.dumps({"percent": round(100 * state["done"] / max(1, len(units)), 1), "done": state["done"], "planned": len(units), "failed": state["failed"], "updated": now(), "eta_minutes": eta}) + "\n")
            n += 1
            stop.wait(cfg.get("heartbeat_seconds", 60))

    th = threading.Thread(target=beat, daemon=True)
    th.start()
    rc = 0
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(run_unit, d, s, cfg, a.data, a.out, a.threads, ident): "d%d_s%d" % (d, s) for d, s in todo}
        for j in as_completed(jobs):
            name = jobs[j]
            try:
                r = j.result()
                state["done"] += 1
                state["new"] += 1
                print("%s done %d/%d in %.1f s, failures %d" % (name, state["done"], len(units), r["seconds"], len(r["calibration_failures"])), flush=True)
                with open(a.out / "run_journal.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"event": "unit", "at": now(), "unit": name, "seconds": r["seconds"], "scores_sha256": r["scores_sha256"], **ident}) + "\n")
            except Exception as e:  # noqa: BLE001 - every failure is recorded and reported
                state["failed"][name] = repr(e)
                rc = 1
                print("%s FAILED %r" % (name, e), flush=True)
                traceback.print_exc()
            if a.stop_after and state["new"] >= a.stop_after:
                print("STOPPED for the interruption test after %d new units, running workers are killed" % state["new"], flush=True)
                for p in list(pool._processes.values()):
                    p.kill()
                os._exit(75)
    stop.set()
    th.join()
    stop.clear()
    write(a.out / "progress.json", json.dumps({"percent": round(100 * state["done"] / max(1, len(units)), 1), "done": state["done"], "planned": len(units), "failed": state["failed"], "updated": now(), "eta_minutes": 0}) + "\n")
    with open(a.out / "run_journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "end", "at": now(), "done": state["done"], "failed": state["failed"], "elapsed_seconds": round(time.time() - t0, 1), "rc": rc}) + "\n")
    print("finished: %d of %d, failed %s, %.1f min" % (state["done"], len(units), state["failed"], (time.time() - t0) / 60), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
