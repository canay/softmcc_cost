#!/usr/bin/env python3
"""Registered theorem verification and empirical audit for SoftMCC-Cost.

This program intentionally tests characterization and limits.  It does not
optimize or compare models for predictive superiority.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import kendalltau, spearmanr, wilcoxon
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


UTC = timezone.utc
SCRIPT_VERSION = "2026-08-26-v2.1"


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name)


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name)


def json_safe(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(json_safe(value), indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        frame.to_csv(name, index=False, lineterminator="\n")
        with open(name, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8", newline="") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def enforce_thread_limits(config: dict[str, Any]) -> None:
    value = str(int(config["thread_limit"]))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = value


def softmcc_closed(a: float, b: float, q: float) -> float:
    m = q * a + (1.0 - q) * b
    denom = m * (1.0 - m)
    if not (0.0 < q < 1.0) or denom <= 0.0:
        return float("nan")
    return (a - b) * math.sqrt(q * (1.0 - q) / denom)


def softmcc_direct(y: np.ndarray, p: np.ndarray, q: float) -> float:
    pos = y == 1
    neg = ~pos
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    weights = np.where(pos, q / pos.sum(), (1.0 - q) / neg.sum())
    tp = float(np.sum(weights * y * p))
    fn = float(np.sum(weights * y * (1.0 - p)))
    fp = float(np.sum(weights * (1.0 - y) * p))
    tn = float(np.sum(weights * (1.0 - y) * (1.0 - p)))
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return (tp * tn - fp * fn) / math.sqrt(den) if den > 0.0 else float("nan")


def q_star(a: float, b: float) -> float:
    u = math.sqrt(max(0.0, b * (1.0 - b)))
    v = math.sqrt(max(0.0, a * (1.0 - a)))
    return u / (u + v) if u + v > 0.0 else float("nan")


def strict_numeric_qstar_audit(a: float, b: float, analytic_qstar: float,
                               analytic_max_abs: float) -> dict[str, float | bool]:
    """Audit the analytic maximizer with tighter settings than SciPy's default.

    Near-perfect profiles can be numerically flat, so both location and
    objective residuals are retained.  This function is an implementation
    check; it does not produce an empirical estimand.
    """
    opt = minimize_scalar(
        lambda z: -abs(softmcc_closed(a, b, float(z))),
        bounds=(1e-12, 1.0 - 1e-12),
        method="bounded",
        options={"xatol": 1e-13, "maxiter": 1000},
    )
    numeric = float(opt.x)
    objective = abs(abs(softmcc_closed(a, b, numeric)) - analytic_max_abs)
    return {
        "success": bool(opt.success),
        "numeric_qstar": numeric,
        "location_residual": abs(numeric - analytic_qstar),
        "objective_residual": objective,
    }


def profile_geometry(a: float, b: float) -> dict[str, Any]:
    d = a - b
    if abs(d) <= 1e-15:
        return {"q_star": float("nan"), "max_abs": 0.0, "status": "zero_profile"}
    u = math.sqrt(max(0.0, b * (1.0 - b)))
    v = math.sqrt(max(0.0, a * (1.0 - a)))
    denom = a + b - 2.0 * a * b + 2.0 * u * v
    max_abs = abs(d) / math.sqrt(denom) if denom > 0.0 else float("nan")
    if u + v == 0.0:
        return {"q_star": float("nan"), "max_abs": 1.0, "status": "constant_perfect_profile"}
    qs = u / (u + v)
    status = "interior_unique" if 0.0 < qs < 1.0 else "boundary_supremum"
    return {"q_star": qs, "max_abs": max_abs, "status": status}


def risk_bounds(a: float, b: float, pi: float, t: float) -> tuple[float, float]:
    lower = pi * max(0.0, 1.0 - a / t) + (1.0 - pi) * max(0.0, (b - t) / (1.0 - t))
    upper = pi * min(1.0, (1.0 - a) / (1.0 - t)) + (1.0 - pi) * min(1.0, b / t)
    return max(0.0, lower), min(1.0, upper)


def class_tail_bounds(a: float, b: float, t: float) -> tuple[float, float, float, float]:
    fnr_lower = max(0.0, 1.0 - a / t)
    fnr_upper = min(1.0, (1.0 - a) / (1.0 - t))
    fpr_lower = max(0.0, (b - t) / (1.0 - t))
    fpr_upper = min(1.0, b / t)
    return fnr_lower, fnr_upper, fpr_lower, fpr_upper


def adaptive_ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    n = len(y)
    if n == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    chunks = np.array_split(order, min(bins, n))
    return float(sum(len(idx) / n * abs(float(np.mean(p[idx])) - float(np.mean(y[idx]))) for idx in chunks if len(idx)))


def fit_sigmoid(p_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
    x = logit(np.clip(p_cal, 1e-12, 1.0 - 1e-12))

    def objective(theta: np.ndarray) -> float:
        pred = expit(theta[0] + theta[1] * x)
        pred = np.clip(pred, 1e-15, 1.0 - 1e-15)
        penalty = 1e-8 * float(np.dot(theta, theta))
        return float(-np.mean(y_cal * np.log(pred) + (1.0 - y_cal) * np.log(1.0 - pred)) + penalty)

    fit = minimize(objective, np.array([0.0, 1.0]), method="L-BFGS-B", bounds=[(-20.0, 20.0), (-20.0, 20.0)])
    if (not fit.success) or (not np.all(np.isfinite(fit.x))):
        raise RuntimeError(f"sigmoid calibration failed: {fit.message}")
    return float(fit.x[0]), float(fit.x[1])


def apply_calibration(method: str, p_cal: np.ndarray, y_cal: np.ndarray, p_eval: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    if method == "raw":
        return np.clip(p_eval, 0.0, 1.0), {}
    if method == "sigmoid":
        intercept, slope = fit_sigmoid(p_cal, y_cal)
        calibrated = expit(intercept + slope * logit(np.clip(p_eval, 1e-12, 1.0 - 1e-12)))
        return np.clip(calibrated, 0.0, 1.0), {"sigmoid_intercept": intercept, "sigmoid_slope": slope}
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrated = iso.fit(p_cal, y_cal).predict(p_eval)
        return np.clip(np.asarray(calibrated, dtype=float), 0.0, 1.0), {}
    raise ValueError(f"unknown calibration method: {method}")


def calibration_line(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    try:
        return fit_sigmoid(p, y)
    except Exception:
        return float("nan"), float("nan")


def model_for(name: str, params: dict[str, Any], seed: int, n_jobs: int):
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


def make_pipeline(x: pd.DataFrame, model_name: str, model: Any) -> Pipeline:
    numeric = list(x.select_dtypes(include=[np.number, "bool"]).columns)
    categorical = [c for c in x.columns if c not in numeric]
    scale = model_name in {"logistic_l2", "gaussian_nb", "knn_distance"}
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    pre = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)
    return Pipeline([("preprocess", pre), ("model", model)])


def load_dataset(data_id: int, cache_dir: Path, expected: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    retrieved_at = now_iso()
    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto", data_home=str(cache_dir))
    x = bunch.data.copy()
    y_raw = pd.Series(bunch.target).astype("string")
    counts = y_raw.value_counts(dropna=False)
    if len(counts) != 2 or counts.index.isna().any():
        raise ValueError(f"dataset {data_id}: expected binary nonmissing target, got {counts.to_dict()}")
    ordered = sorted(((int(counts[label]), str(label)) for label in counts.index), key=lambda z: (z[0], z[1]))
    positive_label = ordered[0][1] if ordered[0][0] < ordered[1][0] else max(ordered[0][1], ordered[1][1])
    y = (y_raw.astype(str).to_numpy() == positive_label).astype(np.int8)
    details = bunch.details
    raw_dir = cache_dir / "raw"
    raw_path = raw_dir / f"openml_{data_id}_v{details.get('version', '')}.arff"
    acquisition_path = raw_dir / f"openml_{data_id}_acquisition.json"
    if not raw_path.exists():
        url = str(details.get("url", ""))
        if not url:
            raise ValueError(f"dataset {data_id}: OpenML metadata has no raw URL")
        with urllib.request.urlopen(url, timeout=120) as response:
            atomic_bytes(raw_path, response.read())
        atomic_json(acquisition_path, {"data_id": data_id, "retrieved_at": retrieved_at, "url": url,
                                       "raw_file": raw_path.name, "raw_sha256": sha256_file(raw_path)})
    elif acquisition_path.exists():
        retrieved_at = json.loads(acquisition_path.read_text(encoding="utf-8"))["retrieved_at"]
    metadata = {
        "data_id": data_id,
        "name": str(details.get("name", "")),
        "version": str(details.get("version", "")),
        "target": str(details.get("default_target_attribute", "")),
        "license": str(details.get("licence", details.get("license", ""))),
        "url": str(details.get("url", "")),
        "n": int(len(x)),
        "p": int(x.shape[1]),
        "positive_label": positive_label,
        "negative_label": next(str(v) for v in counts.index if str(v) != positive_label),
        "positive_n": int(y.sum()),
        "negative_n": int((1 - y).sum()),
        "retrieved_at": retrieved_at,
        "raw_file": str(raw_path),
        "raw_sha256": sha256_file(raw_path),
    }
    observed = {
        "name": metadata["name"], "version": metadata["version"], "target": metadata["target"],
        "n": metadata["n"], "p": metadata["p"], "minority": min(metadata["positive_n"], metadata["negative_n"]),
        "majority": max(metadata["positive_n"], metadata["negative_n"]),
    }
    for key, wanted in expected.items():
        if key == "license":
            if str(wanted).lower() not in metadata["license"].lower():
                raise ValueError(f"dataset {data_id}: license mismatch {metadata['license']!r} != {wanted!r}")
        elif str(observed.get(key)) != str(wanted):
            raise ValueError(f"dataset {data_id}: manifest mismatch {key}={observed.get(key)!r} != {wanted!r}")
    return x, y, metadata


def split_three(x: pd.DataFrame, y: np.ndarray, seed: int):
    idx = np.arange(len(y))
    dev, temp = train_test_split(idx, test_size=0.40, random_state=seed, stratify=y)
    cal, ev = train_test_split(temp, test_size=0.50, random_state=seed + 1, stratify=y[temp])
    return dev, cal, ev


def unit_id(data_id: int, seed: int, model_name: str, control_kind: str = "main", control_q: float | None = None) -> str:
    prefix = "" if control_kind == "main" else f"{control_kind}_"
    suffix = "" if control_q is None else f"_q{int(round(control_q * 100)):02d}"
    return f"{prefix}d{data_id}_s{seed}_{model_name}{suffix}"


def expected_unit_files(unit_dir: Path) -> list[Path]:
    return [unit_dir / name for name in (
        "forecasts.csv", "profiles.csv", "decisions.csv", "predictions.csv",
        "calibration_failures.csv", "unit.json",
    )]


def validate_unit(unit_dir: Path, record: dict[str, Any] | None = None) -> bool:
    if record is None:
        return False
    files = expected_unit_files(unit_dir)
    if not all(p.exists() and p.stat().st_size > 0 for p in files):
        return False
    if record:
        hashes = record.get("sha256", {})
        if any(sha256_file(p) != hashes.get(p.name) for p in files):
            return False
    try:
        meta = json.loads((unit_dir / "unit.json").read_text(encoding="utf-8"))
        return meta.get("status") in {"complete", "complete_with_cell_failures"} and (
            int(meta.get("forecast_rows", 0)) + int(meta.get("failed_calibration_cells", 0)) == 3
        )
    except Exception:
        return False


def run_unit(config: dict[str, Any], run_dir: Path, data_id: int, seed: int, model_name: str,
             control_kind: str = "main", control_q: float | None = None) -> dict[str, Any]:
    started = time.time()
    uid = unit_id(data_id, seed, model_name, control_kind, control_q)
    unit_dir = run_dir / "shards" / uid
    unit_dir.mkdir(parents=True, exist_ok=True)
    expected_dataset = config["dataset_manifest"][str(data_id)]
    x, y, dataset_meta = load_dataset(data_id, run_dir / "data_cache", expected_dataset)
    if control_kind == "label_shuffle":
        y = np.random.default_rng(seed + data_id).permutation(y)
    dev, cal, ev = split_three(x, y, seed)
    if len(np.unique(y[cal])) != 2:
        raise ValueError(f"{uid}: calibration block does not contain both classes")
    if control_kind == "resample_retrain":
        if control_q is None or not 0.0 < control_q < 1.0:
            raise ValueError("resample_retrain requires an interior control_q")
        generator = np.random.default_rng(seed + data_id + int(round(control_q * 1000)))
        pos_dev = dev[y[dev] == 1]
        neg_dev = dev[y[dev] == 0]
        target_pos = max(1, min(len(dev) - 1, int(round(len(dev) * control_q))))
        target_neg = len(dev) - target_pos
        dev = np.concatenate([
            generator.choice(pos_dev, size=target_pos, replace=target_pos > len(pos_dev)),
            generator.choice(neg_dev, size=target_neg, replace=target_neg > len(neg_dev)),
        ])
        generator.shuffle(dev)
    model = model_for(model_name, config["models"][model_name], seed, int(config["n_jobs"]))
    pipe = make_pipeline(x.iloc[dev], model_name, model)
    pipe.fit(x.iloc[dev], y[dev])
    p_cal = np.asarray(pipe.predict_proba(x.iloc[cal])[:, 1], dtype=float)
    p_raw = np.asarray(pipe.predict_proba(x.iloc[ev])[:, 1], dtype=float)
    y_cal = y[cal].astype(float)
    y_ev = y[ev].astype(int)
    pi = float(np.mean(y_ev))
    q_main = np.arange(config["q_grid"]["start"], config["q_grid"]["stop"] + 0.5 * config["q_grid"]["step"], config["q_grid"]["step"])
    q_values = np.unique(np.concatenate([q_main, np.asarray(config["q_boundary_grid"], dtype=float)]))
    forecast_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    calibration_failure_rows: list[dict[str, Any]] = []

    for method in config["calibration_methods"]:
        try:
            p_ev, cal_params = apply_calibration(method, p_cal, y_cal, p_raw)
        except Exception as exc:
            calibration_failure_rows.append({
                "unit_id": uid, "control_kind": control_kind, "control_q": control_q,
                "data_id": data_id, "dataset": dataset_meta["name"], "seed": seed,
                "model": model_name, "calibration": method, "reason": "calibration_failure",
                "detail": str(exc), "at": now_iso(),
            })
            continue
        a = float(np.mean(p_ev[y_ev == 1]))
        b = float(np.mean(p_ev[y_ev == 0]))
        brier = float(np.mean((p_ev - y_ev) ** 2))
        delta0 = float(np.mean(p_ev - y_ev))
        delta1 = float(np.mean(p_ev * (p_ev - y_ev)))
        a_recon = 1.0 - brier / pi + delta1 / pi
        b_recon = (brier + delta0 - delta1) / (1.0 - pi)
        c_intercept, c_slope = calibration_line(y_ev.astype(float), p_ev)
        geometry = profile_geometry(a, b)
        qs = float(geometry["q_star"])
        s_pi = softmcc_closed(a, b, pi)
        s_qstar = softmcc_closed(a, b, qs) if math.isfinite(qs) and 0.0 < qs < 1.0 else math.copysign(float(geometry["max_abs"]), a - b)
        numeric_qstar = float("nan")
        qstar_residual = float("nan")
        if geometry["status"] == "interior_unique":
            qstar_audit = strict_numeric_qstar_audit(a, b, qs, float(geometry["max_abs"]))
            if not qstar_audit["success"]:
                raise RuntimeError("numeric q-star optimization failed")
            numeric_qstar = float(qstar_audit["numeric_qstar"])
            qstar_residual = float(qstar_audit["location_residual"])
        forecast_rows.append({
            "unit_id": uid, "control_kind": control_kind, "control_q": control_q,
            "data_id": data_id, "dataset": dataset_meta["name"], "seed": seed,
            "model": model_name, "calibration": method, "n_eval": len(ev), "pi_eval": pi,
            "a": a, "b": b, "d": a - b, "brier": brier,
            "log_loss": float(log_loss(y_ev, np.clip(p_ev, config["log_loss_clip"], 1.0 - config["log_loss_clip"]))),
            "adaptive_ece": adaptive_ece(y_ev, p_ev), "calibration_intercept": c_intercept,
            "calibration_slope": c_slope, "delta0": delta0, "delta1": delta1,
            "departure_magnitude": math.hypot(delta0, delta1),
            "a_reconstructed": a_recon, "b_reconstructed": b_recon,
            "moment_reconstruction_residual": max(abs(a - a_recon), abs(b - b_recon)),
            "q_star": qs, "q_star_numeric": numeric_qstar, "q_star_residual": qstar_residual,
            "q_star_status": geometry["status"], "profile_max_abs": geometry["max_abs"],
            "softmcc_at_pi": s_pi, "softmcc_at_qstar": s_qstar,
            "absolute_profile_inflation": abs(s_qstar) - abs(s_pi), **cal_params,
        })
        for q in q_values:
            closed = softmcc_closed(a, b, float(q))
            direct = softmcc_direct(y_ev, p_ev, float(q))
            profile_rows.append({
                "unit_id": uid, "control_kind": control_kind, "control_q": control_q,
                "data_id": data_id, "dataset": dataset_meta["name"], "seed": seed,
                "model": model_name, "calibration": method, "q": float(q), "softmcc": closed,
                "softmcc_direct": direct, "identity_residual": abs(closed - direct),
            })
        for t in config["thresholds"]:
            pred = (p_ev >= t).astype(int)
            risk = float(np.mean(pred != y_ev))
            fnr = float(np.mean(pred[y_ev == 1] == 0))
            fpr = float(np.mean(pred[y_ev == 0] == 1))
            cost_fn = 1.0 - float(t)
            cost_fp = float(t)
            cost_risk = pi * cost_fn * fnr + (1.0 - pi) * cost_fp * fpr
            lower, upper = risk_bounds(a, b, pi, float(t))
            fnr_l, fnr_u, fpr_l, fpr_u = class_tail_bounds(a, b, float(t))
            decision_rows.append({
                "unit_id": uid, "control_kind": control_kind, "control_q": control_q,
                "data_id": data_id, "dataset": dataset_meta["name"], "seed": seed,
                "model": model_name, "calibration": method, "threshold": float(t), "error": risk,
                "fnr": fnr, "fpr": fpr, "cost_fn": cost_fn, "cost_fp": cost_fp,
                "cost_sensitive_risk": cost_risk,
                "risk_lower": lower, "risk_upper": upper, "risk_width": upper - lower,
                "cost_risk_lower": pi * cost_fn * fnr_l + (1.0 - pi) * cost_fp * fpr_l,
                "cost_risk_upper": pi * cost_fn * fnr_u + (1.0 - pi) * cost_fp * fpr_u,
                "bound_covered": bool(lower - 1e-12 <= risk <= upper + 1e-12),
            })
        for row_index, (original_index, yy, pp) in enumerate(zip(ev, y_ev, p_ev)):
            prediction_rows.append({
                "unit_id": uid, "control_kind": control_kind, "control_q": control_q,
                "data_id": data_id, "dataset": dataset_meta["name"], "seed": seed,
                "model": model_name, "calibration": method, "eval_row": row_index,
                "source_index": int(original_index), "y": int(yy), "p": float(pp),
            })

    atomic_csv(unit_dir / "forecasts.csv", pd.DataFrame(forecast_rows))
    atomic_csv(unit_dir / "profiles.csv", pd.DataFrame(profile_rows))
    atomic_csv(unit_dir / "decisions.csv", pd.DataFrame(decision_rows))
    atomic_csv(unit_dir / "predictions.csv", pd.DataFrame(prediction_rows))
    atomic_csv(unit_dir / "calibration_failures.csv", pd.DataFrame(
        calibration_failure_rows,
        columns=["unit_id", "control_kind", "control_q", "data_id", "dataset", "seed", "model", "calibration", "reason", "detail", "at"],
    ))
    unit_meta = {
        "unit_id": uid, "status": "complete_with_cell_failures" if calibration_failure_rows else "complete",
        "script_version": SCRIPT_VERSION, "control_kind": control_kind, "control_q": control_q,
        "started_at": datetime.fromtimestamp(started, UTC).isoformat(), "ended_at": now_iso(),
        "elapsed_seconds": time.time() - started, "data": dataset_meta,
        "split": {"development_n": len(dev), "calibration_n": len(cal), "evaluation_n": len(ev),
                  "development_index_sha256": hashlib.sha256(np.asarray(dev, dtype=np.int64).tobytes()).hexdigest().upper(),
                  "calibration_index_sha256": hashlib.sha256(np.asarray(cal, dtype=np.int64).tobytes()).hexdigest().upper(),
                  "evaluation_index_sha256": hashlib.sha256(np.asarray(ev, dtype=np.int64).tobytes()).hexdigest().upper()},
        "forecast_rows": len(forecast_rows), "profile_rows": len(profile_rows),
        "decision_rows": len(decision_rows), "prediction_rows": len(prediction_rows),
        "failed_calibration_cells": len(calibration_failure_rows),
    }
    atomic_json(unit_dir / "unit.json", unit_meta)
    files = expected_unit_files(unit_dir)
    return {"unit_id": uid, "completed_at": now_iso(), "sha256": {p.name: sha256_file(p) for p in files}, "meta": unit_meta}


def load_checkpoints(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            records[item["unit_id"]] = item
    return records


class Heartbeat:
    def __init__(self, run_dir: Path, seconds: int):
        self.run_dir = run_dir
        self.seconds = seconds
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._work, daemon=True)

    def _work(self):
        while not self.stop_event.wait(self.seconds):
            stamp = now_iso()
            append_jsonl(self.run_dir / "heartbeat.jsonl", {"at": stamp, "pid": os.getpid()})
            status_path = self.run_dir / "STATUS.json"
            with contextlib.suppress(Exception):
                status = json.loads(status_path.read_text(encoding="utf-8"))
                status["heartbeat_at"] = stamp
                status["heartbeat_pid"] = os.getpid()
                atomic_json(status_path, status)

    def __enter__(self):
        append_jsonl(self.run_dir / "heartbeat.jsonl", {"at": now_iso(), "pid": os.getpid(), "event": "start"})
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        self.thread.join(timeout=2)
        append_jsonl(self.run_dir / "heartbeat.jsonl", {"at": now_iso(), "pid": os.getpid(), "event": "stop"})


def initialize_run(config_path: Path, run_dir: Path, project_root: Path) -> dict[str, Any]:
    config = load_config(config_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    locked = run_dir / "locked_config.json"
    if locked.exists() and sha256_file(locked) != sha256_file(config_path):
        raise RuntimeError("locked config differs from requested config")
    if not locked.exists():
        shutil.copy2(config_path, locked)
    design_hashes = {}
    for rel in config["design_files"]:
        p = project_root / rel
        if not p.exists():
            raise FileNotFoundError(f"missing design file: {p}")
        design_hashes[rel] = sha256_file(p)
    manifest_path = run_dir / "RUN_MANIFEST.json"
    script_hash = sha256_file(Path(__file__).resolve())
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["config_sha256"] != sha256_file(locked) or manifest["design_sha256"] != design_hashes:
            raise RuntimeError("run manifest does not match current locked design")
        recorded_script_hash = manifest.get("script_sha256")
        if recorded_script_hash and recorded_script_hash != script_hash:
            if load_checkpoints(run_dir / "checkpoint.jsonl"):
                raise RuntimeError("run manifest does not match the registered script after completed units")
            manifest.setdefault("pre_evidence_script_amendments", []).append({
                "at": now_iso(), "from_sha256": recorded_script_hash, "to_sha256": script_hash,
                "reason": "engineering correction before any validated unit",
            })
            manifest["script_sha256"] = script_hash
            manifest["script_path"] = str(Path(__file__).resolve())
            atomic_json(manifest_path, manifest)
        if not recorded_script_hash:
            manifest["script_sha256"] = script_hash
            manifest["script_path"] = str(Path(__file__).resolve())
            atomic_json(manifest_path, manifest)
    else:
        manifest = {
            "run_id": run_dir.name, "operation_id": config["operation_id"], "status": "initialized",
            "created_at": now_iso(), "script_version": SCRIPT_VERSION,
            "config_sha256": sha256_file(locked), "design_sha256": design_hashes,
            "script_sha256": script_hash, "script_path": str(Path(__file__).resolve()),
            "project_root_at_creation": str(project_root.resolve()),
            "environment": {"python": sys.version, "platform": platform.platform(),
                            "numpy": np.__version__, "pandas": pd.__version__,
                            "scikit_learn": sklearn_version},
        }
        atomic_json(manifest_path, manifest)
    return config


def run_compute(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    run_dir = args.run_dir.resolve()
    config = initialize_run(args.config.resolve(), run_dir, project_root)
    enforce_thread_limits(config)
    datasets = config["smoke_datasets"] if args.smoke else config["datasets"]
    seeds = config["smoke_seeds"] if args.smoke else config["seeds"]
    models = config["smoke_models"] if args.smoke else list(config["models"])
    expected = [(int(d), int(s), str(m)) for d in datasets for s in seeds for m in models]
    checkpoints = load_checkpoints(run_dir / "checkpoint.jsonl")
    completed = 0
    reused = 0
    failed = 0
    atomic_json(run_dir / "STATUS.json", {"status": "running", "started_at": now_iso(), "smoke": args.smoke,
                                           "expected_units": len(expected), "completed_units": 0, "reused_units": 0})
    append_jsonl(run_dir / "run_journal.jsonl", {"at": now_iso(), "event": "compute_start", "smoke": args.smoke})
    append_jsonl(run_dir / "run_journal.jsonl", {
        "at": now_iso(), "event": "notification_policy",
        "external_notification_service": "unavailable_not_configured",
        "watchdog": "heartbeat every configured interval; subprocess timeout is the hard stall boundary",
    })
    with Heartbeat(run_dir, int(config["heartbeat_seconds"])):
        for data_id, seed, model_name in expected:
            uid = unit_id(data_id, seed, model_name)
            if validate_unit(run_dir / "shards" / uid, checkpoints.get(uid)):
                reused += 1
                continue
            cmd = [sys.executable, str(Path(__file__).resolve()), "run-unit", "--config", str(run_dir / "locked_config.json"),
                   "--run-dir", str(run_dir), "--data-id", str(data_id), "--seed", str(seed), "--model", model_name]
            unit_started = time.time()
            try:
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=int(config["unit_timeout_seconds"]))
                (run_dir / "logs").mkdir(parents=True, exist_ok=True)
                atomic_text(run_dir / "logs" / f"{uid}.stdout.log", proc.stdout)
                atomic_text(run_dir / "logs" / f"{uid}.stderr.log", proc.stderr)
                if proc.returncode != 0:
                    raise RuntimeError(f"unit subprocess returned {proc.returncode}")
                record_path = run_dir / "shards" / uid / "checkpoint_record.json"
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if not validate_unit(run_dir / "shards" / uid, record):
                    raise RuntimeError("unit post-write validation failed")
                append_jsonl(run_dir / "checkpoint.jsonl", record)
                checkpoints[uid] = record
                completed += 1
            except subprocess.TimeoutExpired as exc:
                failed += 1
                append_jsonl(run_dir / "failures.jsonl", {"at": now_iso(), "unit_id": uid, "reason": "timeout",
                                                            "timeout_seconds": config["unit_timeout_seconds"], "detail": str(exc)})
            except Exception as exc:
                failed += 1
                append_jsonl(run_dir / "failures.jsonl", {"at": now_iso(), "unit_id": uid, "reason": "unit_failure",
                                                            "detail": str(exc), "traceback": traceback.format_exc()})
            status = {"status": "running", "updated_at": now_iso(), "smoke": args.smoke,
                      "expected_units": len(expected), "completed_units": completed,
                      "reused_units": reused, "failed_units": failed, "last_unit": uid,
                      "last_unit_seconds": time.time() - unit_started}
            atomic_json(run_dir / "STATUS.json", status)
            if args.stop_after_units and completed >= args.stop_after_units:
                status["status"] = "interrupted"
                status["reason"] = "registered_controlled_interruption"
                atomic_json(run_dir / "STATUS.json", status)
                append_jsonl(run_dir / "run_journal.jsonl", {"at": now_iso(), "event": "controlled_interruption", "unit_id": uid})
                return 3
    valid_total = sum(validate_unit(run_dir / "shards" / unit_id(d, s, m), load_checkpoints(run_dir / "checkpoint.jsonl").get(unit_id(d, s, m))) for d, s, m in expected)
    terminal = "complete" if failed == 0 and valid_total == len(expected) else "failed"
    atomic_json(run_dir / "STATUS.json", {"status": terminal, "ended_at": now_iso(), "smoke": args.smoke,
                                           "expected_units": len(expected), "valid_units": valid_total,
                                           "completed_units_this_call": completed, "reused_units": reused, "failed_units": failed})
    append_jsonl(run_dir / "run_journal.jsonl", {"at": now_iso(), "event": "compute_terminal", "status": terminal})
    return 0 if terminal == "complete" else 2


def run_unit_cli(args: argparse.Namespace) -> int:
    config = load_config(args.config.resolve())
    enforce_thread_limits(config)
    record = run_unit(config, args.run_dir.resolve(), args.data_id, args.seed, args.model,
                      args.control_kind, args.control_q)
    atomic_json(args.run_dir.resolve() / "shards" / record["unit_id"] / "checkpoint_record.json", record)
    print(json.dumps({"unit_id": record["unit_id"], "status": "complete"}))
    return 0


def run_controls(args: argparse.Namespace) -> int:
    project_root = args.project_root.resolve()
    run_dir = args.run_dir.resolve()
    config = initialize_run(args.config.resolve(), run_dir, project_root)
    enforce_thread_limits(config)
    controls = config["negative_controls"]
    expected: list[tuple[int, int, str, str, float | None]] = []
    for data_id in controls["label_shuffle_datasets"]:
        for seed in controls["label_shuffle_seeds"]:
            for model in controls["label_shuffle_models"]:
                expected.append((int(data_id), int(seed), str(model), "label_shuffle", None))
    for data_id in controls["resample_retrain_datasets"]:
        for seed in controls["resample_retrain_seeds"]:
            for model in controls["resample_retrain_models"]:
                for control_q in controls["resample_reference_prevalences"]:
                    expected.append((int(data_id), int(seed), str(model), "resample_retrain", float(control_q)))
    checkpoints = load_checkpoints(run_dir / "checkpoint.jsonl")
    completed = reused = failed = 0
    atomic_json(run_dir / "STATUS.json", {"status": "running", "started_at": now_iso(),
                                           "control_run": True, "expected_units": len(expected)})
    append_jsonl(run_dir / "run_journal.jsonl", {"at": now_iso(), "event": "controls_start", "units": len(expected)})
    with Heartbeat(run_dir, int(config["heartbeat_seconds"])):
        for data_id, seed, model_name, control_kind, control_q in expected:
            uid = unit_id(data_id, seed, model_name, control_kind, control_q)
            if validate_unit(run_dir / "shards" / uid, checkpoints.get(uid)):
                reused += 1
                continue
            cmd = [sys.executable, str(Path(__file__).resolve()), "run-unit", "--config", str(run_dir / "locked_config.json"),
                   "--run-dir", str(run_dir), "--data-id", str(data_id), "--seed", str(seed), "--model", model_name,
                   "--control-kind", control_kind]
            if control_q is not None:
                cmd.extend(["--control-q", str(control_q)])
            started = time.time()
            try:
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=int(config["unit_timeout_seconds"]))
                (run_dir / "logs").mkdir(parents=True, exist_ok=True)
                atomic_text(run_dir / "logs" / f"{uid}.stdout.log", proc.stdout)
                atomic_text(run_dir / "logs" / f"{uid}.stderr.log", proc.stderr)
                if proc.returncode != 0:
                    raise RuntimeError(f"control unit subprocess returned {proc.returncode}")
                record = json.loads((run_dir / "shards" / uid / "checkpoint_record.json").read_text(encoding="utf-8"))
                if not validate_unit(run_dir / "shards" / uid, record):
                    raise RuntimeError("control unit post-write validation failed")
                append_jsonl(run_dir / "checkpoint.jsonl", record)
                checkpoints[uid] = record
                completed += 1
            except Exception as exc:
                failed += 1
                append_jsonl(run_dir / "failures.jsonl", {"at": now_iso(), "unit_id": uid,
                                                            "reason": "control_unit_failure", "detail": str(exc),
                                                            "traceback": traceback.format_exc()})
            atomic_json(run_dir / "STATUS.json", {"status": "running", "updated_at": now_iso(), "control_run": True,
                                                   "expected_units": len(expected), "completed_units": completed,
                                                   "reused_units": reused, "failed_units": failed, "last_unit": uid,
                                                   "last_unit_seconds": time.time() - started})
    latest = load_checkpoints(run_dir / "checkpoint.jsonl")
    valid_total = sum(validate_unit(run_dir / "shards" / unit_id(d, s, m, k, qv), latest.get(unit_id(d, s, m, k, qv)))
                      for d, s, m, k, qv in expected)
    terminal = "complete" if failed == 0 and valid_total == len(expected) else "failed"
    atomic_json(run_dir / "STATUS.json", {"status": terminal, "ended_at": now_iso(), "control_run": True,
                                           "expected_units": len(expected), "valid_units": valid_total,
                                           "completed_units_this_call": completed, "reused_units": reused,
                                           "failed_units": failed})
    append_jsonl(run_dir / "run_journal.jsonl", {"at": now_iso(), "event": "controls_terminal", "status": terminal})
    return 0 if terminal == "complete" else 2


def aggregate_controls(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    status = json.loads((run_dir / "STATUS.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete" or not status.get("control_run"):
        raise RuntimeError("control run is not complete")
    checkpoints = load_checkpoints(run_dir / "checkpoint.jsonl")
    unit_dirs = sorted((run_dir / "shards").glob("*d*_s*_*"))
    valid = [p for p in unit_dirs if validate_unit(p, checkpoints.get(p.name))]
    if len(valid) != int(status["expected_units"]):
        raise RuntimeError(f"expected {status['expected_units']} valid control units, found {len(valid)}")
    forecasts = pd.concat([pd.read_csv(p / "forecasts.csv") for p in valid], ignore_index=True)
    decisions = pd.concat([pd.read_csv(p / "decisions.csv") for p in valid], ignore_index=True)
    failures = pd.concat([pd.read_csv(p / "calibration_failures.csv") for p in valid], ignore_index=True)
    out = run_dir / "aggregate"
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "control_forecasts.csv", forecasts)
    atomic_csv(out / "control_decisions.csv", decisions)
    atomic_csv(out / "control_calibration_failures.csv", failures)
    shuffled = forecasts[forecasts.control_kind == "label_shuffle"]
    shuffled_dataset = shuffled.groupby(["data_id", "dataset", "calibration"], as_index=False).agg(
        median_abs_class_mean_difference=("d", lambda x: float(np.median(np.abs(x)))),
        median_abs_softmcc_at_pi=("softmcc_at_pi", lambda x: float(np.median(np.abs(x)))),
        median_brier=("brier", "median"),
    )
    atomic_csv(out / "label_shuffle_dataset_summary.csv", shuffled_dataset)
    retrain = forecasts[forecasts.control_kind == "resample_retrain"]
    retrain_summary = retrain.groupby(["data_id", "dataset", "model", "calibration", "control_q"], as_index=False).agg(
        mean_a=("a", "mean"), mean_b=("b", "mean"), mean_profile_max_abs=("profile_max_abs", "mean"),
        mean_softmcc_at_pi=("softmcc_at_pi", "mean"),
    )
    atomic_csv(out / "resample_retrain_summary.csv", retrain_summary)
    variation_rows = []
    for keys, g in retrain_summary.groupby(["data_id", "dataset", "model", "calibration"], sort=True):
        variation_rows.append(dict(zip(["data_id", "dataset", "model", "calibration"], keys)) | {
            "range_a_across_training_prevalence": float(g.mean_a.max() - g.mean_a.min()),
            "range_b_across_training_prevalence": float(g.mean_b.max() - g.mean_b.min()),
            "range_softmcc_at_pi": float(g.mean_softmcc_at_pi.max() - g.mean_softmcc_at_pi.min()),
        })
    variation = pd.DataFrame(variation_rows)
    atomic_csv(out / "resample_retrain_variation.csv", variation)
    summary = {
        "status": "PASS", "created_at": now_iso(), "expected_units": int(status["expected_units"]),
        "valid_units": len(valid), "calibration_failure_cells": len(failures),
        "label_shuffle_datasets": int(shuffled_dataset.dataset.nunique()),
        "resample_retrain_datasets": int(retrain_summary.dataset.nunique()),
        "interpretation_boundary": "Controls test signal destruction and theorem non-applicability under q-dependent retraining; they are not superiority experiments.",
        "sha256": {},
    }
    for p in sorted(out.glob("*.csv")):
        summary["sha256"][p.name] = sha256_file(p)
    atomic_json(out / "summary.json", summary)
    atomic_text(out / "SHA256SUMS.txt", "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file()))
    print(json.dumps({"status": "PASS", "output": str(out / "summary.json")}))
    return 0


def exact_counterexample() -> dict[str, Any]:
    atoms = [
        (0, Fraction(1, 5), Fraction(0, 1), Fraction(9, 50)),
        (1, Fraction(1, 5), Fraction(1, 2), Fraction(5, 50)),
        (0, Fraction(1, 5), Fraction(1, 2), Fraction(11, 50)),
        (1, Fraction(4, 5), Fraction(1, 2), Fraction(11, 50)),
        (0, Fraction(4, 5), Fraction(1, 2), Fraction(5, 50)),
        (1, Fraction(4, 5), Fraction(1, 1), Fraction(9, 50)),
    ]
    def stats(index: int):
        pi = sum(w * y for y, _a, _ap, w in atoms)
        ep2 = sum(w * (row[index] ** 2) for row in atoms for w in [row[3]])
        brier = sum(w * (row[index] - y) ** 2 for y, _a, _ap, w in atoms for row in [(y, _a, _ap, w)])
        a = sum(w * row[index] for row in atoms for w in [row[3]] if row[0] == 1) / pi
        b = sum(w * row[index] for row in atoms for w in [row[3]] if row[0] == 0) / (1 - pi)
        err = sum(row[3] for row in atoms if (row[index] >= Fraction(1, 2)) != bool(row[0]))
        calibration = {}
        values = sorted(set(row[index] for row in atoms))
        for value in values:
            mass = sum(row[3] for row in atoms if row[index] == value)
            positives = sum(row[3] * row[0] for row in atoms if row[index] == value)
            calibration[str(value)] = str(positives / mass)
            assert positives / mass == value
        return pi, ep2, brier, a, b, err, calibration
    first = stats(1)
    second = stats(2)
    assert first[:5] == second[:5]
    assert first[0] == Fraction(1, 2)
    assert first[1] == Fraction(17, 50)
    assert first[2] == Fraction(4, 25)
    assert first[3] == Fraction(17, 25) and first[4] == Fraction(8, 25)
    assert first[5] == Fraction(1, 5) and second[5] == Fraction(8, 25)
    return {"pi": str(first[0]), "E_P2": str(first[1]), "brier": str(first[2]),
            "a": str(first[3]), "b": str(first[4]), "error_A": str(first[5]),
            "error_A_prime": str(second[5]), "gap": str(second[5] - first[5]),
            "calibration_A": first[6], "calibration_A_prime": second[6]}


def verify_theory(args: argparse.Namespace) -> int:
    import sympy as sp

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    q, a, b, pi, B, delta0, delta1, t = sp.symbols("q a b pi B delta0 delta1 t", positive=True)
    d = a - b
    m = b + d * q
    s2 = sp.factor(d ** 2 * q * (1 - q) / (m * (1 - m)))
    derivative_numerator = sp.factor(sp.together(sp.diff(s2, q))).as_numer_denom()[0]
    q_candidate = sp.sqrt(b * (1 - b)) / (sp.sqrt(a * (1 - a)) + sp.sqrt(b * (1 - b)))
    qstar_check = sp.simplify(derivative_numerator.subs(q, q_candidate))
    a2, b2 = sp.symbols("a2 b2", positive=True)
    d2 = a2 - b2
    m2 = b2 + d2 * q
    crossing_poly = sp.Poly(sp.expand(d ** 2 * m2 * (1 - m2) - d2 ** 2 * m * (1 - m)), q)
    crossing_degree = crossing_poly.degree()
    reciprocal = sp.expand(m * (1 - m) / d ** 2)
    reciprocal_q2 = sp.Poly(reciprocal, q).coeff_monomial(q ** 2)
    e_py, e_p2, e_p = sp.symbols("e_py e_p2 e_p", real=True)
    moment_solution = sp.solve([
        sp.Eq(B, e_p2 - 2 * e_py + pi),
        sp.Eq(delta1, e_p2 - e_py),
        sp.Eq(delta0, e_p - pi),
    ], [e_py, e_p2, e_p], dict=True)[0]
    departure_a = sp.simplify(moment_solution[e_py] / pi)
    departure_b = sp.simplify((moment_solution[e_p] - moment_solution[e_py]) / (1 - pi))
    assert sp.simplify(departure_a - (1 - B / pi + delta1 / pi)) == 0
    assert sp.simplify(departure_b - (B + delta0 - delta1) / (1 - pi)) == 0
    a_cal = sp.simplify(departure_a.subs(delta1, 0))
    b_cal = sp.simplify(departure_b.subs({delta0: 0, delta1: 0}))
    s = sp.symbols("s", nonnegative=True)
    calibrated_brier = sp.simplify(pi * (1 - pi) * (1 - s))
    a_cal_s = sp.simplify(a_cal.subs(B, calibrated_brier))
    b_cal_s = sp.simplify(b_cal.subs(B, calibrated_brier))
    m_cal = sp.simplify(q * a_cal_s + (1 - q) * b_cal_s)
    calibrated_profile_sq = sp.factor(s ** 2 * q * (1 - q) / (m_cal * (1 - m_cal)))
    monotonic_numerator = sp.factor(sp.together(sp.diff(calibrated_profile_sq, s))).as_numer_denom()[0]
    monotonic_bracket = 2 * pi * (1 - pi) + (q - pi) * (1 - 2 * pi) * s
    max_formula = sp.simplify(abs(d) / sp.sqrt(a + b - 2 * a * b + 2 * sp.sqrt(a * (1 - a) * b * (1 - b))))
    symbolic = {
        "profile_squared": str(s2), "derivative_numerator": str(derivative_numerator),
        "qstar_stationary_residual": str(qstar_check), "crossing_polynomial": str(crossing_poly.as_expr()),
        "crossing_degree": int(crossing_degree), "reciprocal_q2_coefficient": str(reciprocal_q2),
        "moment_solution": {str(key): str(value) for key, value in moment_solution.items()},
        "calibrated_a": str(a_cal_s), "calibrated_b": str(b_cal_s), "calibrated_mq": str(m_cal),
        "calibrated_profile_squared": str(calibrated_profile_sq),
        "calibrated_monotonic_derivative_numerator": str(monotonic_numerator),
        "calibrated_monotonic_positive_bracket": str(monotonic_bracket),
        "departure_a": str(departure_a), "departure_b": str(departure_b),
        "profile_maximum_magnitude": str(max_formula),
    }
    assert qstar_check == 0
    assert crossing_degree <= 1
    assert reciprocal_q2 == -1

    rng = np.random.default_rng(26082026)
    max_identity = 0.0
    max_qstar_residual = 0.0
    max_identification_residual = 0.0
    max_extremal_mean_residual = 0.0
    max_extremal_limit_gap = 0.0
    crossing_violations = 0
    for _ in range(20000):
        aa, bb = rng.uniform(1e-5, 1 - 1e-5, size=2)
        if abs(aa - bb) < 1e-6:
            continue
        qq = float(rng.uniform(1e-6, 1 - 1e-6))
        yy = np.repeat([1, 0], [37, 43])
        pp = np.concatenate([np.full(37, aa), np.full(43, bb)])
        max_identity = max(max_identity, abs(softmcc_direct(yy, pp, qq) - softmcc_closed(aa, bb, qq)))
        geometry = profile_geometry(aa, bb)
        audit = strict_numeric_qstar_audit(aa, bb, float(geometry["q_star"]), float(geometry["max_abs"]))
        assert audit["success"]
        max_qstar_residual = max(max_qstar_residual, float(audit["location_residual"]))
        q1, q2 = 0.25, 0.75
        r1 = q1 * (1 - q1) / softmcc_closed(aa, bb, q1) ** 2 + q1 ** 2
        r2 = q2 * (1 - q2) / softmcc_closed(aa, bb, q2) ** 2 + q2 ** 2
        c1 = (r2 - r1) / (q2 - q1)
        c0 = r1 - c1 * q1
        recovered_d = math.copysign(1.0 / math.sqrt(c1 ** 2 + 4.0 * c0), aa - bb)
        recovered_b = (1.0 - c1 * recovered_d) / 2.0
        recovered_a = recovered_b + recovered_d
        max_identification_residual = max(max_identification_residual, abs(aa - recovered_a), abs(bb - recovered_b))
        piv = float(rng.uniform(0.01, 0.99))
        tt = float(rng.uniform(0.05, 0.95))
        fnr_l, fnr_u, fpr_l, fpr_u = class_tail_bounds(aa, bb, tt)
        if aa < tt:
            r = 1.0 - aa / tt
            max_extremal_mean_residual = max(max_extremal_mean_residual, abs((1.0 - r) * tt - aa))
            assert abs(r - fnr_l) < 1e-12
        else:
            assert fnr_l == 0.0
        if aa < tt:
            assert fnr_u == 1.0
        else:
            eps = 1e-9
            x = tt - eps
            r = (1.0 - aa) / (1.0 - x)
            max_extremal_mean_residual = max(max_extremal_mean_residual, abs(r * x + (1.0 - r) - aa))
            max_extremal_limit_gap = max(max_extremal_limit_gap, abs(r - fnr_u))
        if bb < tt:
            r = bb / tt
            max_extremal_mean_residual = max(max_extremal_mean_residual, abs(r * tt - bb))
            assert abs(r - fpr_u) < 1e-12
            assert fpr_l == 0.0
        else:
            assert fpr_u == 1.0
            eps = 1e-9
            x = tt - eps
            r = (bb - x) / (1.0 - x)
            max_extremal_mean_residual = max(max_extremal_mean_residual, abs(r + (1.0 - r) * x - bb))
            max_extremal_limit_gap = max(max_extremal_limit_gap, abs(r - fpr_l))
    for _ in range(5000):
        vals = rng.uniform(1e-4, 1 - 1e-4, size=4)
        aa, bb, cc, dd = vals
        if abs(aa - bb) < 1e-5 or abs(cc - dd) < 1e-5:
            continue
        grid = np.linspace(1e-4, 1 - 1e-4, 2001)
        f = np.array([softmcc_closed(aa, bb, x) - softmcc_closed(cc, dd, x) for x in grid])
        crossings = int(np.sum(f[:-1] * f[1:] < 0))
        crossing_violations += int(crossings > 1)
    assert max_identity < 1e-12
    assert max_qstar_residual < 1e-5
    assert max_identification_residual < 1e-9
    assert max_extremal_mean_residual < 1e-12
    assert max_extremal_limit_gap < 1e-7
    assert crossing_violations == 0
    counterexample = exact_counterexample()
    boundary_cases = {
        "zero_profile": profile_geometry(0.4, 0.4),
        "perfect_positive": profile_geometry(1.0, 0.0),
        "perfect_reversed": profile_geometry(0.0, 1.0),
        "a_boundary": profile_geometry(1.0, 0.3),
        "b_boundary": profile_geometry(0.7, 0.0),
        "absolute_complement_example": {
            "original": [0.8, 0.3], "score_complement": [0.2, 0.7],
            "max_abs_profile_residual": max(abs(abs(softmcc_closed(0.8, 0.3, x)) - abs(softmcc_closed(0.2, 0.7, x))) for x in np.linspace(0.01, 0.99, 99)),
        },
    }
    provenance: dict[str, Any] = {"script_sha256": sha256_file(Path(__file__).resolve())}
    if args.config and args.project_root:
        config_path = args.config.resolve()
        project_root = args.project_root.resolve()
        config = load_config(config_path)
        provenance["config_sha256"] = sha256_file(config_path)
        provenance["design_sha256"] = {rel: sha256_file(project_root / rel) for rel in config["design_files"]}
    result = {
        "status": "PASS", "script_version": SCRIPT_VERSION, "completed_at": now_iso(),
        "provenance": provenance,
        "symbolic": symbolic,
        "property_tests": {"random_profile_cases": 20000, "random_pair_cases": 5000,
                           "max_identity_residual": max_identity,
                           "max_numeric_qstar_residual": max_qstar_residual,
                           "max_identification_residual": max_identification_residual,
                           "max_extremal_mean_residual": max_extremal_mean_residual,
                           "max_extremal_limit_gap": max_extremal_limit_gap,
                           "single_crossing_violations": crossing_violations},
        "exact_counterexample": counterexample,
        "boundary_cases": boundary_cases,
        "threshold_attainment": {
            "positive_lower": "attained by atoms at 0 and t when a<t; otherwise attained at zero FNR",
            "positive_upper": "attained at one when a<t; for a>=t it is generally a supremum approached from below t",
            "negative_lower": "attained at zero when b<t; for b>=t it is generally an infimum approached from below t",
            "negative_upper": "attained by atoms at 0 and t when b<t; otherwise attained at one FPR",
        },
    }
    atomic_json(output / "theory_verification.json", result)
    atomic_text(output / "theory_verification.sha256", sha256_file(output / "theory_verification.json") + "  theory_verification.json\n")
    print(json.dumps({"status": "PASS", "output": str(output / "theory_verification.json")}))
    return 0


def crossing_count(group: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    pivot = group.pivot_table(index="q", columns=["model", "calibration"], values="softmcc", aggfunc="first").sort_index()
    columns = list(pivot.columns)
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            diff = (pivot[columns[i]] - pivot[columns[j]]).dropna().to_numpy()
            signs = np.sign(diff[np.abs(diff) > 1e-12])
            crossings = int(np.sum(signs[:-1] * signs[1:] < 0)) if len(signs) > 1 else 0
            rows.append({"model_a": columns[i][0], "calibration_a": columns[i][1],
                         "model_b": columns[j][0], "calibration_b": columns[j][1],
                         "grid_crossings": crossings})
    return rows


def bootstrap_median(values: Iterable[float], rng: np.random.Generator, replicates: int) -> dict[str, float | int]:
    x = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return {"n_datasets": 0, "median": float("nan"), "q25": float("nan"), "q75": float("nan"),
                "bootstrap_ci_low": float("nan"), "bootstrap_ci_high": float("nan")}
    draws = np.median(x[rng.integers(0, len(x), size=(replicates, len(x)))], axis=1)
    return {"n_datasets": int(len(x)), "median": float(np.median(x)), "q25": float(np.quantile(x, 0.25)),
            "q75": float(np.quantile(x, 0.75)), "bootstrap_ci_low": float(np.quantile(draws, 0.025)),
            "bootstrap_ci_high": float(np.quantile(draws, 0.975))}


def bh_adjust(pvalues: list[float]) -> list[float]:
    if not pvalues:
        return []
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 1.0
    for rank_index in range(len(p) - 1, -1, -1):
        original = order[rank_index]
        running = min(running, p[original] * len(p) / (rank_index + 1))
        adjusted[original] = running
    return adjusted.tolist()


def aggregate_results(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    status = json.loads((run_dir / "STATUS.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete":
        raise RuntimeError(f"cannot aggregate non-complete run: {status.get('status')}")
    config = load_config(run_dir / "locked_config.json")
    rng = np.random.default_rng(int(config["analysis_seed"]))
    replicates = int(config["bootstrap_replicates"])
    unit_dirs = sorted((run_dir / "shards").glob("d*_s*_*"))
    checkpoints = load_checkpoints(run_dir / "checkpoint.jsonl")
    valid = [p for p in unit_dirs if validate_unit(p, checkpoints.get(p.name))]
    if len(valid) != int(status["expected_units"]):
        raise RuntimeError(f"expected {status['expected_units']} valid units, found {len(valid)}")
    forecasts = pd.concat([pd.read_csv(p / "forecasts.csv") for p in valid], ignore_index=True)
    profiles = pd.concat([pd.read_csv(p / "profiles.csv") for p in valid], ignore_index=True)
    decisions = pd.concat([pd.read_csv(p / "decisions.csv") for p in valid], ignore_index=True)
    predictions = pd.concat([pd.read_csv(p / "predictions.csv") for p in valid], ignore_index=True)
    failures = pd.concat([pd.read_csv(p / "calibration_failures.csv") for p in valid], ignore_index=True)

    # The compute shards retain the original default-tolerance numerical
    # maximizer diagnostic.  Re-audit every interior profile here with strict
    # optimizer settings.  This result-blind numerical repair was introduced
    # after one near-perfect, nearly flat profile exceeded the predeclared
    # 1e-5 location gate despite a machine-precision objective residual.
    forecasts["q_star_numeric_audit"] = np.nan
    forecasts["q_star_audit_location_residual"] = np.nan
    forecasts["q_star_audit_objective_residual"] = np.nan
    forecasts["q_star_audit_success"] = False
    for index, row in forecasts[forecasts.q_star_status == "interior_unique"].iterrows():
        audit = strict_numeric_qstar_audit(
            float(row.a), float(row.b), float(row.q_star), float(row.profile_max_abs)
        )
        forecasts.loc[index, "q_star_numeric_audit"] = float(audit["numeric_qstar"])
        forecasts.loc[index, "q_star_audit_location_residual"] = float(audit["location_residual"])
        forecasts.loc[index, "q_star_audit_objective_residual"] = float(audit["objective_residual"])
        forecasts.loc[index, "q_star_audit_success"] = bool(audit["success"])
    out = run_dir / "aggregate"
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in [("forecasts", forecasts), ("profiles", profiles), ("decisions", decisions),
                        ("predictions", predictions), ("calibration_failures", failures)]:
        atomic_csv(out / f"{name}.csv", frame)

    main_profiles = profiles[(profiles.q >= 0.01 - 1e-12) & (profiles.q <= 0.99 + 1e-12)
                             & np.isclose(profiles.q * 100, np.round(profiles.q * 100))]
    boundary_profiles = profiles[~profiles.index.isin(main_profiles.index)].copy()
    boundary_summary = boundary_profiles.groupby(["q", "calibration"], as_index=False).agg(
        n=("softmcc", "count"), median_abs_softmcc=("softmcc", lambda x: float(np.median(np.abs(x)))),
        max_identity_residual=("identity_residual", "max"),
    )
    atomic_csv(out / "boundary_profile_summary.csv", boundary_summary)

    forecast_key = forecasts[["data_id", "dataset", "seed", "model", "calibration", "brier", "departure_magnitude"]]
    merged = main_profiles.merge(forecast_key, on=["data_id", "dataset", "seed", "model", "calibration"], how="left")
    rank_rows = []
    for keys, g in merged.groupby(["data_id", "dataset", "seed", "calibration", "q"], sort=True):
        tau = kendalltau(g["softmcc"], -g["brier"], variant="b", nan_policy="omit").statistic
        rank_rows.append(dict(zip(["data_id", "dataset", "seed", "calibration", "q"], keys)) | {
            "kendall_tau_profile_vs_reverse_brier": tau,
            "mean_departure_magnitude": float(g["departure_magnitude"].mean()),
        })
    rank_frame = pd.DataFrame(rank_rows)
    atomic_csv(out / "rank_collapse_split.csv", rank_frame)
    rank_dataset_q = rank_frame.groupby(["data_id", "dataset", "calibration", "q"], as_index=False).agg(
        mean_tau=("kendall_tau_profile_vs_reverse_brier", "mean"),
        mean_departure_magnitude=("mean_departure_magnitude", "mean"),
    )
    atomic_csv(out / "rank_collapse_dataset_q.csv", rank_dataset_q)
    rank_summary_rows = []
    for (calibration, qq), g in rank_dataset_q.groupby(["calibration", "q"], sort=True):
        rank_summary_rows.append({"calibration": calibration, "q": qq} | bootstrap_median(g["mean_tau"], rng, replicates))
    rank_summary = pd.DataFrame(rank_summary_rows)
    atomic_csv(out / "rank_collapse_dataset_summary.csv", rank_summary)

    departure_rows = []
    for keys, g in rank_frame.groupby(["data_id", "dataset"], sort=True):
        valid_corr = g[["mean_departure_magnitude", "kendall_tau_profile_vs_reverse_brier"]].dropna()
        rho = spearmanr(valid_corr["mean_departure_magnitude"], 1.0 - valid_corr["kendall_tau_profile_vs_reverse_brier"]).statistic if len(valid_corr) >= 3 else float("nan")
        departure_rows.append(dict(zip(["data_id", "dataset"], keys)) | {"spearman_departure_vs_rank_discordance": rho})
    departure_frame = pd.DataFrame(departure_rows)
    atomic_csv(out / "departure_rank_association_dataset.csv", departure_frame)

    crossing_rows = []
    for keys, g in main_profiles.groupby(["data_id", "dataset", "seed"], sort=True):
        for row in crossing_count(g):
            crossing_rows.append(dict(zip(["data_id", "dataset", "seed"], keys)) | row)
    crossing_frame = pd.DataFrame(crossing_rows)
    atomic_csv(out / "profile_crossings.csv", crossing_frame)

    qualitative_rows = []
    for keys, g in forecasts.groupby(["data_id", "dataset", "seed", "calibration"], sort=True):
        tau = kendalltau(np.abs(g["softmcc_at_pi"]), g["profile_max_abs"], variant="b", nan_policy="omit").statistic
        top_pi = str(g.loc[np.abs(g["softmcc_at_pi"]).idxmax(), "model"])
        top_max = str(g.loc[g["profile_max_abs"].idxmax(), "model"])
        qualitative_rows.append(dict(zip(["data_id", "dataset", "seed", "calibration"], keys)) | {
            "kendall_tau_common_pi_vs_individual_qstar": tau, "top_model_changed": top_pi != top_max,
        })
    qualitative = pd.DataFrame(qualitative_rows)
    atomic_csv(out / "reporting_sensitivity_qualitative.csv", qualitative)

    primary_decisions = decisions[np.isclose(decisions.threshold, float(config["primary_threshold"]))]
    pair_rows = []
    risks = primary_decisions.set_index(["unit_id", "calibration"])["error"]
    for keys, g in forecasts.groupby(["data_id", "dataset", "seed"], sort=True):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                dist = math.hypot(float(g.loc[i, "a"] - g.loc[j, "a"]), float(g.loc[i, "b"] - g.loc[j, "b"]))
                r1 = float(risks.loc[(g.loc[i, "unit_id"], g.loc[i, "calibration"])])
                r2 = float(risks.loc[(g.loc[j, "unit_id"], g.loc[j, "calibration"])])
                pair_rows.append(dict(zip(["data_id", "dataset", "seed"], keys)) | {
                    "model_a": g.loc[i, "model"], "calibration_a": g.loc[i, "calibration"],
                    "model_b": g.loc[j, "model"], "calibration_b": g.loc[j, "calibration"],
                    "profile_parameter_distance": dist, "absolute_error_difference_t050": abs(r1 - r2),
                })
    pair_frame = pd.DataFrame(pair_rows)
    atomic_csv(out / "profile_match_pairs.csv", pair_frame)
    near_dataset_rows = []
    for (data_id, dataset), g in pair_frame.groupby(["data_id", "dataset"], sort=True):
        for tol in config["profile_match_tolerances"]:
            matched = g[g["profile_parameter_distance"] <= tol]
            near_dataset_rows.append({"data_id": data_id, "dataset": dataset, "tolerance": tol,
                                      "matched_pair_count": len(matched),
                                      "median_absolute_error_difference": float(matched["absolute_error_difference_t050"].median()) if len(matched) else float("nan"),
                                      "max_absolute_error_difference": float(matched["absolute_error_difference_t050"].max()) if len(matched) else float("nan")})
    near_dataset = pd.DataFrame(near_dataset_rows)
    atomic_csv(out / "profile_match_dataset_summary.csv", near_dataset)

    inflation_dataset = forecasts.groupby(["data_id", "dataset", "calibration"], as_index=False).agg(
        median_absolute_profile_inflation=("absolute_profile_inflation", "median"),
        median_qstar_residual=("q_star_residual", "median"),
        boundary_or_degenerate_count=("q_star_status", lambda x: int(np.sum(x != "interior_unique"))),
    )
    risk_dataset = primary_decisions.groupby(["data_id", "dataset", "calibration"], as_index=False).agg(
        median_risk_width=("risk_width", "median"),
    )
    cost_width = primary_decisions.assign(cost_risk_width=primary_decisions.cost_risk_upper - primary_decisions.cost_risk_lower).groupby(
        ["data_id", "dataset", "calibration"], as_index=False)["cost_risk_width"].median()
    risk_dataset = risk_dataset.merge(cost_width, on=["data_id", "dataset", "calibration"])
    atomic_csv(out / "inflation_dataset.csv", inflation_dataset)
    atomic_csv(out / "risk_width_dataset.csv", risk_dataset)

    paired_tests = []
    outcomes = [
        ("RQ2", "mean_rank_tau", rank_dataset_q.groupby(["data_id", "dataset", "calibration"], as_index=False)["mean_tau"].mean(), "mean_tau"),
        ("RQ3", "median_profile_inflation", inflation_dataset, "median_absolute_profile_inflation"),
        ("RQ4", "median_risk_width", risk_dataset, "median_risk_width"),
    ]
    for family, outcome, frame, value_col in outcomes:
        pivot = frame.pivot(index=["data_id", "dataset"], columns="calibration", values=value_col)
        for treatment in ("sigmoid", "isotonic"):
            pair = pivot[["raw", treatment]].dropna()
            diff = pair[treatment] - pair["raw"]
            nonzero = diff[np.abs(diff) > 1e-15]
            pvalue = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 10 else float("nan")
            paired_tests.append({"rq_family": family, "outcome": outcome, "contrast": f"{treatment}-raw",
                                 "n_datasets": len(pair), "n_nonzero": len(nonzero),
                                 "median_paired_difference": float(np.median(diff)) if len(diff) else float("nan"),
                                 "raw_p": pvalue})
    tests = pd.DataFrame(paired_tests)
    tests["bh_adjusted_p"] = np.nan
    for family, idx in tests.groupby("rq_family").groups.items():
        finite_idx = [i for i in idx if np.isfinite(tests.loc[i, "raw_p"])]
        adjusted = bh_adjust([float(tests.loc[i, "raw_p"]) for i in finite_idx])
        for i, value in zip(finite_idx, adjusted):
            tests.loc[i, "bh_adjusted_p"] = value
    atomic_csv(out / "paired_dataset_tests.csv", tests)

    dataset_summaries: dict[str, Any] = {"rank_tau": {}, "inflation": {}, "risk_width": {}, "near_match": {}}
    for calibration, g in rank_dataset_q.groupby("calibration"):
        per_dataset = g.groupby(["data_id", "dataset"])["mean_tau"].mean()
        dataset_summaries["rank_tau"][calibration] = bootstrap_median(per_dataset, rng, replicates)
    for calibration, g in inflation_dataset.groupby("calibration"):
        dataset_summaries["inflation"][calibration] = bootstrap_median(g["median_absolute_profile_inflation"], rng, replicates)
    for calibration, g in risk_dataset.groupby("calibration"):
        dataset_summaries["risk_width"][calibration] = bootstrap_median(g["median_risk_width"], rng, replicates)
    for tol, g in near_dataset.groupby("tolerance"):
        dataset_summaries["near_match"][str(tol)] = {
            "datasets_with_matches": int((g["matched_pair_count"] > 0).sum()),
            "total_pairs_descriptive_only": int(g["matched_pair_count"].sum()),
            "error_difference": bootstrap_median(g["median_absolute_error_difference"], rng, replicates),
        }

    implementation_checks = {
        "max_identity_residual": float(profiles["identity_residual"].max()),
        "max_moment_reconstruction_residual": float(forecasts["moment_reconstruction_residual"].max()),
        "stored_max_numeric_qstar_residual_from_compute": float(forecasts["q_star_residual"].max(skipna=True)),
        "max_numeric_qstar_residual": float(forecasts["q_star_audit_location_residual"].max(skipna=True)),
        "max_numeric_qstar_objective_residual": float(forecasts["q_star_audit_objective_residual"].max(skipna=True)),
        "numeric_qstar_audit_failures": int((~forecasts.loc[forecasts.q_star_status == "interior_unique", "q_star_audit_success"]).sum()),
        "decision_bound_coverage": float(decisions["bound_covered"].mean()),
        "maximum_grid_crossings": int(crossing_frame["grid_crossings"].max()),
        "calibration_failure_cells": int(len(failures)),
        "boundary_or_degenerate_forecasts": int((forecasts["q_star_status"] != "interior_unique").sum()),
    }
    checks_pass = (implementation_checks["max_identity_residual"] <= float(config["numeric_tolerance"])
                   and implementation_checks["max_moment_reconstruction_residual"] <= float(config["numeric_tolerance"])
                   and implementation_checks["max_numeric_qstar_residual"] < 1e-5
                   and implementation_checks["max_numeric_qstar_objective_residual"] <= float(config["numeric_tolerance"])
                   and implementation_checks["numeric_qstar_audit_failures"] == 0
                   and implementation_checks["decision_bound_coverage"] == 1.0
                   and implementation_checks["maximum_grid_crossings"] <= 1)
    summary = {
        "status": "PASS" if checks_pass else "FAIL", "smoke": bool(status.get("smoke")),
        "expected_units": int(status["expected_units"]), "terminal_status": status,
        "created_at": now_iso(), "valid_units": len(valid), "forecast_rows": len(forecasts),
        "profile_rows": len(profiles), "decision_rows": len(decisions), "prediction_rows": len(predictions),
        "implementation_checks_not_empirical_findings": implementation_checks,
        "dataset_level_summaries": dataset_summaries,
        "qualitative_reporting_sensitivity": {
            "dataset_split_cells": int(len(qualitative)),
            "top_model_change_fraction_descriptive": float(qualitative["top_model_changed"].mean()),
        },
        "departure_rank_association": bootstrap_median(departure_frame["spearman_departure_vs_rank_discordance"], rng, replicates),
        "aggregate_provenance": {
            "script_version": SCRIPT_VERSION,
            "aggregate_script_sha256": sha256_file(Path(__file__).resolve()),
            "compute_script_sha256": json.loads((run_dir / "RUN_MANIFEST.json").read_text(encoding="utf-8"))["script_sha256"],
            "numeric_gate_amendment": "strict bounded optimizer re-audit; empirical estimands unchanged",
        },
        "sha256": {},
    }
    for p in sorted(out.glob("*.csv")):
        summary["sha256"][p.name] = sha256_file(p)
    atomic_json(out / "summary.json", summary)
    atomic_text(out / "SHA256SUMS.txt", "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file()))
    print(json.dumps({"status": summary["status"], "smoke": summary["smoke"], "output": str(out / "summary.json")}))
    return 0 if summary["status"] == "PASS" else 2


def render_figures(args: argparse.Namespace) -> int:
    import matplotlib.pyplot as plt
    run_dir = args.run_dir.resolve()
    out = run_dir / "aggregate"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "PASS":
        raise RuntimeError("aggregate summary is not PASS")
    if summary.get("smoke"):
        raise RuntimeError("publication figures are forbidden for smoke aggregates")
    inflation = pd.read_csv(out / "inflation_dataset.csv")
    rank = pd.read_csv(out / "rank_collapse_dataset_summary.csv")
    risk = pd.read_csv(out / "risk_width_dataset.csv")
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 160})
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for method, g in rank.groupby("calibration"):
        g = g.sort_values("q")
        ax.plot(g.q, g["median"], label=method)
        ax.fill_between(g.q, g["bootstrap_ci_low"], g["bootstrap_ci_high"], alpha=0.14)
    ax.set(xlabel="Reference prevalence q", ylabel="Median Kendall tau", ylim=(-1.02, 1.02))
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(figures / "rank_collapse.png")
    fig.savefig(figures / "rank_collapse.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    data = [inflation.loc[inflation.calibration == m, "median_absolute_profile_inflation"].dropna() for m in ["raw", "sigmoid", "isotonic"]]
    ax.boxplot(data, tick_labels=["raw", "sigmoid", "isotonic"], showfliers=False)
    ax.set(ylabel="Absolute profile inflation")
    fig.tight_layout()
    fig.savefig(figures / "profile_inflation.png")
    fig.savefig(figures / "profile_inflation.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for method, g in risk.groupby("calibration"):
        vals = g.sort_values("median_risk_width")["median_risk_width"]
        ax.plot(range(len(vals)), vals.values, marker="o", ms=3, label=method)
    ax.set(xlabel="Datasets ordered within treatment", ylabel="Median identified-set width")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "risk_interval_width.png")
    fig.savefig(figures / "risk_interval_width.pdf")
    plt.close(fig)
    atomic_text(figures / "SHA256SUMS.txt", "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(figures.iterdir()) if p.is_file()))
    print(json.dumps({"status": "PASS", "figures": str(figures)}))
    return 0


def record_resource(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(run_dir)
    meminfo: dict[str, str] = {}
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
                    meminfo[key] = value.strip()
    processes = ""
    with contextlib.suppress(Exception):
        processes = subprocess.run(
            ["ps", "-eo", "user,pid,pcpu,pmem,etime,cmd", "--sort=-pcpu"],
            text=True, capture_output=True, timeout=20, check=False,
        ).stdout.splitlines()[:20]
    report = {
        "recorded_at": now_iso(), "hostname": platform.node(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "memory": meminfo,
        "disk": {"path": str(run_dir), "total_bytes": disk.total, "used_bytes": disk.used,
                 "free_bytes": disk.free, "free_gib": disk.free / (1024 ** 3)},
        "environment": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": __import__("scipy").__version__, "scikit_learn": sklearn_version,
                        "sympy": __import__("sympy").__version__},
        "thread_limits": {name: os.environ.get(name) for name in
                          ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]},
        "top_processes": processes,
    }
    atomic_json(run_dir / "RESOURCE_REPORT.json", report)
    print(json.dumps({"status": "PASS", "free_gib": report["disk"]["free_gib"]}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("verify-theory")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--project-root", type=Path)
    p.set_defaults(func=verify_theory)
    p = sub.add_parser("run-unit")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-id", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--control-kind", choices=["main", "label_shuffle", "resample_retrain"], default="main")
    p.add_argument("--control-q", type=float)
    p.set_defaults(func=run_unit_cli)
    p = sub.add_parser("run-compute")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stop-after-units", type=int, default=0)
    p.set_defaults(func=run_compute)
    p = sub.add_parser("run-controls")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--project-root", type=Path, required=True)
    p.set_defaults(func=run_controls)
    p = sub.add_parser("aggregate-results")
    p.add_argument("--run-dir", type=Path, required=True)
    p.set_defaults(func=aggregate_results)
    p = sub.add_parser("aggregate-controls")
    p.add_argument("--run-dir", type=Path, required=True)
    p.set_defaults(func=aggregate_controls)
    p = sub.add_parser("render-figures")
    p.add_argument("--run-dir", type=Path, required=True)
    p.set_defaults(func=render_figures)
    p = sub.add_parser("record-resource")
    p.add_argument("--run-dir", type=Path, required=True)
    p.set_defaults(func=record_resource)
    return parser


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    raise SystemExit(parsed.func(parsed))
