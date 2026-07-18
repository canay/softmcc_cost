"""Prepare deterministic dataset caches for the CostMCC experiments.

This script creates the manuscript-facing NPZ caches from project-local raw CSV
files and writes provenance metadata with source hashes and class counts. It
does not scale features globally; model-level preprocessing must be fitted
inside each train split to avoid leakage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "02_data"
META = DATA / "metadata"
SEED = 20260621


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(block_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_npz(path: Path, X: np.ndarray, y: np.ndarray, row_index: np.ndarray) -> dict:
    np.savez_compressed(path, X=X, y=y.astype(np.int64), source_row_index=row_index.astype(np.int64))
    y_counts = {str(int(k)): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "n_rows": int(len(y)),
        "n_features": int(X.shape[1]),
        "class_counts": y_counts,
        "positive_prevalence": float(np.mean(y)),
    }


def make_creditcard(raw: Path, out_dir: Path, force: bool) -> list[dict]:
    df = pd.read_csv(raw)
    if "Class" not in df.columns:
        raise ValueError("creditcard.csv must contain Class column")
    y = df["Class"].astype(int).to_numpy()
    X = df.drop(columns=["Class"]).to_numpy(dtype=np.float64)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    rng = np.random.default_rng(SEED)

    outputs = []
    for name, target_pi in [("creditcard_pi10", 0.01), ("creditcard_pi5", 0.005), ("creditcard_pi2", 0.02)]:
        out = out_dir / f"{name}.npz"
        if out.exists() and not force:
            d = np.load(out)
            outputs.append({
                "path": str(out),
                "sha256": sha256_file(out),
                "n_rows": int(d["y"].shape[0]),
                "n_features": int(d["X"].shape[1]),
                "class_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(d["y"], return_counts=True))},
                "positive_prevalence": float(np.mean(d["y"])),
                "status": "existing_not_overwritten",
            })
            continue
        n_pos = len(pos_idx)
        n_total = int(round(n_pos / target_pi))
        n_neg = n_total - n_pos
        if n_neg > len(neg_idx):
            raise ValueError(f"not enough negatives for {name}: need {n_neg}, have {len(neg_idx)}")
        # Use an independent deterministic stream per target prevalence.
        local_rng = np.random.default_rng(SEED + int(target_pi * 1_000_000))
        sel_neg = local_rng.choice(neg_idx, size=n_neg, replace=False)
        sel = np.concatenate([pos_idx, sel_neg])
        sel.sort()
        existed_before = out.exists()
        record = write_npz(out, X[sel], y[sel], sel)
        record.update({
            "status": "overwritten" if existed_before else "created",
            "source": str(raw),
            "target_positive_prevalence": target_pi,
            "selection": "all positive rows plus deterministic negative subsample without replacement",
        })
        outputs.append(record)
    return outputs


def make_iotid20(raw: Path, out_dir: Path, force: bool, n_total: int) -> dict:
    out = out_dir / "iotid20_compact.npz"
    if out.exists() and not force:
        d = np.load(out)
        return {
            "path": str(out),
            "sha256": sha256_file(out),
            "n_rows": int(d["y"].shape[0]),
            "n_features": int(d["X"].shape[1]),
            "class_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(d["y"], return_counts=True))},
            "positive_prevalence": float(np.mean(d["y"])),
            "status": "existing_not_overwritten",
        }

    df = pd.read_csv(raw)
    if "Label" not in df.columns:
        raise ValueError("IoTID20.csv must contain Label column")
    # For this manuscript's 6.4% positive setting, Normal is the minority class.
    y = (df["Label"].astype(str).str.lower() == "normal").astype(int).to_numpy()
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    target_pi = float(np.mean(y))
    n_pos = max(2, int(round(n_total * target_pi)))
    n_neg = n_total - n_pos
    if n_pos > len(pos_idx) or n_neg > len(neg_idx):
        raise ValueError("requested IoTID20 compact cache exceeds available class counts")

    rng = np.random.default_rng(SEED + 64)
    sel = np.concatenate([
        rng.choice(pos_idx, size=n_pos, replace=False),
        rng.choice(neg_idx, size=n_neg, replace=False),
    ])
    sel.sort()

    drop_cols = {"Flow_ID", "Src_IP", "Dst_IP", "Timestamp", "Label", "Cat", "Sub_Cat"}
    feature_cols = [c for c in df.columns if c not in drop_cols]
    Xdf = df.loc[sel, feature_cols].apply(pd.to_numeric, errors="coerce")
    X = Xdf.to_numpy(dtype=np.float64)
    X[~np.isfinite(X)] = np.nan
    existed_before = out.exists()
    record = write_npz(out, X, y[sel], sel)
    record.update({
        "status": "overwritten" if existed_before else "created",
        "source": str(raw),
        "target_positive_prevalence": target_pi,
        "selection": "deterministic stratified compact subsample; positive class is Normal",
        "feature_columns": feature_cols,
        "dropped_columns": sorted(drop_cols),
    })
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing caches")
    ap.add_argument("--iot-total", type=int, default=50000, help="IoTID20 compact cache size")
    args = ap.parse_args()

    META.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "project_root": str(PROJECT),
        "raw_sources": {},
        "outputs": {},
        "leakage_note": (
            "Caches contain numeric features and labels only. No target encoding, "
            "global scaling, or model fitting is performed here; imputation/scaling "
            "must be fitted inside each training split."
        ),
    }

    credit_raw = DATA / "creditcard.csv"
    iot_raw = DATA / "IoTID20.csv"
    manifest["raw_sources"]["creditcard.csv"] = {
        "path": str(credit_raw),
        "sha256": sha256_file(credit_raw),
        "bytes": credit_raw.stat().st_size,
    }
    manifest["raw_sources"]["IoTID20.csv"] = {
        "path": str(iot_raw),
        "sha256": sha256_file(iot_raw),
        "bytes": iot_raw.stat().st_size,
    }

    manifest["outputs"]["creditcard"] = make_creditcard(credit_raw, DATA, args.force)
    manifest["outputs"]["iotid20"] = make_iotid20(iot_raw, DATA, args.force, args.iot_total)

    out = META / "costmcc_cache_manifest_20260621.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
