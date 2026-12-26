"""Downloads the candidate datasets from OpenML, checks them and stores a compact copy. No model, no split, no result.

python fetch_data.py --ids ids.json --out <data folder> [--workers N] [--max-rows 200000]

For every data id: the OpenML file through scikit-learn (which checks the MD5 of the server), a seeded row sample if the table is larger than --max-rows,
the binary target with the rule of the earlier audit (the rarer class is positive; with equal counts the label that sorts last), one pickle file and one JSON record.
A finished id is skipped when its record and the SHA-256 of its pickle agree.
"""
import argparse
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

SAMPLE_SEED = 20261224


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(path, text):
    tmp = path.with_name(path.name + ".tmp%d" % os.getpid())
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def fetch(did, out, max_rows):
    try:
        return fetch_one(did, out, max_rows)
    except Exception as e:  # noqa: BLE001 - some errors of the HTTP layer cannot be sent between processes
        raise RuntimeError("%d: %s: %s" % (did, type(e).__name__, e)) from None


def fetch_one(did, out, max_rows):
    rec, pkl = out / ("d%d.json" % did), out / ("d%d.pkl" % did)
    if rec.exists() and pkl.exists():
        r = json.loads(rec.read_text(encoding="utf-8"))
        if r.get("status") == "complete" and r.get("pickle_sha256") == sha(pkl):
            return did, "skipped_validated", r["n"], r["p"], 0.0
    t0 = time.time()
    b = fetch_openml(data_id=did, as_frame=True, parser="pandas", data_home=str(out / "openml_cache"), n_retries=4, delay=5)
    x, target = b.data, pd.Series(b.target).astype("string")
    if target.isna().any():
        keep = ~target.isna()
        x, target = x[keep.to_numpy()], target[keep]
    counts = target.value_counts()
    assert len(counts) == 2, "%d: target has %d classes" % (did, len(counts))
    order = sorted((int(counts[k]), str(k)) for k in counts.index)
    positive = order[0][1] if order[0][0] < order[1][0] else max(order[0][1], order[1][1])
    y = (target.astype(str).to_numpy() == positive).astype(np.int8)
    n_all, share_all = len(y), float(y.mean())
    rows = np.arange(n_all)
    if n_all > max_rows:
        rows = np.sort(np.random.default_rng([SAMPLE_SEED, did]).choice(n_all, size=max_rows, replace=False))
        x, y = x.iloc[rows], y[rows]
    x = x.reset_index(drop=True)
    tmp = pkl.with_name(pkl.name + ".tmp%d" % os.getpid())
    pd.to_pickle({"x": x, "y": y, "rows": rows}, tmp)
    os.replace(tmp, pkl)
    d = b.details
    r = {"status": "complete", "data_id": did, "name": d.get("name"), "version": d.get("version"), "target": d.get("default_target_attribute"), "licence": d.get("licence"), "url": d.get("url"), "parquet_url": d.get("parquet_url"),
         "md5_checksum_openml": d.get("md5_checksum"), "upload_date": d.get("upload_date"), "positive_label": positive, "n_full": n_all, "positive_share_full": share_all, "n": len(y), "p": int(x.shape[1]), "positive_share": float(y.mean()),
         "numeric_columns": int(x.select_dtypes(include=[np.number, "bool"]).shape[1]), "missing_cells": int(x.isna().sum().sum()), "duplicate_rows": int(x.assign(_y=y).duplicated().sum()) if len(x) <= 120000 else None,
         "row_index_sha256": hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest(), "pickle_sha256": sha(pkl), "pickle_bytes": pkl.stat().st_size, "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "acquisition_command": "sklearn.datasets.fetch_openml(data_id=%d, as_frame=True, parser='pandas')" % did, "seconds": round(time.time() - t0, 1)}
    write(rec, json.dumps(r, indent=1) + "\n")
    return did, "complete", r["n"], r["p"], r["seconds"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ids", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--max-rows", type=int, default=200000)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids = [int(x) for x in json.loads(a.ids.read_text(encoding="utf-8"))["ids"]]
    failed = {}
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(fetch, i, a.out, a.max_rows): i for i in ids}
        for k, j in enumerate(as_completed(jobs), 1):
            i = jobs[j]
            try:
                print("%2d/%d %s" % (k, len(ids), j.result()), flush=True)
            except Exception as e:  # noqa: BLE001 - every failure is recorded and reported
                failed[i] = repr(e)
                print("%2d/%d %d FAILED %r" % (k, len(ids), i, e), flush=True)
                traceback.print_exc()
            write(a.out / "progress.json", json.dumps({"percent": round(100 * k / len(ids), 1), "done": k, "planned": len(ids), "failed": failed, "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
    print("finished, failed:", failed)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
