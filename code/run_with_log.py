"""Run a command with durable stdout/stderr and JSON metadata logging."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--cwd", default=".")
    ap.add_argument("--artifact", action="append", default=[])
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    if not args.cmd:
        raise SystemExit("missing command")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    stdout_path = log_dir / f"{args.run_id}.stdout.txt"
    stderr_path = log_dir / f"{args.run_id}.stderr.txt"
    meta_path = log_dir / f"{args.run_id}.metadata.json"

    env_snapshot = {
        k: os.environ.get(k)
        for k in ["SOFTMCC_RESULTS_DIR", "SOFTMCC_FIGS_DIR", "SOFTMCC_DATA_DIR"]
        if os.environ.get(k) is not None
    }
    meta = {
        "run_id": args.run_id,
        "command": args.cmd,
        "cwd": str(Path(args.cwd).resolve()),
        "started_utc": started.isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "environment": env_snapshot,
        "artifacts_before": {a: sha256_file(Path(a)) for a in args.artifact},
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        proc = subprocess.run(args.cmd, cwd=args.cwd, stdout=out, stderr=err)

    ended = datetime.now(timezone.utc)
    meta.update({
        "ended_utc": ended.isoformat(),
        "duration_seconds": (ended - started).total_seconds(),
        "exit_code": proc.returncode,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "artifacts_after": {a: sha256_file(Path(a)) for a in args.artifact},
    })
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
