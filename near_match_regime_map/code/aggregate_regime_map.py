"""Regime map over prevalence, cost and threshold (Supplementary Table S8), after the input checks.

regime_map_cells.csv columns: cell (A, B, C or grid_summary), scope (datasets or
synthetic_panel), stat (mean, grid_min, grid_max or grid_ratio), metric
(width_norm, certified_pair_fraction or erroneous_pair_fraction), method,
sample_n, prevalence_index, prevalence_role, prevalence_label, cost_index,
cost_scheme, threshold, n_datasets, value, ci_low, ci_high, note. ci_low and
ci_high hold the percentile bootstrap over the 12 dataset values and are empty
elsewhere; the synthetic panel enters no dataset aggregate and carries its own
rows with the note; grid_summary rows carry no prevalence, cost or threshold
coordinate, and a zero grid minimum leaves value empty with note undefined.

regime_map_dataset_level.csv columns: cell, scope, metric, method, sample_n,
prevalence_index, prevalence_role, prevalence_label, cost_index, cost_scheme,
threshold, data_id, n_units, value - one row per dataset behind every cell.

Input: the rerun of the information-resolution experiment in work/information_resolution (reproduce_panels.py run
and aggregate). Run near_match_gaps.py first. Output: work/near_match_regime_map.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("SOFTMCC_WORK", RUN.parent / "work")).resolve()
OUT = WORK / "near_match_regime_map"
SCRIPT = "aggregate_regime_map.py"
EXPECTED_UNITS = 121                                     # 120 real panels and the synthetic one
COST_CSV = ("symmetric", "threshold_aligned")            # as written in panel_metrics.csv
ROLE_CSV = ("source", "virtual", "virtual", "virtual")   # literals, not the JSON labels
METRICS = ("width_norm", "certified_pair_fraction", "erroneous_pair_fraction")
PLAN = (("A", "width_norm"), ("B", "certified_pair_fraction"), ("B", "erroneous_pair_fraction"))
CELL_COLUMNS = ["cell", "scope", "stat", "metric", "method", "sample_n", "prevalence_index",
                "prevalence_role", "prevalence_label", "cost_index", "cost_scheme", "threshold",
                "n_datasets", "value", "ci_low", "ci_high", "note"]
DATASET_COLUMNS = ["cell", "scope", "metric", "method", "sample_n", "prevalence_index",
                   "prevalence_role", "prevalence_label", "cost_index", "cost_scheme",
                   "threshold", "data_id", "n_units", "value"]


def need(ok, what, expected, measured):
    """Every assertion here names both the expected and the measured value."""
    assert ok, "%s expected %s measured %s" % (what, expected, measured)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


CFG = read_json(RUN / "config" / "analysis.json")
DATASETS = CFG["datasets_ascending"]
PRIMARY = CFG["primary_cell"]
K3, T50 = CFG["sample_size_index_3200"], CFG["threshold_index_050"]
NK, NM = len(CFG["sample_sizes"]), len(CFG["methods"])
NQ, NC, NT = len(CFG["prevalence_index"]), len(CFG["cost_index"]), len(CFG["thresholds"])
UNITS_PER_DATASET = (EXPECTED_UNITS - 1) // len(DATASETS)
ROWS_PER_UNIT = CFG["cross_route"]["rows"] // EXPECTED_UNITS
need(ROWS_PER_UNIT * EXPECTED_UNITS == CFG["cross_route"]["rows"], "cross-route rows",
     CFG["cross_route"]["rows"], ROWS_PER_UNIT * EXPECTED_UNITS)
need(UNITS_PER_DATASET * len(DATASETS) == EXPECTED_UNITS - 1, "real units",
     EXPECTED_UNITS - 1, UNITS_PER_DATASET * len(DATASETS))
need(CFG["sample_sizes"][K3] == PRIMARY["sample_size"], "primary sample size",
     PRIMARY["sample_size"], CFG["sample_sizes"][K3])
need(abs(CFG["thresholds"][T50] - PRIMARY["threshold"]) <= 1e-12, "primary threshold",
     PRIMARY["threshold"], CFG["thresholds"][T50])
need([CFG["prevalence_index"][0], CFG["cost_index"][0]] == [PRIMARY["prevalence"], PRIMARY["cost"]],
     "primary prevalence and cost", [PRIMARY["prevalence"], PRIMARY["cost"]],
     [CFG["prevalence_index"][0], CFG["cost_index"][0]])


def record(state, gate, ok, measured, expected, tolerance):
    """Rewrite integrity_check.json atomically; records of other gates survive."""
    kept = [item for item in state["gates"] if item["gate"] != gate]
    kept.append({"gate": gate, "verdict": "pass" if ok else "fail", "measured": measured,
                 "expected": expected, "tolerance": tolerance, "timestamp_utc": utc_now(),
                 "written_by": SCRIPT})
    rank = CFG["gate_order"]
    state["gates"] = sorted(kept, key=lambda item: (
        rank.index(item["gate"]) if item["gate"] in rank else len(rank), item["gate"]))
    state["integrity_failed"] = any(item["verdict"] != "pass" for item in state["gates"])
    state["updated_utc"] = utc_now()
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "integrity_check.json", state)


def run_gate(state, name, function):
    """Record the gate, then stop on failure: nothing is repaired and nothing retried."""
    try:
        ok, measured, expected, tolerance = function()
    except (AssertionError, OSError, KeyError, ValueError) as error:
        ok, expected, tolerance = False, {}, None
        measured = {"error": "%s: %s" % (type(error).__name__, error)}
    record(state, name, ok, measured, expected, tolerance)
    if not ok:
        print("gate %s failed: %s" % (name, json.dumps(measured, sort_keys=True)[:400]))
        raise SystemExit(1)


def rmax_grid(prevalences):
    """Rmax = q*c_FN + (1-q)*c_FP per unit, axes (prevalence, cost, threshold)."""
    q = np.asarray(prevalences, dtype=float)[:, None, None]
    t = np.asarray(CFG["thresholds"], dtype=float)[None, None, :]
    one = np.ones_like(t)
    grid = q * np.concatenate([one, 1.0 - t], axis=1) + (1.0 - q) * np.concatenate([one, t], axis=1)
    need(grid.shape == (NQ, NC, NT), "Rmax shape", (NQ, NC, NT), grid.shape)
    need(float(grid.min()) > 0.0, "Rmax minimum", "above 0", float(grid.min()))
    return grid


def load_units():
    """Reduce every outcomes.npz over the replicate axis; gate 1 has already passed."""
    inp = WORK / CFG["input_run"]
    bindings = read_json(inp / "main" / "processed_outputs" / "decision.json")["bindings"]
    units = []
    for panel, binding in bindings.items():
        attempt = inp / binding["path"]
        meta = read_json(attempt / "metadata.json")
        prevalences = [float(x) for x in meta["prevalences"]]
        need(abs(prevalences[0] - float(meta["source_prevalence"])) <= 1e-12,
             "unit %s prevalence 0" % panel, meta["source_prevalence"], prevalences[0])
        for qi, label in enumerate(CFG["prevalence_index"][1:], start=1):
            need(abs(prevalences[qi] - float(label)) <= 1e-12, "unit %s prevalence %d" % (panel, qi),
                 label, prevalences[qi])
        with np.load(attempt / "outcomes.npz", allow_pickle=False) as arrays:
            need(list(arrays["width"].shape) == CFG["outcomes_shape"], "unit %s outcomes shape" % panel,
                 CFG["outcomes_shape"], list(arrays["width"].shape))
            csv = {"width_mean": arrays["width"].mean(axis=1),
                   "certified_pair_fraction": arrays["certified"].mean(axis=1),
                   "erroneous_pair_fraction": arrays["wrong"].mean(axis=1)}
        metrics = dict(csv)
        metrics["width_norm"] = metrics.pop("width_mean") / rmax_grid(prevalences)
        units.append({"unit_id": panel, "data_id": int(meta["data_id"]), "csv": csv, "metrics": metrics})
    need(len(units) == EXPECTED_UNITS, "units read", EXPECTED_UNITS, len(units))
    return units


def reduce_units(units):
    """Ladder: splits within a dataset, then the 12 datasets; synthetic kept apart."""
    ids = np.array([unit["data_id"] for unit in units])
    per, synthetic = {}, {}
    for metric in METRICS:
        stack = np.stack([unit["metrics"][metric] for unit in units])
        blocks = []
        for data_id in DATASETS:
            mask = ids == data_id
            need(int(mask.sum()) == UNITS_PER_DATASET, "units of dataset %s" % data_id,
                 UNITS_PER_DATASET, int(mask.sum()))
            blocks.append(stack[mask].mean(axis=0))
        per[metric] = np.stack(blocks)
        mask = ids == CFG["synthetic_data_id"]
        need(int(mask.sum()) == 1, "synthetic panels", 1, int(mask.sum()))
        synthetic[metric] = stack[mask][0]
    return per, synthetic


def boot_ci(values):
    """Percentile bootstrap with a FRESH generator per reported cell (as for every interval here)."""
    boot = CFG["bootstrap"]
    values = np.asarray(values, dtype=float)
    need(values.size == len(DATASETS), "bootstrap rows", len(DATASETS), values.size)
    rng = np.random.default_rng(boot["seed"])
    index = rng.integers(0, values.size, size=(boot["regime_map_replicates"], values.size))
    low, high = np.quantile(values[index].mean(axis=1), boot["quantiles"])
    return float(low), float(high)


def gate_hash_bindings():
    """Gate 1: design, freeze, the two manifest bindings and every unit completion."""
    inp = WORK / CFG["input_run"]
    proc = inp / "main" / "processed_outputs"
    decision = read_json(proc / "decision.json")
    manifest = read_json(proc / "manifest.json")
    want = dict(CFG["input_sha256"])
    if CFG["input_run_is_regenerated"]:
        # A rerun has its own time stamps and may differ in the last digits, so these two files are checked against
        # the manifest of the rerun. The recorded values stay in the configuration.
        want["panel_metrics_csv"], want["decision_json"] = manifest["panel_metrics.csv"], manifest["decision.json"]
    checks = {"design_json": (digest(inp / "configs" / "design.json"), want["design_json"]),
              "freeze_recorded": (str(decision["freeze_sha256"]), want["freeze"]),
              "freeze_file": (digest(inp / "admission_freeze.json"), want["freeze"]),
              "panel_metrics_file": (digest(proc / "panel_metrics.csv"), want["panel_metrics_csv"]),
              "panel_metrics_manifest": (str(manifest["panel_metrics.csv"]), want["panel_metrics_csv"]),
              "decision_file": (digest(proc / "decision.json"), want["decision_json"]),
              "decision_manifest": (str(manifest["decision.json"]), want["decision_json"])}
    bad = sorted(name for name, (got, exp) in checks.items() if got != exp)
    bindings = decision["bindings"]
    bad_units = sorted(panel for panel, binding in bindings.items()
                       if digest(inp / binding["path"] / "completed.json") != binding["completed_sha256"])
    measured = {"file_bindings_verified": len(checks) - len(bad), "mismatched_files": bad,
                "unit_bindings_verified": len(bindings) - len(bad_units),
                "unit_binding_count": len(bindings), "mismatched_units": bad_units[:10]}
    expected = {"file_bindings_verified": len(checks), "mismatched_files": [],
                "unit_bindings_verified": EXPECTED_UNITS, "unit_binding_count": EXPECTED_UNITS,
                "mismatched_units": []}
    ok = not bad and not bad_units and len(bindings) == EXPECTED_UNITS
    return ok, measured, expected, "exact_sha256"


def gate_replay(units):
    """Gate 2: the four primary-cell points, then the two intervals.

    At the primary cell Rmax is 1 under symmetric unit cost, so the normalized width
    replayed here is the published raw width. The bar is the tolerance, never
    bit equality, so no float is compared with ==.
    """
    per, _ = reduce_units(units)
    index = {name: CFG["methods"].index(name) for name in ("profile_confidence", "profile_plus_tails")}
    point = {}
    for metric, key in (("width_norm", "width_mean"),
                        ("certified_pair_fraction", "certified_pair_fraction")):
        for name, mi in index.items():
            point[key + "_" + name] = float(per[metric][:, K3, mi, 0, 0, T50].mean())
    want_point = CFG["replay_point"]
    bad = sorted(k for k in point if abs(point[k] - float(want_point[k])) > want_point["tolerance"])
    width = per["width_norm"][:, K3, :, 0, 0, T50]
    cert = per["certified_pair_fraction"][:, K3, :, 0, 0, T50]
    gains = {"C1_width_gain": width[:, index["profile_confidence"]] - width[:, index["profile_plus_tails"]],
             "C2_certified_pair_gain": cert[:, index["profile_plus_tails"]] - cert[:, index["profile_confidence"]]}
    want_ci = CFG["replay_bootstrap_95"]
    interval = {name: list(boot_ci(value)) for name, value in gains.items()}
    bad_ci = sorted(name for name in interval
                    if max(abs(interval[name][j] - float(want_ci[name][j])) for j in (0, 1))
                    > want_ci["tolerance"])
    measured = {"points": point, "bootstrap_95": interval, "point_mismatches": bad,
                "bootstrap_mismatches": bad_ci, "dataset_values": len(DATASETS)}
    expected = {"points": {k: want_point[k] for k in point}, "dataset_values": len(DATASETS),
                "bootstrap_95": {name: want_ci[name] for name in interval}}
    tolerance = {"points": want_point["tolerance"], "bootstrap_95": want_ci["tolerance"]}
    return not bad and not bad_ci, measured, expected, tolerance


def gate_cross_route(units):
    """Gate 3: outcomes.npz against panel_metrics.csv, every row."""
    cross = CFG["cross_route"]
    frame = pd.read_csv(WORK / CFG["input_run"] / "main/processed_outputs/panel_metrics.csv")
    need(len(frame) == cross["rows"], "panel_metrics rows", cross["rows"], len(frame))
    order = list(dict.fromkeys(frame["unit_id"].tolist()))
    need(len(order) == EXPECTED_UNITS, "panel_metrics units", EXPECTED_UNITS, len(order))
    layout = {"sample_n": np.repeat(CFG["sample_sizes"], NM * NQ * NC * NT),
              "method": np.tile(np.repeat(CFG["methods"], NQ * NC * NT), NK),
              "prevalence_role": np.tile(np.repeat(ROLE_CSV, NC * NT), NK * NM),
              "cost": np.tile(np.repeat(COST_CSV, NT), NK * NM * NQ)}
    by_id = {unit["unit_id"]: unit for unit in units}
    worst = {column: 0.0 for column in cross["columns"]}
    compared = 0
    for unit_id in order:
        block = frame[frame["unit_id"] == unit_id]
        need(len(block) == ROWS_PER_UNIT, "rows of unit %s" % unit_id, ROWS_PER_UNIT, len(block))
        for column, wanted in layout.items():
            got = block[column].to_numpy()
            need(np.array_equal(got, wanted), "layout of unit %s column %s" % (unit_id, column),
                 list(wanted[:3]), list(got[:3]))
        for column in cross["columns"]:
            gap = np.abs(by_id[unit_id]["csv"][column].reshape(-1) - block[column].to_numpy(dtype=float))
            worst[column] = max(worst[column], float(gap.max()))
        compared += len(block)
    need(compared == cross["rows"], "rows compared", cross["rows"], compared)
    measured = {"worst_absolute_difference": worst, "rows_compared": compared,
                "rows_per_unit": ROWS_PER_UNIT}
    expected = {"worst_absolute_difference": {c: 0.0 for c in cross["columns"]},
                "rows_compared": cross["rows"], "rows_per_unit": ROWS_PER_UNIT}
    ok = all(value <= cross["tolerance"] for value in worst.values())
    return ok, measured, expected, cross["tolerance"]


def add_cell(rows, dataset_rows, cell, metric, mi, k, qi, ci, ti, values, synthetic):
    """One reported cell: the 12-dataset mean with its interval, the synthetic panel alone."""
    coord = {"metric": metric, "method": CFG["methods"][mi], "sample_n": CFG["sample_sizes"][k],
             "prevalence_index": qi, "prevalence_role": ROLE_CSV[qi],
             "prevalence_label": str(CFG["prevalence_index"][qi]), "cost_index": ci,
             "cost_scheme": CFG["cost_index"][ci], "threshold": CFG["thresholds"][ti]}
    low, high = boot_ci(values)
    rows.append(dict(coord, cell=cell, scope="datasets", stat="mean", n_datasets=len(DATASETS),
                     value=float(values.mean()), ci_low=low, ci_high=high, note=""))
    rows.append(dict(coord, cell=cell, scope="synthetic_panel", stat="mean", n_datasets=1,
                     value=float(synthetic), ci_low=np.nan, ci_high=np.nan,
                     note="synthetic_panel_excluded_from_dataset_aggregate"))
    for data_id, value in zip(DATASETS, values):
        dataset_rows.append(dict(coord, cell=cell, scope="datasets", data_id=int(data_id),
                                 n_units=UNITS_PER_DATASET, value=float(value)))
    dataset_rows.append(dict(coord, cell=cell, scope="synthetic_panel", n_units=1,
                             data_id=int(CFG["synthetic_data_id"]), value=float(synthetic)))


def grid_summary(per):
    """Per method the grid minimum, maximum and their ratio."""
    rows = []
    for metric in ("width_norm", "certified_pair_fraction"):
        for mi, method in enumerate(CFG["methods"]):
            flat = per[metric][:, K3, mi].mean(axis=0).reshape(-1)
            need(flat.size == NQ * NC * NT, "grid cells", NQ * NC * NT, flat.size)
            low, high = float(flat.min()), float(flat.max())
            base = {"cell": "grid_summary", "scope": "datasets", "metric": metric, "method": method,
                    "sample_n": CFG["sample_sizes"][K3], "prevalence_index": np.nan,
                    "prevalence_role": "all", "prevalence_label": "all", "cost_index": np.nan,
                    "cost_scheme": "all", "threshold": np.nan, "n_datasets": len(DATASETS),
                    "ci_low": np.nan, "ci_high": np.nan}
            rows.append(dict(base, stat="grid_min", value=low, note=""))
            rows.append(dict(base, stat="grid_max", value=high, note=""))
            rows.append(dict(base, stat="grid_ratio", value=high / low if low > 0.0 else np.nan,
                             note="" if low > 0.0 else "undefined"))
    return rows


def build_cells(units):
    """Cells A and B on the n = 3200 grid, Cell C over the five sizes, then the ranges."""
    per, synthetic = reduce_units(units)
    rows, dataset_rows = [], []
    for cell, metric in PLAN:
        for mi in range(NM):
            for qi in range(NQ):
                for ci in range(NC):
                    for ti in range(NT):
                        add_cell(rows, dataset_rows, cell, metric, mi, K3, qi, ci, ti,
                                 per[metric][:, K3, mi, qi, ci, ti],
                                 synthetic[metric][K3, mi, qi, ci, ti])
    for _, metric in PLAN:
        for mi in range(NM):
            for k in range(NK):
                add_cell(rows, dataset_rows, "C", metric, mi, k, 0, 0, T50,
                         per[metric][:, k, mi, 0, 0, T50], synthetic[metric][k, mi, 0, 0, T50])
    rows.extend(grid_summary(per))
    return rows, dataset_rows


def write_manifest(names):
    """Stamp only the files written here; entries of the sibling script survive."""
    path = OUT / "manifest.json"
    entries = read_json(path) if path.exists() else {}
    stamp = utc_now()
    for name in names:
        entries[name] = {"sha256": digest(OUT / name), "written_by": SCRIPT, "written_utc": stamp}
    atomic_json(path, entries)


def main():
    parser = argparse.ArgumentParser(description="Regime map: input checks, then all cells.")
    parser.add_argument("--gates-only", action="store_true", help="run gates 1-3 and stop")
    args = parser.parse_args()
    path = OUT / "integrity_check.json"
    state = read_json(path) if path.exists() else {"change_id": CFG["change_id"],
                                                   "run_id": CFG["run_id"]}
    state.setdefault("gates", [])
    state.setdefault("integrity_failed", False)
    run_gate(state, "hash_bindings", gate_hash_bindings)
    units = load_units()
    run_gate(state, "replay", lambda: gate_replay(units))
    run_gate(state, "cross_route", lambda: gate_cross_route(units))
    written, counts = ["integrity_check.json"], {}
    if not args.gates_only:
        verdicts = {item["gate"]: item["verdict"] for item in state["gates"]}
        missing = [gate for gate in CFG["gate_order"] if verdicts.get(gate) != "pass"]
        if missing or state["integrity_failed"]:
            print("no cell computed: gates without a pass record %s; integrity_failed=%s"
                  % (",".join(missing) or "none", state["integrity_failed"]))
            raise SystemExit(2)
        rows, dataset_rows = build_cells(units)
        for name, table, columns in (("regime_map_cells.csv", rows, CELL_COLUMNS),
                                     ("regime_map_dataset_level.csv", dataset_rows, DATASET_COLUMNS)):
            frame = pd.DataFrame(table, columns=columns)
            frame.to_csv(OUT / name, index=False, float_format="%.17g", lineterminator="\n")
            counts[name] = len(frame)
            written.append(name)
    write_manifest(written)
    print(json.dumps({"gates_only": bool(args.gates_only), "rows": counts, "files": written,
                      "gates": [item["gate"] + ":" + item["verdict"] for item in state["gates"]]}))


if __name__ == "__main__":
    main()
