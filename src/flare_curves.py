"""Expected cost at every threshold of the four published flare forecasts against the intervals that their scores imply.

python flare_curves.py --data <folder with C1_flares.rda> --out <folder>

Data: replication package of Dimitriadis, Gneiting, Jordan and Vogel (2024), github.com/TimoDimi/replication_triptych, file data/C1_flares.rda.
The file is read by the small reader below (R serialization, XDR); no R is needed. The published Table 1 has to be reproduced first.
"""
import argparse
import gzip
import json
import struct
from pathlib import Path

import numpy as np

from rule_lib import constant_risk, excludes, lower, upper

NAMES = ("NOAA", "SIDC", "ASSA", "MCSTAT")
PUBLISHED = {"NOAA": (0.144, 0.006, 0.205), "SIDC": (0.172, 0.014, 0.263), "ASSA": (0.184, 0.007, 0.273), "MCSTAT": (0.193, 0.034, 0.275)}   # Brier score, MCB, misclassification rate


class Reader:
    """Reads the objects of an .rda file: lists, data frames, numbers, strings."""

    def __init__(self, raw):
        self.b, self.i, self.refs = raw, 0, []

    def int(self):
        v = struct.unpack_from(">i", self.b, self.i)[0]
        self.i += 4
        return v

    def take(self, n):
        v = self.b[self.i:self.i + n]
        self.i += n
        return v

    def file(self):
        assert self.take(5) in (b"RDX2\n", b"RDX3\n") and self.take(2) == b"X\n"
        version = self.int()
        self.int(), self.int()
        if version == 3:
            self.take(self.int())
        return self.item()

    def item(self, flags=None):
        flags = self.int() if flags is None else flags
        kind, attr, tag = flags & 0xFF, bool(flags & 0x200), bool(flags & 0x400)
        if kind in (254, 253, 242, 241, 251, 252):
            return None
        if kind == 255:
            return self.refs[(flags >> 8 or self.int()) - 1]
        if kind == 1:
            s = self.item()
            self.refs.append(s)
            return s
        if kind == 2:                                                   # pairlist
            out = {}
            while True:
                if attr:
                    self.item()
                name = self.item() if tag else len(out)
                out[name] = self.item()
                flags = self.int()
                kind, attr, tag = flags & 0xFF, bool(flags & 0x200), bool(flags & 0x400)
                if kind == 254:
                    return out
                if kind != 2:                                           # dotted pair, used by wrapped vectors
                    out["rest"] = self.item(flags)
                    return out
        if kind == 9:
            n = self.int()
            return None if n == -1 else self.take(n).decode("utf-8", "replace")
        if kind == 238:                                                 # compact sequence
            info, state, _ = self.item(), self.item(), self.item()
            if "compact_intseq" in str(info):
                n, start, step = state
                return np.arange(n) * step + start
            assert "wrap_" in str(info) or "deferred_string" in str(info), info
            return state[0]
        n = self.int()
        if kind in (10, 13):
            v = np.frombuffer(self.take(4 * n), ">i4").astype(float)
            v[v == -2147483648] = np.nan
        elif kind == 14:
            v = np.frombuffer(self.take(8 * n), ">f8").astype(float)
        elif kind == 16:
            v = [self.item() for _ in range(n)]
        elif kind == 19:
            v = [self.item() for _ in range(n)]
        else:
            raise ValueError("type %d" % kind)
        a = self.item() if attr else None
        if a and "names" in a and kind == 19:
            return dict(zip(a["names"], v))
        if a and "levels" in a:
            return [None if np.isnan(x) else a["levels"][int(x) - 1] for x in v]
        return v


def isotonic(x, y):
    """Pool-adjacent-violators over the distinct forecast values; returns the recalibrated value of every case."""
    u, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    m = np.bincount(inv, weights=y) / n
    blocks = []
    for v, w in zip(m, n):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
            b, a = blocks.pop(), blocks.pop()
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]])
    return np.concatenate([np.full(k, v) for v, _, k in blocks])[inv]


def cost(t, x, y):
    """Mean cost at threshold t with action at x >= t."""
    act = x[None] >= t[:, None]
    return (t[:, None] * (act & (y[None] == 0)) + (1 - t)[:, None] * (~act & (y[None] == 1))).mean(1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    d = Reader(gzip.decompress((a.data / "C1_flares.rda").read_bytes())).file()["df_C1full"]
    y = np.asarray(d["y"], float)
    X = {k: np.asarray(d[k], float) for k in NAMES}
    assert not np.isnan(y).any() and all(not np.isnan(v).any() for v in X.values())
    pi, V = y.mean(), y.mean() * (1 - y.mean())
    t = np.linspace(0.001, 0.999, 999)
    out = {"days": len(y), "event_rate": float(pi), "V": float(V), "forecasts": {}, "settled": {}, "columns": [k for k in d if k != "y"]}
    curves = {"t": t, "constant": constant_risk(t, pi)}
    for k in NAMES:
        x = X[k]
        B = float(((x - y) ** 2).mean())
        g = isotonic(x, y)
        mcb = B - float(((g - y) ** 2).mean())
        half = float(cost(np.array([0.5]), x, y)[0])
        ties = float((x == 0.5).mean())
        pub = PUBLISHED[k]
        assert abs(B - pub[0]) < 5.01e-4 and abs(mcb - pub[1]) < 5.01e-4 and abs(2 * half - pub[2]) <= 5.01e-4 + ties, (k, B, mcb, half, ties)
        r = np.sqrt(mcb)
        R = cost(t, x, y)
        lo0, hi0 = lower(t, pi, B, 0.0), np.minimum(B, constant_risk(t, pi))
        lo1, hi1 = lower(t, pi, B, r), upper(t, B, r)
        out["forecasts"][k] = {"brier": B, "mcb": mcb, "calibration_error": float(r), "skill": 1 - B / V, "distinct_values": int(len(np.unique(x))), "rms_distance_to_recalibrated": float(np.sqrt(((x - g) ** 2).mean())),
                               "outside_calibrated_interval": float(((R < lo0 - 1e-12) | (R > hi0 + 1e-12)).mean()), "outside_interval_with_error": float(((R < lo1 - 1e-12) | (R > hi1 + 1e-12)).mean()),
                               "above_constant": float((R > constant_risk(t, pi) + 1e-12).mean()), "useful_range_if_calibrated": [B / (1 - pi), 1 - B / pi]}
        curves.update({k: R, k + "_lo0": lo0, k + "_hi0": hi0, k + "_lo1": lo1, k + "_hi1": hi1})
    for i, j in enumerate(NAMES):
        for k in NAMES[i + 1:]:
            f, h = out["forecasts"][j], out["forecasts"][k]
            e = excludes(t, pi, f["brier"], 0.0, h["brier"], 0.0)
            z = excludes(t, pi, f["brier"], f["calibration_error"], h["brier"], h["calibration_error"])
            out["settled"][j + " and " + k] = {"if_calibrated": [float(t[e].min()), float(t[e].max())] if e.any() else None, "with_reported_errors": bool(z.any()), "first_has_smaller_cost": float((curves[j] < curves[k] - 1e-12).mean()), "first_has_larger_cost": float((curves[j] > curves[k] + 1e-12).mean()),
                                              "smaller_where_settled": float((curves[j][e] < curves[k][e]).mean()) if e.any() else None}
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "flare_curves.npz", **curves)
    (a.out / "flare_curves.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
