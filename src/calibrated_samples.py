"""Size of the estimated calibration error that the ten published forecasts would show in samples of the same size if they were calibrated.

python calibrated_samples.py --data <folder with C1_flares.rda and spf.gdp.long.rda> --curves <folder with recession_curves.json> --out <folder>

The forecasts stay as they are and the events are drawn from them, Y ~ Bernoulli(P), 10,000 times. Every sample gives the miscalibration component by isotonic recalibration, as in the published tables.
"""
import argparse
import bz2
import gzip
import json
from pathlib import Path

import numpy as np

from flare_curves import NAMES, PUBLISHED, Reader, isotonic
from recession_curves import DAY0, HORIZONS
from recession_curves import PUBLISHED as PUBLISHED_GDP

DRAWS = 10_000


def gdp(folder):
    """The six forecasts on the common target quarters, selected as in recession_curves.py."""
    d = Reader(bz2.decompress((folder / "spf.gdp.long.rda").read_bytes())).file()["spf.gdp.long"]
    col = {k: np.asarray(d[k], float) for k in ("DATE.FC.due", "FC.Horizon", "ID", "Prob.Forecast", "gdp.first.recess")}
    start = float((np.datetime64("1971-04-01") - DAY0).astype(int))
    table = {}
    for who, number in (("average", 0), ("forecaster 65", 65)):
        for h in HORIZONS:
            m = (col["ID"] == number) & (col["FC.Horizon"] == h) & (col["DATE.FC.due"] >= start) & ~np.isnan(col["Prob.Forecast"]) & ~np.isnan(col["gdp.first.recess"])
            table[who, h] = dict(zip(col["DATE.FC.due"][m], zip(col["Prob.Forecast"][m], col["gdp.first.recess"][m])))
    due = sorted(set.intersection(*(set(v) for v in table.values())))
    y = np.array([table["average", 1][q][1] for q in due])
    return {"%s, %d" % k: np.array([v[q][0] for q in due]) for k, v in table.items()}, y, {"%s, %d" % k: v[1] for k, v in PUBLISHED_GDP.items()}


def component(x, y):
    return float(((x - y) ** 2).mean() - ((isotonic(x, y) - y) ** 2).mean())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--draws", type=int, default=DRAWS)
    a = a.parse_args()
    d = Reader(gzip.decompress((a.data / "C1_flares.rda").read_bytes())).file()["df_C1full"]
    sets = [({k: np.asarray(d[k], float) for k in NAMES}, np.asarray(d["y"], float), {k: PUBLISHED[k][1] for k in NAMES}), gdp(a.data)]
    out = {"draws": a.draws, "forecasts": {}}
    for s, (X, y, published) in enumerate(sets):
        for i, (k, x) in enumerate(X.items()):
            seen = component(x, y)
            assert abs(seen - published[k]) < 5.01e-4, (k, seen)
            g = np.random.default_rng([20261225, s, i])
            m = np.array([component(x, (g.uniform(size=len(x)) < x).astype(float)) for _ in range(a.draws)])
            assert m.min() >= -1e-12
            r = np.sqrt(np.maximum(m, 0))
            out["forecasts"][k] = {"cases": len(x), "estimated_error": float(np.sqrt(seen)), "mean_if_calibrated": float(r.mean()), "quantiles_5_50_95": [float(q) for q in np.quantile(r, (0.05, 0.5, 0.95))],
                                   "share_at_least_as_large": float((m >= seen).mean()), "share_above_0.01": float((r > 0.01).mean()), "share_above_0.058": float((r > 0.058).mean())}
            print(k, json.dumps(out["forecasts"][k]))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "calibrated_samples.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
