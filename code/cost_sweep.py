"""cost_sweep.py - Cost-ratio sensitivity sweep for SoftMCC_Cost.

Deliverable: show in which cost regime the cost-sensitive selector helps.
For each dataset and a grid of cost ratios r = c_fn/c_fp in {1,2,5,10,20}, we
run the same Study-A selection protocol as cost_chunk.py but OVERRIDE the
dataset cost ratio with the swept r. cs-SoftMCC uses r; the baselines stay
cost-agnostic. We log selection regret (oracle_nb - selected_nb) at the Bayes
threshold t* = c_fp/(c_fp+c_fn) implied by r, per (dataset, repeat, ratio,
metric). No fabricated numbers; everything from real fits.

At r=1 cs-SoftMCC reduces exactly to SoftMCC (Proposition P2), so the r=1 column
is a built-in control: cs-SoftMCC and SoftMCC must give identical regret there.

Usage:  python3 cost_sweep.py <dataset_key> <r_from> <r_to>
Appends to results/cost_sweep.csv; resume-safe (skips done repeats per dataset).
"""
import os, sys, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cost_chunk import (load, pool, score_all, RESULTS, SEED, METRICS)
from costmcc import cs_soft_mcc, cost_net_benefit, bayes_threshold

RATIO_GRID = [1.0, 2.0, 5.0, 10.0, 20.0]   # r = c_fn / c_fp, c_fp fixed at 1
ALL_KEYS = ["bc", "synth5", "synth1", "cc10", "cc5", "iot", "cc2", "synth10", "synth2"]


def done_repeats_sweep(label):
    p = os.path.join(RESULTS, "cost_sweep.csv")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return set()
    df = pd.read_csv(p)
    return set(df[df.dataset == label].repeat.unique())


def run(key, r_from, r_to):
    label, X, y = load(key)
    have = done_repeats_sweep(label)
    out_rows = []
    for rep in range(r_from, r_to):
        if rep in have:
            print(f"[sweep:{label}] repeat {rep} done, skip", flush=True); continue
        s = SEED + rep
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=s)
        Xtr2, Xva, ytr2, yva = train_test_split(Xtr, ytr, test_size=0.30, stratify=ytr, random_state=s + 1)
        # fit pool once; cache validation probs and test probs (cost-agnostic
        # baselines do not depend on r, so we fit only once per repeat).
        val_prob, test_prob = {}, {}
        for name, est in pool():
            est.fit(Xtr2, ytr2)
            val_prob[name] = est.predict_proba(Xva)[:, 1]
            test_prob[name] = est.predict_proba(Xte)[:, 1]
        order = list(val_prob.keys())
        for r in RATIO_GRID:
            c_fp, c_fn = 1.0, r
            t_star = bayes_threshold(c_fp, c_fn)
            # realized cost net benefit of each candidate on test at t*
            test_nb = {c: cost_net_benefit(yte, test_prob[c], t_star, c_fp=c_fp, c_fn=c_fn)
                       for c in order}
            oracle_nb = max(test_nb.values())
            # validation scores under THIS cost ratio (only cs-SoftMCC depends on r)
            base_scores = {c: score_all(yva, val_prob[c], c_fp, c_fn) for c in order}
            for m in METRICS:
                if m == "csSoftMCC":
                    sel = max(order, key=lambda c: cs_soft_mcc(yva, val_prob[c], c_fp=c_fp, c_fn=c_fn))
                else:
                    sel = max(order, key=lambda c: base_scores[c][m])
                out_rows.append({"dataset": label, "repeat": rep, "ratio": r,
                                 "metric": m, "t_star": t_star,
                                 "selected": sel, "selected_nb": test_nb[sel],
                                 "oracle_nb": oracle_nb,
                                 "regret": oracle_nb - test_nb[sel]})
        print(f"[sweep:{label}] repeat {rep} done", flush=True)
    if out_rows:
        p = os.path.join(RESULTS, "cost_sweep.csv")
        pd.DataFrame(out_rows).to_csv(p, mode="a", index=False,
            header=(not os.path.exists(p)) or os.path.getsize(p) == 0)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
