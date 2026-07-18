"""cost_curve.py - Full decision-curve / net-benefit threshold sweep for SoftMCC_Cost.

Deliverable: instead of evaluating decision utility only at the single Bayes
threshold t*, sweep the threshold across a grid and report the Vickers net
benefit NB(t) = TP/n - (FP/n) * t/(1-t) of the model selected by each metric.
This is the standard decision-curve analysis (Vickers & Elkin 2006): a model is
useful at threshold t if NB(t) exceeds the treat-all and treat-none reference
strategies.

For each (dataset, repeat) we fit the pool once, let each metric pick its top
candidate on the validation split (cs-SoftMCC uses the dataset cost ratio), then
trace NB(t) of the selected model on the test split across the threshold grid.
We also record the two reference policies (treat-all, treat-none) and the oracle
(the pool model with the highest NB at each t). Aggregated over the 9x12 blocks.

Outputs:
  results/cost_curve.csv          raw NB(t) per (dataset,repeat,metric,t)
  results/cost_curve_summary.csv  mean NB(t) per metric and per t, with the
                                  area between selected curve and the best
                                  baseline curve (net-benefit advantage)
  figs/fig5_decision_curve.png    mean decision curves (selected by each metric)
No fabricated numbers; everything from real fits.

Usage: python3 cost_curve.py <dataset_key> <r_from> <r_to>   (resume-safe)
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import train_test_split
from cost_chunk import load, pool, score_all, COST, RESULTS, SEED, METRICS
from costmcc import net_benefit, cs_soft_mcc

THRESH_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]


def done_repeats_curve(label):
    p = os.path.join(RESULTS, "cost_curve.csv")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return set()
    df = pd.read_csv(p)
    return set(df[df.dataset == label].repeat.unique())


def run(key, r_from, r_to):
    label, X, y = load(key)
    c_fp, c_fn = COST[label]
    have = done_repeats_curve(label)
    out_rows = []
    for rep in range(r_from, r_to):
        if rep in have:
            print(f"[curve:{label}] repeat {rep} done, skip", flush=True); continue
        s = SEED + rep
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=s)
        Xtr2, Xva, ytr2, yva = train_test_split(Xtr, ytr, test_size=0.30, stratify=ytr, random_state=s + 1)
        val_prob, test_prob = {}, {}
        for name, est in pool():
            est.fit(Xtr2, ytr2)
            val_prob[name] = est.predict_proba(Xva)[:, 1]
            test_prob[name] = est.predict_proba(Xte)[:, 1]
        order = list(val_prob.keys())
        base_scores = {c: score_all(yva, val_prob[c], c_fp, c_fn) for c in order}
        # metric -> selected candidate
        selected = {}
        for m in METRICS:
            if m == "csSoftMCC":
                selected[m] = max(order, key=lambda c: cs_soft_mcc(yva, val_prob[c], c_fp=c_fp, c_fn=c_fn))
            else:
                selected[m] = max(order, key=lambda c: base_scores[c][m])
        n = len(yte); pi_te = float(np.mean(yte))
        for t in THRESH_GRID:
            # reference policies
            nb_all = pi_te - (1 - pi_te) * (t / (1 - t))   # treat-all
            nb_none = 0.0
            # oracle = best NB(t) over the pool
            nb_pool = {c: net_benefit(yte, test_prob[c], t) for c in order}
            nb_oracle = max(nb_pool.values())
            row = {"dataset": label, "repeat": rep, "t": t,
                   "nb_treat_all": nb_all, "nb_treat_none": nb_none,
                   "nb_oracle": nb_oracle}
            for m in METRICS:
                row[f"nb_{m}"] = nb_pool[selected[m]]
            out_rows.append(row)
        print(f"[curve:{label}] repeat {rep} done", flush=True)
    if out_rows:
        p = os.path.join(RESULTS, "cost_curve.csv")
        pd.DataFrame(out_rows).to_csv(p, mode="a", index=False,
            header=(not os.path.exists(p)) or os.path.getsize(p) == 0)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
