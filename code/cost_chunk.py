"""cost_chunk.py - Resumable chunked experiment runner for SoftMCC_Cost.

Two evaluation blocks use real imbalance-preserving caches plus controlled
synthetic regimes, with a shared pool/protocol (3 logreg + 2 HistGB, isotonic
cv=2, seeds 42+repeat). No fabricated numbers; everything comes from real fits.

Cost-selection evaluation:
  For each repeat, fit the pool, score every candidate on a validation split by
  each metric, select the top candidate per metric, then measure the realized
  cost-weighted net benefit of the selected model on the test split at the Bayes
  threshold t* = c_fp/(c_fp+c_fn). The reference "oracle" is the best achievable
  test net benefit over the pool. We log each metric's selection regret
  (oracle_nb - selected_nb): lower is better. cs-SoftMCC uses the dataset cost
  ratio; baselines are cost-agnostic.

Reference-prevalence stability evaluation:
  For each repeat, use the same 52.5/22.5/25 train-fit/reserved-validation/test
  partition as the cost-selection evaluation, fit the pool once on the
  train-fit partition, then evaluate
  candidate rankings on test sets subsampled to a static reference-prevalence
  grid. For each metric, measure how stable its candidate ranking is across the
  grid (Kendall's W over the grid). pi-MCC uses pi0=0.5; baselines use their raw
  form. Higher W = more stable ranking under the static grid.

Usage:
  python3 cost_chunk.py A <dataset_key> <r_from> <r_to>
  python3 cost_chunk.py B <dataset_key> <r_from> <r_to>
dataset_key in {bc, synth5, synth1, cc10, cc5, iot}.
Appends rows to results CSVs; skips repeats already present (resume-safe).
"""
import os, sys, numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (matthews_corrcoef, f1_score, roc_auc_score,
                             average_precision_score, brier_score_loss)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from costmcc import (soft_mcc, cs_soft_mcc, pi_adjusted_mcc,
                     cost_net_benefit, bayes_threshold)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.environ.get("SOFTMCC_RESULTS_DIR", os.path.join(HERE, "..", "results")))
# npz imbalance-preserving caches are the shared Paper-1 artifacts (reused, not
# regenerated). Prefer the local 02_data; fall back to the sibling SoftMCC paper.
_LOCAL_DATA = os.path.abspath(os.environ.get("SOFTMCC_DATA_DIR", os.path.join(HERE, "..", "..", "02_data")))
_PAPER1_DATA = os.path.abspath(os.path.join(
    HERE, "..", "..", "..", "SCI-s1e1-SoftMCC", "02_data"))
DATA = _LOCAL_DATA if os.path.exists(os.path.join(_LOCAL_DATA, "creditcard_pi10.npz")) else _PAPER1_DATA
os.makedirs(RESULTS, exist_ok=True)
SEED = 42

# Domain cost ratios (cost of a missed positive vs a false alarm). Stated, not
# universal: fraud and intrusion misses are expensive; cancer miss is expensive.
COST = {
    "breast_cancer(37%)": (1.0, 5.0),    # (c_fp, c_fn)
    "synth(5%)":          (1.0, 5.0),
    "synth(1%)":          (1.0, 10.0),
    "creditcard(1%)":     (1.0, 10.0),
    "creditcard(0.5%)":   (1.0, 10.0),
    "iotid20(6.4%)":      (1.0, 5.0),
    # Added three extra regimes to raise N from 6 to 9 for Friedman/Nemenyi
    # power. cc2 is a real credit-card cache at 2% built from the raw
    # transactions; synth10/synth2 are controlled synthetic regimes.
    "creditcard(2%)":     (1.0, 10.0),
    "synth(10%)":         (1.0, 5.0),
    "synth(2%)":          (1.0, 10.0),
}
# Static prevalence grid for the reference-prevalence evaluation, as positive
# rates on the test set. This is not a temporal or deployment drift monitor.
PREV_GRID = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]


def pool():
    base = [(f"logreg_C{C}", make_pipeline(
             SimpleImputer(strategy="median"),
             StandardScaler(),
             LogisticRegression(C=C, class_weight="balanced",
                                max_iter=1000, solver="liblinear")))
            for C in (0.1, 1.0, 10.0)]
    base += [(f"hgb_d{d}", make_pipeline(
              SimpleImputer(strategy="median"),
              HistGradientBoostingClassifier(max_depth=d,
              learning_rate=0.1, max_iter=150, random_state=0)))
             for d in (3, 6)]
    return [(n, CalibratedClassifierCV(e, method="isotonic", cv=2)) for n, e in base]


def make_imbalanced(pos_rate, n=4000, seed=0):
    X, y = make_classification(n_samples=n, n_features=25, n_informative=8,
                               n_redundant=4, weights=[1 - pos_rate, pos_rate],
                               flip_y=0.01, class_sep=0.9, random_state=seed)
    return X, y


def load(key):
    if key == "bc":
        bc = load_breast_cancer()
        # sklearn encodes malignant=0 and benign=1. This Cost paper treats the
        # missed positive as the high-cost medical error, so the positive class
        # must be malignant. Invert the target to keep the 37% regime label and
        # the c_fn=5 operating assumption aligned.
        return "breast_cancer(37%)", bc.data, 1 - bc.target
    if key == "synth5":
        return ("synth(5%)",) + make_imbalanced(0.05, seed=1)
    if key == "synth1":
        return ("synth(1%)",) + make_imbalanced(0.01, seed=2)
    if key == "synth10":
        return ("synth(10%)",) + make_imbalanced(0.10, seed=3)
    if key == "synth2":
        return ("synth(2%)",) + make_imbalanced(0.02, seed=4)
    m = {"cc10": ("creditcard_pi10", "creditcard(1%)"),
         "cc5": ("creditcard_pi5", "creditcard(0.5%)"),
         "iot": ("iotid20_compact", "iotid20(6.4%)"),
         "cc2": ("creditcard_pi2", "creditcard(2%)")}[key]
    src = _LOCAL_DATA if key == "cc2" else DATA
    d = np.load(os.path.join(src, m[0] + ".npz"))
    return m[1], d["X"], d["y"]


def subsample_to_prevalence(y, p, target_pi, rng):
    """Return indices of a subsample of (y) whose positive rate ~ target_pi,
    keeping ALL positives and subsampling negatives accordingly (or vice versa
    when target_pi exceeds the available rate)."""
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return None
    # keep all positives, choose neg count so that pos/(pos+neg)=target_pi
    need_neg = int(round(n_pos * (1 - target_pi) / target_pi))
    if need_neg <= n_neg:
        sel_neg = rng.choice(neg, size=max(need_neg, 1), replace=False)
        idx = np.concatenate([pos, sel_neg])
    else:
        # not enough negatives: keep all negatives, subsample positives
        need_pos = int(round(n_neg * target_pi / (1 - target_pi)))
        sel_pos = rng.choice(pos, size=max(need_pos, 1), replace=False)
        idx = np.concatenate([sel_pos, neg])
    rng.shuffle(idx)
    return idx


# ---- metric scorers on (y, p). Higher = better for all (Brier negated). ----
def score_all(y, p, c_fp, c_fn, pi0=0.5):
    yp = (p >= 0.5).astype(int)
    out = {
        "csSoftMCC": cs_soft_mcc(y, p, c_fp=c_fp, c_fn=c_fn),
        "piMCC": pi_adjusted_mcc(y, p, pi0=pi0),
        "SoftMCC": soft_mcc(y, p),
        "MCC_05": matthews_corrcoef(y, yp) if len(np.unique(yp)) > 1 else 0.0,
        "F1_05": f1_score(y, yp, zero_division=0),
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "Brier_neg": -brier_score_loss(y, p),
    }
    return out


def ranking_vector(scores_by_cand, m, order):
    vals = np.array([scores_by_cand[c][m] for c in order])
    o = np.argsort(-vals)
    r = np.empty(len(order)); r[o] = np.arange(len(order))
    return r


def kendalls_w(rank_lists, n_items):
    m = len(rank_lists)
    if m < 2 or n_items < 2:
        return float("nan")
    R = np.zeros(n_items)
    for rl in rank_lists:
        R += np.asarray(rl)
    S = np.sum((R - R.mean()) ** 2)
    return 12 * S / (m ** 2 * (n_items ** 3 - n_items))


def done_repeats(csv_name, label):
    p = os.path.join(RESULTS, csv_name)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return set()
    df = pd.read_csv(p)
    return set(df[df.dataset == label].repeat.unique())


def _append(name, rows):
    if not rows:
        return
    p = os.path.join(RESULTS, name)
    pd.DataFrame(rows).to_csv(p, mode="a", index=False,
                              header=(not os.path.exists(p)) or os.path.getsize(p) == 0)


METRICS = ["csSoftMCC", "piMCC", "SoftMCC", "MCC_05", "F1_05", "AUROC", "AUPRC", "Brier_neg"]


def study_A(label, X, y, r_from, r_to):
    c_fp, c_fn = COST[label]
    t_star = bayes_threshold(c_fp, c_fn)
    have = done_repeats("cost_A_selection.csv", label)
    for r in range(r_from, r_to):
        if r in have:
            print(f"[A:{label}] repeat {r} done, skip", flush=True); continue
        s = SEED + r
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=s)
        Xtr2, Xva, ytr2, yva = train_test_split(Xtr, ytr, test_size=0.30, stratify=ytr, random_state=s + 1)
        val_scores, test_prob = {}, {}
        for name, est in pool():
            est.fit(Xtr2, ytr2)
            pva = est.predict_proba(Xva)[:, 1]
            pte = est.predict_proba(Xte)[:, 1]
            val_scores[name] = score_all(yva, pva, c_fp, c_fn)
            test_prob[name] = pte
        order = list(val_scores.keys())
        # realized cost net benefit of each candidate on the test split at t*
        test_nb = {c: cost_net_benefit(yte, test_prob[c], t_star, c_fp=c_fp, c_fn=c_fn)
                   for c in order}
        oracle_nb = max(test_nb.values())
        rows = []
        for m in METRICS:
            sel = max(order, key=lambda c: val_scores[c][m])
            rows.append({"dataset": label, "repeat": r, "metric": m,
                         "c_fp": c_fp, "c_fn": c_fn, "t_star": t_star,
                         "selected": sel, "selected_nb": test_nb[sel],
                         "oracle_nb": oracle_nb, "regret": oracle_nb - test_nb[sel]})
        _append("cost_A_selection.csv", rows)
        print(f"[A:{label}] repeat {r} done (oracle_nb={oracle_nb:.4f})", flush=True)


def study_B(label, X, y, r_from, r_to):
    c_fp, c_fn = COST[label]
    have = done_repeats("cost_B_prevdrift.csv", label)
    for r in range(r_from, r_to):
        if r in have:
            print(f"[B:{label}] repeat {r} done, skip", flush=True); continue
        s = SEED + r
        rng = np.random.default_rng(1000 + s)
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=s
        )
        Xtr2, Xva_reserved, ytr2, yva_reserved = train_test_split(
            Xtr, ytr, test_size=0.30, stratify=ytr, random_state=s + 1
        )
        _append("cost_B_split_manifest.csv", [{
            "dataset": label,
            "repeat": r,
            "seed": s,
            "n_total": len(y),
            "n_train_fit": len(ytr2),
            "n_validation_reserved": len(yva_reserved),
            "n_test": len(yte),
            "positive_train_fit": int(np.sum(ytr2)),
            "positive_validation_reserved": int(np.sum(yva_reserved)),
            "positive_test": int(np.sum(yte)),
            "validation_role": "reserved_for_split_parity_not_used_in_stability_scoring",
        }])
        # fit pool once
        fitted = {}
        for name, est in pool():
            est.fit(Xtr2, ytr2)
            fitted[name] = est.predict_proba(Xte)[:, 1]
        order = list(fitted.keys())
        # for each metric, collect ranking vector across prevalence grid
        rank_lists = {m: [] for m in METRICS}
        used_prev = []
        for pi_t in PREV_GRID:
            idx = subsample_to_prevalence(yte, fitted[order[0]], pi_t, rng)
            if idx is None:
                continue
            y_s = yte[idx]
            if len(np.unique(y_s)) < 2:
                continue
            used_prev.append(round(float(y_s.mean()), 4))
            scores_by_cand = {c: score_all(y_s, fitted[c][idx], c_fp, c_fn) for c in order}
            for m in METRICS:
                rank_lists[m].append(ranking_vector(scores_by_cand, m, order))
        rows = []
        for m in METRICS:
            w = kendalls_w(rank_lists[m], len(order))
            rows.append({"dataset": label, "repeat": r, "metric": m,
                         "n_prev": len(rank_lists[m]),
                         "prev_grid": "|".join(map(str, used_prev)),
                         "kendalls_w": w})
        _append("cost_B_prevdrift.csv", rows)
        print(f"[B:{label}] repeat {r} done (grids={used_prev})", flush=True)


def main(study, key, r_from, r_to):
    label, X, y = load(key)
    if study == "A":
        study_A(label, X, y, r_from, r_to)
    elif study == "B":
        study_B(label, X, y, r_from, r_to)
    else:
        raise ValueError("study must be A or B")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
