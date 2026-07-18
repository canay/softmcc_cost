# ============================================================
# runner.py — SoftMCC Evaluation Framework
# Author: Dr. Özkan Canay
# ============================================================

import matplotlib
matplotlib.use("Agg")  # GUI backend yerine dosya kaydı için

import os
import yaml
import time
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    matthews_corrcoef, f1_score, roc_auc_score,
    average_precision_score, brier_score_loss
)
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV


import sys

# optional imports
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None
from sklearn.datasets import load_breast_cancer


# ============================================================
# 1. SoftMCC Implementation
# ============================================================

def soft_mcc(y_true, y_prob, eps=1e-12):
    """Differentiable Matthews Correlation Coefficient"""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    tp = np.sum(y_prob * y_true)
    fp = np.sum(y_prob * (1 - y_true))
    fn = np.sum((1 - y_prob) * y_true)
    tn = np.sum((1 - y_prob) * (1 - y_true))

    num = (tp * tn) - (fp * fn)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps
    return num / den

def cost_soft_mcc(y_true, y_prob, c_fp=1.0, c_fn=1.0, eps=1e-12):
    """Cost-Sensitive Differentiable Matthews Correlation Coefficient"""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    tp = np.sum(y_prob * y_true)
    fp = c_fp * np.sum(y_prob * (1 - y_true))
    fn = c_fn * np.sum((1 - y_prob) * y_true)
    tn = np.sum((1 - y_prob) * (1 - y_true))

    num = (tp * tn) - (fp * fn)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps
    return num / den


# ============================================================
# 2. Model Factory
# ============================================================

def build_model(model_name, params):
    """Create base model instance with safe parameter unpacking."""
    clean_params = {}
    for k, v in params.items():
        if isinstance(v, list):
            clean_params[k] = v[0]
        else:
            clean_params[k] = v

    if model_name == "logistic_regression":
        base = LogisticRegression(**clean_params)
    elif model_name == "random_forest":
        clean_params["n_jobs"] = 3
        base = RandomForestClassifier(**clean_params)
    elif model_name == "mlp":
        base = MLPClassifier(**clean_params)
    elif model_name == "xgboost":
        clean_params["n_jobs"] = 3
        if XGBClassifier is None:
            raise ImportError("xgboost not installed. Run 'pip install xgboost'")
        base = XGBClassifier(**clean_params, use_label_encoder=False, eval_metric="logloss")
    elif model_name == "lightgbm":
        clean_params["n_jobs"] = 3
        if LGBMClassifier is None:
            raise ImportError("lightgbm not installed. Run 'pip install lightgbm'")
        base = LGBMClassifier(**clean_params)
    else:
        raise ValueError(f"Unknown model type: {model_name}")

    return base


# ============================================================
# 3. Data Loader
# ============================================================

from sklearn.datasets import make_classification

def load_dataset(ds_info):
    """Load dataset or fallback to sklearn breast_cancer."""
    # Resolve path relative to project root (3 levels up from scripts/runner.py)
    # scripts -> 03_experiments -> SCI-s1a2-SoftMCC_Cost -> SoftMCC
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(project_root, ds_info["file"])

    if os.path.exists(path):
        df = pd.read_csv(path)

        # Check for Smoke Test
        is_smoke = os.environ.get("SMOKE_TEST") == "1"
        if is_smoke:
            df = df.sample(n=min(100, len(df)), random_state=42)
            df = df.reset_index(drop=True)
            print(f"[SMOKE TEST] Dataset aggressively subsetted to {len(df)} rows.")
        # For Q1 level experiments, we use the FULL dataset (or a very large subset if strictly needed for memory).
        elif len(df) > 200000:
            print(f"[INFO] Dataset very large ({len(df)} rows). Using up to 200k rows for realistic full-scale evaluation.")
            df = df.sample(n=200000, random_state=42)
            df = df.reset_index(drop=True)
        else:
            print(f"[INFO] Using full dataset with {len(df)} rows.")
        print("[OK] Returning dataset from load_dataset() [real file]")
        return df

    # 2️⃣ Eğer dosya yoksa breast_cancer fallback
    if "breast_cancer" in path:
        print("[WARNING] Local file not found. Loading sklearn breast_cancer dataset instead.")
        dataset = load_breast_cancer(as_frame=True)
        print("[OK] Returning dataset from load_dataset() [breast_cancer]")
        return dataset.frame

    # 3️⃣ Eğer yukarıdakilerin hiçbiri yoksa yapay veri oluştur
    print("[INFO] Using synthetic dataset (2000 samples, 2% positive class) for testing.")
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=5,
        n_redundant=2,
        weights=[0.98, 0.02],
        random_state=42
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    df["Class"] = y
    print("[OK] Returning dataset from load_dataset() [synthetic]")
    return df



# ============================================================
# 4. Experiment Runner
# ============================================================

def run_experiments(config):
    print("[INFO] Config loaded:")
    print(config)
    np.random.seed(config["random_seed"])
    output_dir = config["output"]["base_dir"]
    os.makedirs(output_dir, exist_ok=True)

    results = []

    try:
        # iterate over datasets
        for ds_name, ds_info in config["datasets"].items():
            print(f"\n=== Dataset: {ds_name} ===")
            df = load_dataset(ds_info)
            if df is None or len(df) == 0:
                print(f"[ERROR] Dataset {ds_name} could not be loaded or is empty.")
                continue

            # Define domain-specific cost values (c_fn, c_fp) based on dataset
            if ds_name == "creditcard_fraud":
                c_fn, c_fp = 10.0, 1.0  # Fraud is highly costly to miss
            elif ds_name == "iotid20":
                c_fn, c_fp = 5.0, 1.0   # Intrusions are costly
            elif ds_name == "breast_cancer":
                c_fn, c_fp = 5.0, 1.0   # Missing cancer diagnosis is costly
            else:
                c_fn, c_fp = 1.0, 1.0
            print(f"[INFO] Using asymmetric costs for {ds_name}: c_FN={c_fn}, c_FP={c_fp}")

            print(f"[OK] Loaded dataset shape: {df.shape}")
            print(f"[OK] Columns: {list(df.columns)[:5]} ...")

            # Safety check: target column must exist
            target_col = ds_info.get("target_column", "Class")
            if target_col not in df.columns:
                print(f"[WARNING] Target column '{target_col}' not found in dataset '{ds_name}'. Skipping this dataset.")
                print(f"Available columns: {list(df.columns)}")
                continue

            X = df.drop(columns=[target_col])
            # Drop non-numeric object columns to prevent XGBoost/MLP errors
            object_cols = X.select_dtypes(include=["object"]).columns.tolist()
            if object_cols:
                print(f"[INFO] Dropping non-numeric object columns: {object_cols}")
                X = X.drop(columns=object_cols)
            # Replace infinite values with NaN and impute with median
            X = X.replace([np.inf, -np.inf], np.nan)
            X = X.fillna(X.median())
            y = df[target_col]

            # label encoding if needed
            if not pd.api.types.is_numeric_dtype(y):
                le = LabelEncoder()
                y = le.fit_transform(y)

            skf_folds = 2 if os.environ.get("SMOKE_TEST") == "1" else config["folds"]
            skf = StratifiedKFold(
                n_splits=skf_folds, shuffle=True, random_state=config["random_seed"]
            )
            print(f"[INFO] StratifiedKFold generating splits on y with {y.sum()} positives out of {len(y)} samples.")

            # iterate over models
            for model_name, model_info in config["models"].items():
                print(f"\n> Running model: {model_name}")
                start_time = time.time()

                model_params = model_info.get("params", {})
                calibrated = model_info.get("calibrated", True)
                try:
                    base_model = build_model(model_name, model_params)
                except Exception as e:
                    print(f"[WARNING] Skipping model {model_name} because it could not be built: {e}")
                    continue

                fold_metrics = []
                for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
                    print(f"  Starting fold {fold}/{config['folds']}")

                    X_train_full, X_test = X.iloc[train_idx], X.iloc[test_idx]
                    y_train_full = y.iloc[train_idx] if isinstance(y, pd.Series) else y[train_idx]
                    y_test = y.iloc[test_idx] if isinstance(y, pd.Series) else y[test_idx]

                    try:
                        print(f"Fold {fold}: y_train positives={y_train_full.sum()}, negatives={(y_train_full==0).sum()}")
                        start_fit = time.time()

                        import copy
                        model = copy.deepcopy(base_model)

                        if hasattr(model, "solver") and hasattr(model, "fit_intercept"):
                            model.set_params(
                                solver="saga",
                                class_weight="balanced",
                                max_iter=3000,
                                C=0.5,
                                tol=1e-3
                            )

                        if calibrated:
                            # Let sklearn handle train/calib splits via internal CV (leak-free)
                            t0 = time.perf_counter()
                            final_model = CalibratedClassifierCV(estimator=model, method="sigmoid", cv=3)
                            final_model.fit(X_train_full, y_train_full)
                            fit_time_ms = (time.perf_counter() - t0) * 1000
                        else:
                            t0 = time.perf_counter()
                            model.fit(X_train_full, y_train_full)
                            fit_time_ms = (time.perf_counter() - t0) * 1000
                            final_model = model

                        print(f"[OK] Model.fit() / Calibration completed in {time.time() - start_fit:.2f}s")
                        print(f"   Model has predict_proba? {'predict_proba' in dir(final_model)}")
                        print(f"   X_test info: shape={X_test.shape}, dtype={X_test.dtypes.unique()}")
                        print(f"   X_test has NaN? {X_test.isna().any().any()}, inf? {np.isinf(X_test.values).any()}")
                        sys.stdout.flush()

                    except Exception as e:
                        print(f"[ERROR] Fold {fold} failed with error: {type(e).__name__} — {e}")
                        import traceback; traceback.print_exc()
                        continue

                    print(f"   model.predict_proba starting!")
                    sys.stdout.flush()
                    try:
                        t0_inf = time.perf_counter()
                        y_prob = final_model.predict_proba(X_test)[:, 1]
                        inf_time_ms = (time.perf_counter() - t0_inf) * 1000
                        # Normalize to per 1000 instances
                        inf_time_per_1000 = (inf_time_ms / len(X_test)) * 1000

                        print(f"   y_prob shape: {y_prob.shape}, min={y_prob.min():.4f}, max={y_prob.max():.4f}")
                    except Exception as e:
                        print(f"[ERROR] predict_proba() failed: {type(e).__name__} — {e}")
                        import traceback; traceback.print_exc()
                        continue

                    if np.isnan(y_prob).any():
                        print("[ERROR] NaN values detected in y_prob, skipping this fold.")
                        continue

                    y_pred = (y_prob >= 0.5).astype(int)

                    metrics = {
                        "dataset": ds_name,
                        "model": model_name,
                        "fold": fold,
                        "SoftMCC": soft_mcc(y_test, y_prob),
                        "CostSoftMCC": cost_soft_mcc(y_test, y_prob, c_fp=c_fp, c_fn=c_fn),
                        "MCC": matthews_corrcoef(y_test, y_pred),
                        "F1": f1_score(y_test, y_pred),
                        "AUROC": roc_auc_score(y_test, y_prob),
                        "AUPRC": average_precision_score(y_test, y_prob),
                        "Brier": brier_score_loss(y_test, y_prob),
                        "fit_time_ms": fit_time_ms,
                        "inference_time_ms": inf_time_per_1000
                    }
                    fold_metrics.append(metrics)
                    print(f"  Fold {fold} completed")

                if len(fold_metrics) > 0:
                    fold_df = pd.DataFrame(fold_metrics)
                    results.append(fold_df)
                    mean_df = fold_df.mean(numeric_only=True)
                    elapsed = time.time() - start_time
                    print(f"  [OK] Avg SoftMCC={mean_df['SoftMCC']:.4f}, CostSoftMCC={mean_df['CostSoftMCC']:.4f}, MCC={mean_df['MCC']:.4f}, "
                          f"F1={mean_df['F1']:.4f} ({elapsed:.1f}s elapsed)")
                else:
                    print(f"[WARNING] Model {model_name} produced no valid folds.")

        print(f"Results collected so far: {len(results)} datasets x "
              f"{sum(len(r) for r in results) if results else 0} total rows")

        # aggregate results safely
        if not results:
            print("[ERROR] No results to save. Probably all folds/models failed or were skipped.")
            return pd.DataFrame()

        results_df = pd.concat(results, ignore_index=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(output_dir, f"softmcc_results_{timestamp}.csv")
        results_df.to_csv(save_path, index=False)
        print(f"\n[OK] All results saved to: {save_path}")
        return results_df

    except Exception as e:
        import traceback
        print(f"\n[ERROR] run_experiments() crashed: {type(e).__name__} — {e}")
        traceback.print_exc()
        return pd.DataFrame()


# ============================================================
# 5. Standalone Execution
# ============================================================

print("Kod buraya kadar geldi.")
def cliffs_delta(x, y):
    """Calculate Cliff's delta effect size between two arrays x and y"""
    x = np.asarray(x)
    y = np.asarray(y)
    m = len(x)
    n = len(y)
    diffs = x[:, None] - y
    sign_diffs = np.sign(diffs)
    return np.sum(sign_diffs) / (m * n)

if __name__ == "__main__":
    print("Main block aktif!")

    import yaml
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt

    import numpy as np
    from scipy.stats import wilcoxon


    # --- 1️⃣ Deneyi çalıştır ---
    import time
    global_start_time = time.time()

    import codecs
    yaml_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs", "experiments.yaml")
    with codecs.open(yaml_path, "r", encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)

    results_df = run_experiments(cfg)

    # --- 2️⃣ İstatistiksel analiz ---
    print("\n\n=== Statistical comparison: SoftMCC vs MCC ===")
    diff = results_df["SoftMCC"] - results_df["MCC"]
    stat, p = wilcoxon(results_df["SoftMCC"], results_df["MCC"])
    d_val = cliffs_delta(results_df["SoftMCC"], results_df["MCC"])
    print(f"Mean diff={diff.mean():.4f}, SD={diff.std():.4f}, Wilcoxon p={p:.6f}, Cliff's delta={d_val:.4f}")

    if p < 0.05:
        print("[OK] Statistically significant difference (p < 0.05)")
    else:
        print("[INFO] No significant difference (yet)")


    # --- 3️⃣ Model bazlı ortalama ve grafik ---
    print("Proceeding to visualization section")
    print("results_df shape:", results_df.shape)
    print("columns:", results_df.columns.tolist())

    model_summary = results_df.groupby("model")[["SoftMCC","CostSoftMCC","MCC","F1","AUROC"]].mean().sort_values("CostSoftMCC", ascending=False)
    print("\n=== Model Ranking by SoftMCC ===")
    print(model_summary)

    plt.figure(figsize=(8,4))
    sns.heatmap(model_summary, annot=True, fmt=".3f", cmap="YlGnBu")
    plt.title("Metric comparison per model (SoftMCC vs MCC vs others)")
    plt.tight_layout()

    heatmap_path = os.path.join(cfg["output"]["base_dir"], "softmcc_heatmap.png")
    print("Current working directory:", os.getcwd())
    print("Saving heatmap to:", os.path.abspath(heatmap_path))
    plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nHeatmap saved to {os.path.abspath(heatmap_path)}")

    # Süre Loglama ve Uyarı
    elapsed_time = time.time() - global_start_time
    hours, rem = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(rem, 60)

    print("\n" + "="*60)
    print("=== ABLATION STUDY: THRESHOLD INDEPENDENCE ===")
    print("Testing SoftMCC robustness across varying decision boundaries (Cut-offs).")
    dummy_y_true = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1])
    dummy_y_prob = np.array([0.9, 0.1, 0.8, 0.3, 0.6, 0.5, 0.4, 0.2, 0.85, 0.45, 0.15, 0.25, 0.75])
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    print(f"SoftMCC (Threshold-free): {soft_mcc(dummy_y_true, dummy_y_prob):.6f}")
    for thr in thresholds:
        dummy_y_pred = (dummy_y_prob >= thr).astype(int)
        try:
            mcc_score = matthews_corrcoef(dummy_y_true, dummy_y_pred)
            f1_sc = f1_score(dummy_y_true, dummy_y_pred)
        except:
            mcc_score, f1_sc = 0.0, 0.0
        print(f"  Threshold: {thr:<3} | Discrete MCC: {mcc_score:+.6f} | F1: {f1_sc:.6f}")

    print("\n" + "="*60)
    print(f">> S1A2_COST_TAMAMLANDI")
    print(f">> Toplam Islem Suresi: {int(hours)} saat, {int(minutes)} dakika, {int(seconds)} saniye")
    print("="*60 + "\n")
