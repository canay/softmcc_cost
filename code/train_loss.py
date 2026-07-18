# ============================================================
# train_loss.py — PyTorch SoftMCC Loss Optimization Study
# Author: Dr. Özkan Canay
# ============================================================

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import matthews_corrcoef, f1_score, roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Tohum sabitleme (reproducibility)
torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# 1. SoftMCC Loss Function (PyTorch)
# ============================================================

class SoftMCCLoss(nn.Module):
    def __init__(self, eps=1e-7):
        super(SoftMCCLoss, self).__init__()
        self.eps = eps

    def forward(self, y_prob, y_true):
        """
        y_prob: Model probability outputs, shape (N, 1) or (N,)
        y_true: Ground truth binary labels, shape (N, 1) or (N,)
        """
        y_true = y_true.float().view(-1)
        y_prob = y_prob.float().view(-1)

        y_prob = torch.clamp(y_prob, min=1e-7, max=1.0 - 1e-7)

        tp = torch.sum(y_prob * y_true)
        fp = torch.sum(y_prob * (1.0 - y_true))
        fn = torch.sum((1.0 - y_prob) * y_true)
        tn = torch.sum((1.0 - y_prob) * (1.0 - y_true))

        num = (tp * tn) - (fp * fn)
        den_squared = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        den = torch.sqrt(torch.clamp(den_squared, min=self.eps))

        soft_mcc = num / den
        return 1.0 - soft_mcc

class CostSoftMCCLoss(nn.Module):
    def __init__(self, c_fp=1.0, c_fn=1.0, eps=1e-7):
        super(CostSoftMCCLoss, self).__init__()
        self.c_fp = c_fp
        self.c_fn = c_fn
        self.eps = eps

    def forward(self, y_prob, y_true):
        """
        Cost-sensitive variant of SoftMCC Loss
        """
        y_true = y_true.float().view(-1)
        y_prob = y_prob.float().view(-1)

        y_prob = torch.clamp(y_prob, min=1e-7, max=1.0 - 1e-7)

        tp = torch.sum(y_prob * y_true)
        fp = self.c_fp * torch.sum(y_prob * (1.0 - y_true))
        fn = self.c_fn * torch.sum((1.0 - y_prob) * y_true)
        tn = torch.sum((1.0 - y_prob) * (1.0 - y_true))

        num = (tp * tn) - (fp * fn)
        den_squared = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        den = torch.sqrt(torch.clamp(den_squared, min=self.eps))

        soft_mcc = num / den
        return 1.0 - soft_mcc


# ============================================================
# 2. PyTorch MLP Model Structure
# ============================================================

class MLPClassifier(nn.Module):
    def __init__(self, input_dim):
        super(MLPClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 3. Data Loading & Preprocessing
# ============================================================

def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Expected Calibration Error (ECE) for binary classification"""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        bin_lower = bins[i]
        bin_upper = bins[i + 1]
        in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            actual_pos_ratio = np.mean(y_true[in_bin])
            avg_confidence = np.mean(y_prob[in_bin])
            ece += prop_in_bin * np.abs(actual_pos_ratio - avg_confidence)
    return ece

def get_data(dataset_name="breast_cancer"):
    if dataset_name == "breast_cancer":
        data = load_breast_cancer()
        X, y = data.data, data.target
        print(f"[INFO] Loaded Breast Cancer dataset: X shape {X.shape}, y imbalance {np.mean(y):.4f}")
    elif dataset_name == "creditcard":
        csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "02_data", "creditcard.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Creditcard dataset not found at: {csv_path}")
        df = pd.read_csv(csv_path)
        if len(df) > 15000:
            df = df.sample(n=15000, random_state=42).reset_index(drop=True)
        X = df.drop(columns=["Class"]).values
        y = df["Class"].values
        print(f"[INFO] Loaded Credit Card Fraud dataset: X shape {X.shape}, y imbalance {np.mean(y):.4f}")
    elif dataset_name == "iotid20":
        csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "02_data", "IoTID20.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"IoTID20 dataset not found at: {csv_path}")
        df = pd.read_csv(csv_path)
        if len(df) > 15000:
            df = df.sample(n=15000, random_state=42).reset_index(drop=True)
        target_col = "Label"
        X = df.drop(columns=[target_col])
        object_cols = X.select_dtypes(include=["object"]).columns.tolist()
        if object_cols:
            X = X.drop(columns=object_cols)
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median()).values
        y = df[target_col].values
        le = LabelEncoder()
        y = le.fit_transform(y)
        print(f"[INFO] Loaded IoTID20 dataset: X shape {X.shape}, y imbalance {np.mean(y):.4f}")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


# ============================================================
# 4. Training Helper Function
# ============================================================

def train_model(loss_type, X_train, X_test, y_train, y_test, epochs=100, batch_size=64, lr=0.001):
    input_dim = X_train.shape[1]
    model = MLPClassifier(input_dim)

    if loss_type == "BCE":
        criterion = nn.BCELoss()
    elif loss_type == "SoftMCC":
        criterion = SoftMCCLoss()
    elif loss_type.startswith("CostSoftMCC"):
        # Parse params from string like "CostSoftMCC_fn10_fp1"
        parts = loss_type.split("_")
        c_fn = float(parts[1].replace("fn", ""))
        c_fp = float(parts[2].replace("fp", ""))
        criterion = CostSoftMCCLoss(c_fp=c_fp, c_fn=c_fn)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Convert to PyTorch Tensors
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    X_train_tensor = torch.FloatTensor(X_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test)

    history = []

    print(f"\n[INFO] Starting training with {loss_type} Loss...")
    for epoch in range(1, epochs + 1):
        t0_epoch = time.perf_counter()
        model.train()
        epoch_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X).view(-1)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_X.size(0)

        epoch_loss /= len(X_train)
        epoch_time_ms = (time.perf_counter() - t0_epoch) * 1000

        # Test evaluation
        model.eval()
        with torch.no_grad():
            preds_prob = model(X_test_tensor).view(-1).numpy()
            preds_class = (preds_prob >= 0.5).astype(int)

            # Metrics
            test_mcc = matthews_corrcoef(y_test, preds_class)
            test_f1 = f1_score(y_test, preds_class, zero_division=0)
            test_auc = roc_auc_score(y_test, preds_prob)
            test_auprc = average_precision_score(y_test, preds_prob)

        history.append({
            "epoch": epoch,
            "loss": epoch_loss,
            "epoch_time_ms": epoch_time_ms,
            "test_mcc": test_mcc,
            "test_f1": test_f1,
            "test_auc": test_auc,
            "test_auprc": test_auprc
        })

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs:3d} | Loss: {epoch_loss:.4f} | Test MCC: {test_mcc:.4f} | Test F1: {test_f1:.4f}")

    # After training, apply Platt Scaling calibration
    model.eval()
    with torch.no_grad():
        train_prob = model(X_train_tensor).view(-1).numpy()
        test_prob = model(X_test_tensor).view(-1).numpy()

    # Clip probs to prevent log(0) in logit calculation (using 1e-6 for float32 compatibility)
    train_prob_clipped = np.clip(train_prob, 1e-6, 1.0 - 1e-6)
    test_prob_clipped = np.clip(test_prob, 1e-6, 1.0 - 1e-6)

    train_logits = np.log(train_prob_clipped / (1.0 - train_prob_clipped))
    test_logits = np.log(test_prob_clipped / (1.0 - test_prob_clipped))

    # Fit Platt scaling
    platt_lr = LogisticRegression()
    platt_lr.fit(train_logits.reshape(-1, 1), y_train)

    calibrated_test_prob = platt_lr.predict_proba(test_logits.reshape(-1, 1))[:, 1]

    # Compute Calibration Metrics (Uncalibrated vs Calibrated)
    ece_uncal = expected_calibration_error(y_test, test_prob)
    ece_cal = expected_calibration_error(y_test, calibrated_test_prob)
    brier_uncal = brier_score_loss(y_test, test_prob)
    brier_cal = brier_score_loss(y_test, calibrated_test_prob)

    calibration_results = {
        "ece_uncalibrated": ece_uncal,
        "ece_calibrated": ece_cal,
        "brier_uncalibrated": brier_uncal,
        "brier_calibrated": brier_cal,
        "calibrated_prob": calibrated_test_prob
    }

    return model, pd.DataFrame(history), calibration_results


# ============================================================
# 5. Main execution
# ============================================================

def main():
    # Sonuçların kaydedileceği dizin
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)

    # Üç veri seti üzerinde test et
    for ds_name in ["breast_cancer", "creditcard", "iotid20"]:
        print(f"\n========================================================")
        print(f"Running experiments on: {ds_name}")
        print(f"========================================================")

        try:
            X_train, X_test, y_train, y_test = get_data(ds_name)
        except Exception as e:
            print(f"[ERROR] Failed to load {ds_name}: {e}. Skipping...")
            continue

        # Train models
        epochs = 120 if ds_name == "creditcard" else (100 if ds_name == "iotid20" else 80)

        c_fn = 10.0 if ds_name == "creditcard" else (5.0 if ds_name == "iotid20" else 5.0)
        c_fp = 1.0
        cost_loss_name = f"CostSoftMCC_fn{c_fn}_fp{c_fp}"

        _, bce_history, bce_cal = train_model("BCE", X_train, X_test, y_train, y_test, epochs=epochs)
        _, softmcc_history, softmcc_cal = train_model(cost_loss_name, X_train, X_test, y_train, y_test, epochs=epochs)

        # Sonuç karşılaştırması
        bce_final = bce_history.iloc[-1]
        softmcc_final = softmcc_history.iloc[-1]

        print(f"\n=== Final Comparison ({ds_name}) ===")
        print(f"BCE Loss      -> Test MCC: {bce_final['test_mcc']:.4f} | Test F1: {bce_final['test_f1']:.4f} | Avg Epoch Time: {bce_history['epoch_time_ms'].mean():.2f} ms")
        print(f"{cost_loss_name}  -> Test MCC: {softmcc_final['test_mcc']:.4f} | Test F1: {softmcc_final['test_f1']:.4f} | Avg Epoch Time: {softmcc_history['epoch_time_ms'].mean():.2f} ms")

        print(f"\n=== Calibration Results ({ds_name}) ===")
        print(f"BCE Loss      -> ECE (Uncal): {bce_cal['ece_uncalibrated']:.4f} -> ECE (Cal): {bce_cal['ece_calibrated']:.4f} | Brier (Uncal): {bce_cal['brier_uncalibrated']:.4f} -> Brier (Cal): {bce_cal['brier_calibrated']:.4f}")
        print(f"SoftMCC Loss  -> ECE (Uncal): {softmcc_cal['ece_uncalibrated']:.4f} -> ECE (Cal): {softmcc_cal['ece_calibrated']:.4f} | Brier (Uncal): {softmcc_cal['brier_uncalibrated']:.4f} -> Brier (Cal): {softmcc_cal['brier_calibrated']:.4f}")

        # Save results to CSV
        bce_history["loss_type"] = "BCE"
        bce_history["ece_uncalibrated"] = bce_cal["ece_uncalibrated"]
        bce_history["ece_calibrated"] = bce_cal["ece_calibrated"]
        bce_history["brier_uncalibrated"] = bce_cal["brier_uncalibrated"]
        bce_history["brier_calibrated"] = bce_cal["brier_calibrated"]

        softmcc_history["loss_type"] = cost_loss_name
        softmcc_history["ece_uncalibrated"] = softmcc_cal["ece_uncalibrated"]
        softmcc_history["ece_calibrated"] = softmcc_cal["ece_calibrated"]
        softmcc_history["brier_uncalibrated"] = softmcc_cal["brier_uncalibrated"]
        softmcc_history["brier_calibrated"] = softmcc_cal["brier_calibrated"]

        combined_df = pd.concat([bce_history, softmcc_history], ignore_index=True)
        csv_path = os.path.join(results_dir, f"{ds_name}_loss_comparison.csv")
        combined_df.to_csv(csv_path, index=False)
        print(f"[OK] Saved detailed history to: {csv_path}")

        # Plot learning curves
        plt.figure(figsize=(14, 5))

        # Subplot 1: Loss curves
        plt.subplot(1, 2, 1)
        plt.plot(bce_history["epoch"], bce_history["loss"], label="BCE Loss", color="tomato", lw=2)
        plt.plot(softmcc_history["epoch"], softmcc_history["loss"], label="CostSoftMCC Loss", color="dodgerblue", lw=2)
        plt.title(f"Loss Curves ({ds_name})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss Value")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)

        # Subplot 2: Test MCC curves
        plt.subplot(1, 2, 2)
        plt.plot(bce_history["epoch"], bce_history["test_mcc"], label="BCE (Test MCC)", color="tomato", linestyle="--", lw=2)
        plt.plot(softmcc_history["epoch"], softmcc_history["test_mcc"], label="CostSoftMCC (Test MCC)", color="dodgerblue", lw=2)
        plt.title(f"Test MCC Optimization ({ds_name})")
        plt.xlabel("Epoch")
        plt.ylabel("MCC Score")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)

        plt.tight_layout()
        fig_path = os.path.join(results_dir, f"{ds_name}_learning_curves.png")
        plt.savefig(fig_path, dpi=300)
        plt.close()
        print(f"[OK] Saved learning curves figure to: {fig_path}")

if __name__ == "__main__":
    main()
