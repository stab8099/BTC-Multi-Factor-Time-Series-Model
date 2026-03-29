#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step8_ipca_and_k_selection.py

IPCA + k-selection with diagnostics:
- Data:
    * Directional factors: step7_dir_only.parquet
    * Volatility  factors: step7_vol_only.parquet
    * Labels: step4_label.parquet (y_dir_h240_s1, y_vol_h240_s1)

- Pipeline for each block (dir / vol):
    1) Time-series 70/30 split (train/test)
    2) For k in [1..K_max]:
        * Fit PCA(k) on train X (IPCA approximation)
        * Transform train/test to factors F_k
        * Train logistic regression on train, evaluate AUC on train/test
    3) Choose best k by highest test AUC
    4) Re-fit PCA(best_k) on full X and save factors

- Diagnostics:
    * Scree + CEV plot from PCA on train X
    * k vs AUC curve (train / test)

Outputs:
    * step8_dir_ipca_factors.parquet
    * step8_vol_ipca_factors.parquet
    * step8_dir_k_results.csv
    * step8_vol_k_results.csv
    * step8_dir_scree_cev.png
    * step8_vol_scree_cev.png
    * step8_dir_k_auc.png
    * step8_vol_k_auc.png
    * step8_ipca_report.txt
"""

import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

# ===================== Configuration =====================
BASE_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone"

DIR_FACTOR_FILE = "step7_dir_only.parquet"
VOL_FACTOR_FILE = "step7_vol_only.parquet"
LABEL_FILE = "step4_label.parquet"

# Labels (fixed horizons)
H_DIR = 240
H_VOL = 240
Y_DIR_COL = f"y_dir_h{H_DIR}_s1"
Y_VOL_COL = f"y_vol_h{H_VOL}_s1"

# Maximum number of components to try (upper-bounded by #features)
K_MAX_DIR = 10
K_MAX_VOL = 10

# Train / test split ratio
TRAIN_RATIO = 0.7


# ===================== Utility functions =====================

def load_labels():
    """Load label data with datetime index (tz-naive)."""
    path = os.path.join(BASE_DIR, LABEL_FILE)
    labels = pd.read_parquet(path)
    labels["datetime"] = pd.to_datetime(labels["datetime"], utc=True).dt.tz_localize(None)
    labels = labels.set_index("datetime").sort_index()
    return labels


def load_factor_file(filename: str) -> pd.DataFrame:
    """Load factor data from parquet with datetime index aligned to labels."""
    path = os.path.join(BASE_DIR, filename)
    df = pd.read_parquet(path)
    # step7_reset_index() 之后有 datetime 列
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
        df = df.set_index("datetime")
    else:
        # 保险起见，如果没有 datetime 列，就假设 index 是 datetime-like
        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
    df = df.sort_index()
    return df


def time_series_train_test_split(df: pd.DataFrame, train_ratio: float = 0.7):
    """Time-series split: first train_ratio for train, rest for test."""
    n = len(df)
    split_idx = int(n * train_ratio)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def make_binary_label_for_vol(y_vol: pd.Series, train_index: pd.Index) -> pd.Series:
    """
    Convert continuous vol label to binary:
    1 = high vol, 0 = low vol.
    Threshold is median vol on TRAIN PERIOD ONLY, then applied to full sample.
    """
    y_train = y_vol.loc[train_index]
    thr = y_train.median()
    y_bin = (y_vol > thr).astype(int)
    return y_bin


def impute_with_train_means(X_train: pd.DataFrame,
                            X_test: pd.DataFrame,
                            X_full: pd.DataFrame):
    """
    用训练集的列均值对 train/test/full 里所有 NaN 做填补。
    - 如果某一列全是 NaN，则回退为 0.
    返回 numpy 数组：
        X_train_imp, X_test_imp, X_full_imp, col_means
    """
    X_train_values = X_train.values.astype(float)
    # 列均值（忽略 NaN）
    col_means = np.nanmean(X_train_values, axis=0)
    # 若某一列全 NaN，则 nanmean 会给 NaN，这里替换成 0
    col_means = np.where(np.isnan(col_means), 0.0, col_means)

    def _fill(X_values: np.ndarray, means: np.ndarray) -> np.ndarray:
        X_imp = X_values.astype(float).copy()
        mask = np.isnan(X_imp)
        if np.any(mask):
            # 对每一列用对应的均值填补
            X_imp[mask] = np.take(means, np.where(mask)[1])
        return X_imp

    X_train_imp = _fill(X_train.values, col_means)
    X_test_imp = _fill(X_test.values, col_means)
    X_full_imp = _fill(X_full.values, col_means)

    return X_train_imp, X_test_imp, X_full_imp, col_means


def run_pca_and_auc_block(
    X: pd.DataFrame,
    y: pd.Series,
    block_name: str,
    k_max: int,
    output_prefix: str,
):
    """
    Core routine for one block (dir/vol):
    - X: factor matrix (aligned with y), already z-scored & winsorized in step7
    - y: binary label (0/1) aligned with X.index
    - Uses train-mean imputation to handle NaNs.

    Produces:
        * best_k (by test AUC)
        * DataFrame of [k, train_auc, test_auc]
        * PCA fitted on full X with best_k (for scree/CEV we use separate PCA)
    """

    # Align and drop NaNs in y
    df = pd.concat([X, y.rename("y")], axis=1, join="inner")
    df = df.dropna(subset=["y"])
    X_clean = df[X.columns]
    y_clean = df["y"]

    # Time-series split (先 split，再基于 train 计算均值)
    X_train_df, X_test_df = time_series_train_test_split(X_clean, TRAIN_RATIO)
    y_train_df, y_test_df = time_series_train_test_split(y_clean.to_frame(), TRAIN_RATIO)
    y_train = y_train_df["y"].values
    y_test = y_test_df["y"].values

    n_features = X_clean.shape[1]
    k_max_eff = min(k_max, n_features)

    print(f"[{block_name}] Using {X_clean.shape[0]} samples, {n_features} features.")
    print(f"[{block_name}] Train size: {X_train_df.shape[0]}, Test size: {X_test_df.shape[0]}")
    print(f"[{block_name}] k candidates: 1..{k_max_eff}")

    # ==== 关键改动：对 NaN 做列均值填补（基于训练集） ====
    X_train_imp, X_test_imp, X_full_imp, col_means = impute_with_train_means(
        X_train_df, X_test_df, X_clean
    )

    k_list = []
    train_auc_list = []
    test_auc_list = []

    # -------- Scree + CEV PCA (diagnostic only, on TRAIN X_imputed) --------
    print(f"[{block_name}] Fitting PCA for scree & CEV (diagnostics)...")
    pca_full = PCA(n_components=min(n_features, 50))  # 上限 50，足够画 scree
    pca_full.fit(X_train_imp)
    eigenvalues = pca_full.explained_variance_
    cev = np.cumsum(pca_full.explained_variance_ratio_)

    # Plot scree + CEV
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ks_scree = np.arange(1, len(eigenvalues) + 1)

    # Scree plot
    ax1.plot(ks_scree, eigenvalues, marker="o")
    ax1.set_xlabel("Component")
    ax1.set_ylabel("Eigenvalue")
    ax1.set_title(f"{block_name} Scree Plot")
    ax1.grid(True, alpha=0.3)

    # CEV plot
    ax2.plot(ks_scree, cev, marker="o")
    ax2.axhline(0.8, linestyle="--", linewidth=1, alpha=0.7)
    ax2.axhline(0.9, linestyle="--", linewidth=1, alpha=0.7)
    ax2.set_xlabel("Component")
    ax2.set_ylabel("Cumulative Explained Variance")
    ax2.set_ylim(0, 1.01)
    ax2.set_title(f"{block_name} Cumulative Explained Variance")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    scree_cev_path = os.path.join(BASE_DIR, f"{output_prefix}_scree_cev.png")
    plt.savefig(scree_cev_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[{block_name}] Scree + CEV plot saved: {scree_cev_path}")

    # -------- k-loop: PCA(k) + Logistic Regression + AUC --------
    for k in range(1, k_max_eff + 1):
        print(f"[{block_name}] Evaluating k={k} ...")
        pca_k = PCA(n_components=k)
        pca_k.fit(X_train_imp)

        F_train = pca_k.transform(X_train_imp)
        F_test = pca_k.transform(X_test_imp)

        # Logistic regression (classification)
        clf = LogisticRegression(
            penalty="l2",
            C=1.0,
            fit_intercept=True,
            solver="lbfgs",
            max_iter=1000,
            n_jobs=-1,
        )
        clf.fit(F_train, y_train)

        # Probabilities for AUC
        p_train = clf.predict_proba(F_train)[:, 1]
        p_test = clf.predict_proba(F_test)[:, 1]

        train_auc = roc_auc_score(y_train, p_train)
        test_auc = roc_auc_score(y_test, p_test)

        k_list.append(k)
        train_auc_list.append(train_auc)
        test_auc_list.append(test_auc)

        print(f"    -> train AUC = {train_auc:.4f}, test AUC = {test_auc:.4f}")

    # Collect results
    k_results = pd.DataFrame(
        {
            "k": k_list,
            "train_auc": train_auc_list,
            "test_auc": test_auc_list,
        }
    )

    # k vs AUC plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_results["k"], k_results["train_auc"], marker="o", label="Train AUC")
    ax.plot(k_results["k"], k_results["test_auc"], marker="o", label="Test AUC")
    ax.set_xlabel("Number of Components k")
    ax.set_ylabel("AUC")
    ax.set_title(f"{block_name} AUC vs k")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    k_auc_path = os.path.join(BASE_DIR, f"{output_prefix}_k_auc.png")
    plt.savefig(k_auc_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[{block_name}] k vs AUC plot saved: {k_auc_path}")

    # Choose best k by highest test AUC (if tie, choose smallest k)
    best_idx = k_results["test_auc"].idxmax()
    best_k = int(k_results.loc[best_idx, "k"])
    best_test_auc = float(k_results.loc[best_idx, "test_auc"])
    print(f"[{block_name}] Best k = {best_k} (test AUC = {best_test_auc:.4f})")

    # Fit PCA(best_k) on FULL X (imputed) for downstream factors
    pca_best = PCA(n_components=best_k)
    pca_best.fit(X_full_imp)
    F_full = pca_best.transform(X_full_imp)
    factor_cols = [f"{block_name}_ipca_{i+1}" for i in range(best_k)]
    F_full_df = pd.DataFrame(F_full, index=X_clean.index, columns=factor_cols)

    return {
        "k_results": k_results,
        "best_k": best_k,
        "best_test_auc": best_test_auc,
        "factors": F_full_df,
        "pca_model": pca_best,
    }


# ===================== Main =====================

def main():
    print("[INFO] Step8 IPCA + k-selection with diagnostics started.")
    print(f"[INFO] Base directory: {BASE_DIR}")

    # 1. Load labels
    labels = load_labels()
    if Y_DIR_COL not in labels.columns:
        raise ValueError(f"Label column not found: {Y_DIR_COL}")
    if Y_VOL_COL not in labels.columns:
        raise ValueError(f"Label column not found: {Y_VOL_COL}")

    y_dir_cont = labels[Y_DIR_COL]
    y_vol_cont = labels[Y_VOL_COL]

    # 2. Load factors
    dir_factors = load_factor_file(DIR_FACTOR_FILE)
    vol_factors = load_factor_file(VOL_FACTOR_FILE)

    # 去掉可能的多余列（例如 index），只保留非 datetime 列
    dir_factor_cols = [c for c in dir_factors.columns if c != "datetime"]
    vol_factor_cols = [c for c in vol_factors.columns if c != "datetime"]
    dir_factors = dir_factors[dir_factor_cols]
    vol_factors = vol_factors[vol_factor_cols]

    # 3. Align indexes with labels
    dir_df = dir_factors.join(y_dir_cont, how="inner")
    vol_df = vol_factors.join(y_vol_cont, how="inner")

    # Binary labels:
    #   - Direction: y_dir > 0
    #   - Volatility: high vol (above median on TRAIN)
    y_dir_bin = (dir_df[Y_DIR_COL] > 0).astype(int)

    # Vol label series aligned with vol_df
    y_vol_series = vol_df[Y_VOL_COL]

    # Split index for vol to compute threshold on train part
    vol_n = len(vol_df)
    vol_split_idx = int(vol_n * TRAIN_RATIO)
    vol_train_index = vol_df.index[:vol_split_idx]
    y_vol_bin = make_binary_label_for_vol(y_vol_series, vol_train_index)

    # 4. Run IPCA + k-selection for directional block
    print("\n================ Directional Block (dir) ================")
    dir_block_result = run_pca_and_auc_block(
        X=dir_df[dir_factor_cols],
        y=y_dir_bin,
        block_name="dir",
        k_max=K_MAX_DIR,
        output_prefix="step8_dir",
    )

    # Save dir k-results and factors
    dir_k_results_path = os.path.join(BASE_DIR, "step8_dir_k_results.csv")
    dir_block_result["k_results"].to_csv(dir_k_results_path, index=False)
    print(f"[dir] k-results saved: {dir_k_results_path}")

    dir_factors_out = dir_block_result["factors"].reset_index()
    dir_factors_out.to_parquet(
        os.path.join(BASE_DIR, "step8_dir_ipca_factors.parquet"),
        index=False,
    )
    print(f"[dir] IPCA factors saved: step8_dir_ipca_factors.parquet")

    # 5. Run IPCA + k-selection for volatility block
    print("\n================ Volatility Block (vol) ================")
    vol_block_result = run_pca_and_auc_block(
        X=vol_df[vol_factor_cols],
        y=y_vol_bin,
        block_name="vol",
        k_max=K_MAX_VOL,
        output_prefix="step8_vol",
    )

    # Save vol k-results and factors
    vol_k_results_path = os.path.join(BASE_DIR, "step8_vol_k_results.csv")
    vol_block_result["k_results"].to_csv(vol_k_results_path, index=False)
    print(f"[vol] k-results saved: {vol_k_results_path}")

    vol_factors_out = vol_block_result["factors"].reset_index()
    vol_factors_out.to_parquet(
        os.path.join(BASE_DIR, "step8_vol_ipca_factors.parquet"),
        index=False,
    )
    print(f"[vol] IPCA factors saved: step8_vol_ipca_factors.parquet")

    # 6. Simple text report
    report_path = os.path.join(BASE_DIR, "step8_ipca_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("STEP8 IPCA + k-selection Report\n")
        f.write(f"Generated at: {datetime.now().isoformat()}\n")
        f.write("=" * 80 + "\n\n")

        f.write("Directional Block (dir):\n")
        f.write(f"  Best k_dir = {dir_block_result['best_k']}\n")
        f.write(f"  Best test AUC_dir = {dir_block_result['best_test_auc']:.6f}\n")
        f.write(f"  k-results CSV: step8_dir_k_results.csv\n")
        f.write(f"  Scree/CEV PNG: step8_dir_scree_cev.png\n")
        f.write(f"  k-AUC PNG:     step8_dir_k_auc.png\n\n")

        f.write("Volatility Block (vol):\n")
        f.write(f"  Best k_vol = {vol_block_result['best_k']}\n")
        f.write(f"  Best test AUC_vol = {vol_block_result['best_test_auc']:.6f}\n")
        f.write(f"  k-results CSV: step8_vol_k_results.csv\n")
        f.write(f"  Scree/CEV PNG: step8_vol_scree_cev.png\n")
        f.write(f"  k-AUC PNG:     step8_vol_k_auc.png\n\n")

        f.write("Notes:\n")
        f.write("  - Directional labels: y_dir_h240_s1 > 0 as class 1.\n")
        f.write("  - Volatility labels: y_vol_h240_s1 above TRAIN median as class 1.\n")
        f.write("  - PCA is applied on z-scored & winsorized factors from step7.\n")
        f.write("  - NaNs in factors are imputed using TRAIN mean per column.\n")

    print(f"[INFO] Report saved: {report_path}")
    print("[SUCCESS] Step8 IPCA + k-selection finished.")


if __name__ == "__main__":
    main()