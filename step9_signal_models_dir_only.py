#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step9_signal_models_dir_only.py

Direction-only signal construction in TWO variants:

Variant A: IPCA factors (step8 outputs)
    Inputs:
        * step8_dir_ipca_factors.parquet  (dir_f1..dir_fK)
        * step8_vol_ipca_factors.parquet  (vol_f1..vol_fK)
        * step4_label.parquet             (y_dir_h240_s1, y_vol_h240_s1, datetime)

Variant B: RAW factors (step7 outputs, already zscore+winsor)
    Inputs:
        * step7_dir_only.parquet          (final directional factors)
        * step7_vol_only.parquet          (final volatility factors)
        * step4_label.parquet             (same as above)

For each variant we:

    1) Fit Direction model:
         Features: directional factors
         Target  : y_dir_h240_s1 > 0  (binary)
         Model   : Logistic Regression
         Output  : p_dir = P(up | dir factors)

    2) Fit Volatility model:
         Features: volatility factors
         Target  : high_vol (binary)
                   high_vol = 1{ y_vol_h240_s1 >= 70% quantile on TRAIN }
         Model   : Logistic Regression
         Output  : p_vol = P(high volatility | vol factors)

    3) Generate final signal based on p_dir only (direction-only strategy)

Outputs (IPCA variant):
    * step9_dir_only_dir_model_probs.parquet
    * step9_dir_only_vol_model_probs.parquet
    * step9_dir_only_combined_signal.parquet

Outputs (RAW variant):
    * step9_dir_only_raw_dir_model_probs.parquet
    * step9_dir_only_raw_vol_model_probs.parquet
    * step9_dir_only_raw_combined_signal.parquet
"""

import os
import warnings
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

warnings.filterwarnings("ignore")

# ===================== Config =====================

BASE_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone"

# ---------- IPCA factor files ----------
DIR_FACTORS_IPCA_FILE = "step8_dir_ipca_factors.parquet"
VOL_FACTORS_IPCA_FILE = "step8_vol_ipca_factors.parquet"

# ---------- RAW factor files (from step7) ----------
DIR_FACTORS_RAW_FILE = "step7_dir_only.parquet"
VOL_FACTORS_RAW_FILE = "step7_vol_only.parquet"

# Label file & columns (fixed horizons h_dir = h_vol = 240)
LABEL_FILE = "step4_label.parquet"
Y_DIR_COL = "y_dir_h240_s1"
Y_VOL_COL = "y_vol_h240_s1"

# Output files: IPCA variant (dir-only)
OUT_DIR_PROB_IPCA = "step9_dir_only_dir_model_probs.parquet"
OUT_VOL_PROB_IPCA = "step9_dir_only_vol_model_probs.parquet"
OUT_COMBINED_IPCA = "step9_dir_only_combined_signal.parquet"

# Output files: RAW variant (dir-only)
OUT_DIR_PROB_RAW = "step9_dir_only_raw_dir_model_probs.parquet"
OUT_VOL_PROB_RAW = "step9_dir_only_raw_vol_model_probs.parquet"
OUT_COMBINED_RAW = "step9_dir_only_raw_combined_signal.parquet"

TRAIN_FRACTION = 0.7  # time-based split

# ===================== Helpers =====================


def _load_with_datetime_index(path: str) -> pd.DataFrame:
    """Load parquet and ensure datetime index."""
    df = pd.read_parquet(path)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
        df = df.set_index("datetime")
    else:
        if not np.issubdtype(df.index.dtype, np.datetime64):
            try:
                df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
            except Exception:
                pass
    df = df.sort_index()
    return df


def time_series_split(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    train_fraction: float = 0.7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Time-ordered train/test split.

    NOTE: 这里假定 df 已经在外面 dropna 过，不再在函数内部做 dropna，
    以保证 is_train mask 的长度和 df 完全一致。
    """
    n = len(df)
    split_idx = int(n * train_fraction)

    df_train = df.iloc[:split_idx]
    df_test = df.iloc[split_idx:]

    X_train = df_train[feature_cols].values
    y_train = df_train[target_col].values
    X_test = df_test[feature_cols].values
    y_test = df_test[target_col].values

    is_train = np.zeros(n, dtype=bool)
    is_train[:split_idx] = True

    return X_train, X_test, y_train, y_test, is_train


def fit_logistic(
    X_train: np.ndarray, y_train: np.ndarray
) -> LogisticRegression:
    """Fit a simple L2 logistic regression with balanced class weights."""
    clf = LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        max_iter=500,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_probs(
    y_train: np.ndarray,
    p_train: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    name: str,
) -> None:
    """Print AUC / Brier / log-loss diagnostics."""

    def safe_auc(y, p):
        if len(np.unique(y)) < 2:
            return np.nan
        return roc_auc_score(y, p)

    train_auc = safe_auc(y_train, p_train)
    test_auc = safe_auc(y_test, p_test)

    train_brier = brier_score_loss(y_train, p_train)
    test_brier = brier_score_loss(y_test, p_test)

    eps = 1e-6
    train_ll = log_loss(y_train, np.clip(p_train, eps, 1 - eps))
    test_ll = log_loss(y_test, np.clip(p_test, eps, 1 - eps))

    print(f"\n[{name}] Performance:")
    print(f"  Train AUC    : {train_auc:.4f}")
    print(f"  Test  AUC    : {test_auc:.4f}")
    print(f"  Train Brier  : {train_brier:.6f}")
    print(f"  Test  Brier  : {test_brier:.6f}")
    print(f"  Train LogLoss: {train_ll:.6f}")
    print(f"  Test  LogLoss: {test_ll:.6f}")


# ===================== Core pipeline (shared by IPCA & RAW) =====================


def run_two_model_pipeline(
    mode_name: str,
    labels: pd.DataFrame,
    dir_factors: pd.DataFrame,
    vol_factors: pd.DataFrame,
    out_dir_prob: str,
    out_vol_prob: str,
    out_combined: str,
) -> None:
    """
    Shared pipeline used for both IPCA factors and RAW factors.

    Parameters
    ----------
    mode_name : str
        "IPCA" or "RAW" (only for printing).
    labels : pd.DataFrame
        With datetime index and columns [Y_DIR_COL, Y_VOL_COL].
    dir_factors : pd.DataFrame
        Directional factor block (datetime index, factor columns only).
    vol_factors : pd.DataFrame
        Volatility factor block (datetime index, factor columns only).
    out_dir_prob, out_vol_prob, out_combined : str
        Output file names relative to BASE_DIR.
    """
    print(f"\n================ {mode_name} variant ====================")

    dir_cols = [c for c in dir_factors.columns if c != "datetime"]
    vol_cols = [c for c in vol_factors.columns if c != "datetime"]

    if not dir_cols:
        raise ValueError(f"[{mode_name}] No directional factor columns found.")
    if not vol_cols:
        raise ValueError(f"[{mode_name}] No volatility factor columns found.")

    print(f"[{mode_name}] Direction factors count: {len(dir_cols)}")
    print(f"[{mode_name}] Volatility factors count: {len(vol_cols)}")

    # Align all on datetime index
    df_all = labels.join(dir_factors[dir_cols], how="inner").join(
        vol_factors[vol_cols], how="inner"
    )
    df_all = df_all.sort_index()
    print(f"[{mode_name}] Merged data shape: {df_all.shape}")

    # ---------- Direction model ----------
    print(f"\n[{mode_name}] === Direction model (p_dir) ===")
    df_dir = df_all.copy()
    df_dir["y_dir_bin"] = (df_dir[Y_DIR_COL] > 0).astype(int)

    # 清理 NaN：只保留方向因子和 y_dir_bin 都完整的样本
    df_dir_clean = df_dir.dropna(subset=dir_cols + ["y_dir_bin"])
    print(f"[{mode_name}][dir] After dropna: {df_dir_clean.shape[0]} rows")

    X_train_dir, X_test_dir, y_train_dir, y_test_dir, is_train_dir = time_series_split(
        df_dir_clean,
        target_col="y_dir_bin",
        feature_cols=dir_cols,
        train_fraction=TRAIN_FRACTION,
    )
    print(
        f"[{mode_name}][dir] Train size: {len(y_train_dir)}, "
        f"Test size: {len(y_test_dir)}"
    )

    dir_clf = fit_logistic(X_train_dir, y_train_dir)

    # 对 clean 样本做预测（长度与 df_dir_clean 一致，不含 NaN）
    p_dir_all = dir_clf.predict_proba(df_dir_clean[dir_cols].values)[:, 1]
    p_dir_train = p_dir_all[is_train_dir]
    p_dir_test = p_dir_all[~is_train_dir]

    evaluate_probs(
        y_train_dir, p_dir_train, y_test_dir, p_dir_test, name=f"{mode_name} Direction"
    )

    dir_prob_df = pd.DataFrame(
        {
            "datetime": df_dir_clean.index,
            "y_dir_raw": df_dir_clean[Y_DIR_COL].values,
            "y_dir_bin": df_dir_clean["y_dir_bin"].values,
            "p_dir": p_dir_all,
            "is_train": is_train_dir.astype(int),
        }
    )
    dir_prob_path = os.path.join(BASE_DIR, out_dir_prob)
    dir_prob_df.to_parquet(dir_prob_path, index=False)
    print(f"[{mode_name}] Direction probabilities saved to: {dir_prob_path}")

    # ---------- Volatility model ----------
    print(f"\n[{mode_name}] === Volatility model (p_vol) ===")
    df_vol = df_all.copy()

    # 清理 NaN：只保留波动因子和 y_vol 原始值都完整的样本
    df_vol_clean = df_vol.dropna(subset=vol_cols + [Y_VOL_COL])
    print(f"[{mode_name}][vol] After dropna: {df_vol_clean.shape[0]} rows")

    # 先按照时间切分，基于 TRAIN 部分的 y_vol_raw 计算阈值
    n_vol = len(df_vol_clean)
    split_idx_vol = int(n_vol * TRAIN_FRACTION)

    y_vol_train_raw = df_vol_clean[Y_VOL_COL].iloc[:split_idx_vol].values
    vol_thresh = np.nanquantile(y_vol_train_raw, 0.7)
    print(
        f"[{mode_name}][vol] High-vol threshold "
        f"(train 70% quantile of {Y_VOL_COL}): {vol_thresh:.6f}"
    )

    df_vol_clean["y_vol_high"] = (df_vol_clean[Y_VOL_COL] >= vol_thresh).astype(int)

    X_train_vol, X_test_vol, y_train_vol, y_test_vol, is_train_vol = time_series_split(
        df_vol_clean,
        target_col="y_vol_high",
        feature_cols=vol_cols,
        train_fraction=TRAIN_FRACTION,
    )
    print(
        f"[{mode_name}][vol] Train size: {len(y_train_vol)}, "
        f"Test size: {len(y_test_vol)}"
    )

    vol_clf = fit_logistic(X_train_vol, y_train_vol)

    p_vol_all = vol_clf.predict_proba(df_vol_clean[vol_cols].values)[:, 1]
    p_vol_train = p_vol_all[is_train_vol]
    p_vol_test = p_vol_all[~is_train_vol]

    evaluate_probs(
        y_train_vol, p_vol_train, y_test_vol, p_vol_test, name=f"{mode_name} Volatility"
    )

    vol_prob_df = pd.DataFrame(
        {
            "datetime": df_vol_clean.index,
            "y_vol_raw": df_vol_clean[Y_VOL_COL].values,
            "y_vol_high": df_vol_clean["y_vol_high"].values,
            "p_vol": p_vol_all,
            "is_train": is_train_vol.astype(int),
        }
    )
    vol_prob_path = os.path.join(BASE_DIR, out_vol_prob)
    vol_prob_df.to_parquet(vol_prob_path, index=False)
    print(f"[{mode_name}] Volatility probabilities saved to: {vol_prob_path}")

    # ---------- Generate final signal based on p_dir only ----------
    print(f"\n[{mode_name}] === Generating final signal based on p_dir only ===")

    prob_merged = (
        dir_prob_df.set_index("datetime")
        .join(
            vol_prob_df.set_index("datetime"),
            how="inner",
            lsuffix="_dir",
            rsuffix="_vol",
        )
        .sort_index()
    )

    p_dir = prob_merged["p_dir"].values
    p_vol = prob_merged["p_vol"].values

    dir_long_q = prob_merged["p_dir"].quantile(0.7)
    dir_short_q = prob_merged["p_dir"].quantile(0.3)
    vol_q = prob_merged["p_vol"].quantile(0.7)

    print(f"[{mode_name}][signal] dir_long_q (70%):  {dir_long_q:.6f}")
    print(f"[{mode_name}][signal] dir_short_q (30%): {dir_short_q:.6f}")
    print(f"[{mode_name}][signal] vol_q (70%):       {vol_q:.6f}")

    long_mask = (p_dir >= dir_long_q)
    short_mask = (p_dir <= dir_short_q)

    # Direction-only scoring: no volatility adjustment
    S_score = (p_dir - 0.5)

    long_signal = long_mask.astype(int)
    short_signal = -short_mask.astype(int)
    final_signal = long_signal + short_signal  # in {-1,0,1}

    combined_df = prob_merged.copy()
    # Note: g_vol not used in dir-only strategy
    combined_df["g_vol"] = np.full_like(p_vol, np.nan)
    combined_df["S_score"] = S_score
    combined_df["long_signal"] = long_signal
    combined_df["short_signal"] = short_signal
    combined_df["final_signal"] = final_signal

    combined_path = os.path.join(BASE_DIR, out_combined)
    combined_df.reset_index().to_parquet(combined_path, index=False)
    print(f"[{mode_name}] Combined signal saved to: {combined_path}")


# ===================== Main =====================

def main():
    print("[INFO] Step9 signal models started.")
    print(f"[INFO] Base directory: {BASE_DIR}")

    # ---------- Load labels once ----------
    print("[INFO] Loading labels...")
    labels = _load_with_datetime_index(os.path.join(BASE_DIR, LABEL_FILE))
    needed_cols = [c for c in labels.columns if c in {Y_DIR_COL, Y_VOL_COL}]
    if len(needed_cols) < 2:
        raise ValueError(
            f"Label file must contain {Y_DIR_COL} and {Y_VOL_COL}, "
            f"but got {labels.columns.tolist()}"
        )
    labels = labels[needed_cols]
    print(f"[OK] Labels loaded, shape: {labels.shape}")

    # ---------- Variant A: IPCA factors ----------
    print("\n========== Variant A: IPCA factors ==========")
    dir_ipca = _load_with_datetime_index(os.path.join(BASE_DIR, DIR_FACTORS_IPCA_FILE))
    vol_ipca = _load_with_datetime_index(os.path.join(BASE_DIR, VOL_FACTORS_IPCA_FILE))

    run_two_model_pipeline(
        mode_name="IPCA",
        labels=labels,
        dir_factors=dir_ipca,
        vol_factors=vol_ipca,
        out_dir_prob=OUT_DIR_PROB_IPCA,
        out_vol_prob=OUT_VOL_PROB_IPCA,
        out_combined=OUT_COMBINED_IPCA,
    )

    # ---------- Variant B: RAW factors (step7 outputs) ----------
    print("\n========== Variant B: RAW factors (step7 outputs) ==========")
    dir_raw = _load_with_datetime_index(os.path.join(BASE_DIR, DIR_FACTORS_RAW_FILE))
    vol_raw = _load_with_datetime_index(os.path.join(BASE_DIR, VOL_FACTORS_RAW_FILE))

    run_two_model_pipeline(
        mode_name="RAW",
        labels=labels,
        dir_factors=dir_raw,
        vol_factors=vol_raw,
        out_dir_prob=OUT_DIR_PROB_RAW,
        out_vol_prob=OUT_VOL_PROB_RAW,
        out_combined=OUT_COMBINED_RAW,
    )

    print("\n[SUCCESS] Step9 finished.")
    print("  Files generated (IPCA variant):")
    print(f"    - {OUT_DIR_PROB_IPCA}")
    print(f"    - {OUT_VOL_PROB_IPCA}")
    print(f"    - {OUT_COMBINED_IPCA}")
    print("  Files generated (RAW variant):")
    print(f"    - {OUT_DIR_PROB_RAW}")
    print(f"    - {OUT_VOL_PROB_RAW}")
    print(f"    - {OUT_COMBINED_RAW}")


if __name__ == "__main__":
    main()