#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step10_evaluate_ipca_vs_raw.py

Compare IPCA vs RAW signal pipelines using step9 outputs.

Inputs (all under BASE_DIR):
  - step4_label.parquet
  - IPCA variant:
      * step9_dir_model_probs.parquet
      * step9_vol_model_probs.parquet
      * step9_combined_signal.parquet
  - RAW variant:
      * step9_raw_dir_model_probs.parquet
      * step9_raw_vol_model_probs.parquet
      * step9_raw_combined_signal.parquet

Outputs:
  - step10_evaluate_ipca_vs_raw.txt      (text report)
  - step10_dir_auc_bar.png               (dir AUC train/test bar chart)
  - step10_vol_auc_bar.png               (vol AUC train/test bar chart)
  - step10_dir_roc_ipca_vs_raw.png       (direction ROC comparison, test)
  - step10_vol_roc_ipca_vs_raw.png       (vol ROC comparison, test)
  - step10_pnl_ipca_vs_raw.png           (PnL curve comparison, test)
  - step10_dir_rolling_auc.png           (rolling AUC, direction, test)
  - step10_dir_rolling_ic.png            (rolling IC, direction, test)
  - step10_vol_rolling_auc.png           (rolling AUC, vol, test)
  - step10_vol_rolling_ic.png            (rolling IC, vol, test)
"""

import os
import warnings
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    log_loss,
    accuracy_score,
    precision_score,
    recall_score,
    roc_curve,
)

warnings.filterwarnings("ignore")

BASE_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone"
LABEL_FILE = "step4_label.parquet"

# Output files
REPORT_FILE = "step10_evaluate_ipca_vs_raw.txt"


# =============== Utility functions ===============

def safe_dropna_for_cols(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Drop rows with NaN in specified columns."""
    return df.dropna(subset=list(cols))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    name: str,
) -> Dict[str, float]:
    """Compute common classification metrics for probability outputs."""
    metrics = {}
    # Remove NaNs
    mask = ~(np.isnan(y_true) | np.isnan(y_prob))
    y_true_clean = y_true[mask]
    y_prob_clean = y_prob[mask]

    if len(y_true_clean) == 0:
        return {k: np.nan for k in ["auc", "brier", "logloss", "acc", "prec", "rec"]}

    # Binary labels should be 0/1
    unique_vals = np.unique(y_true_clean)
    if len(unique_vals) < 2:
        # Cannot compute AUC etc.
        return {k: np.nan for k in ["auc", "brier", "logloss", "acc", "prec", "rec"]}

    # Threshold = 0.5
    y_pred = (y_prob_clean >= 0.5).astype(int)

    try:
        metrics["auc"] = roc_auc_score(y_true_clean, y_prob_clean)
    except Exception:
        metrics["auc"] = np.nan

    try:
        metrics["brier"] = brier_score_loss(y_true_clean, y_prob_clean)
    except Exception:
        metrics["brier"] = np.nan

    try:
        metrics["logloss"] = log_loss(y_true_clean, y_prob_clean)
    except Exception:
        metrics["logloss"] = np.nan

    metrics["acc"] = accuracy_score(y_true_clean, y_pred)
    metrics["prec"] = precision_score(y_true_clean, y_pred, zero_division=0)
    metrics["rec"] = recall_score(y_true_clean, y_pred, zero_division=0)

    return metrics


def compute_pnl_stats(
    returns: np.ndarray,
    signals: np.ndarray,
    annualization_factor: float = 2190.0,
) -> Dict[str, float]:
    """
    Simple PnL stats: mean, std, sharpe, hit_ratio, num_trades.
    returns: future return (e.g. y_dir_h240_s1)
    signals: final_signal in {-1,0,1}
    """
    mask = ~np.isnan(returns) & ~np.isnan(signals)
    r = returns[mask]
    s = signals[mask]

    trade_mask = s != 0
    if trade_mask.sum() == 0:
        return {
            "mean_ret": np.nan,
            "std_ret": np.nan,
            "sharpe": np.nan,
            "hit_ratio": np.nan,
            "num_trades": 0,
        }

    strat_ret = r[trade_mask] * s[trade_mask]
    mean_ret = np.mean(strat_ret)
    std_ret = np.std(strat_ret)
    sharpe = np.nan
    if std_ret > 0:
        sharpe = mean_ret / std_ret * np.sqrt(annualization_factor)

    hit_ratio = np.mean(strat_ret > 0)

    return {
        "mean_ret": mean_ret,
        "std_ret": std_ret,
        "sharpe": sharpe,
        "hit_ratio": hit_ratio,
        "num_trades": trade_mask.sum(),
    }


def compute_spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, ignoring NaNs."""
    from scipy.stats import spearmanr

    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 10:
        return np.nan
    corr, _ = spearmanr(x[mask], y[mask])
    return float(corr)


def compute_quantile_and_topk(
    prob: np.ndarray,
    label_bin: np.ndarray,
    label_cont: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    分层 / quantile 分析 + Top-k 命中率（基于 test 集）。
    返回：
      - quantile_stats: DataFrame，含 decile, count, mean_prob, mean_label_bin, mean_label_cont
      - topk_stats: dict，含 top10_acc, top10_mean_cont, top10_n, top30_acc, top30_mean_cont, top30_n
    """
    mask = (~np.isnan(prob) &
            ~np.isnan(label_bin) &
            ~np.isnan(label_cont))
    if mask.sum() < 100:
        empty_df = pd.DataFrame(
            columns=["decile", "count", "mean_prob", "mean_label_bin", "mean_label_cont"]
        )
        topk_stats = {
            "top10_acc": np.nan,
            "top10_mean_cont": np.nan,
            "top10_n": 0,
            "top30_acc": np.nan,
            "top30_mean_cont": np.nan,
            "top30_n": 0,
        }
        return empty_df, topk_stats

    df = pd.DataFrame({
        "prob": prob[mask],
        "y_bin": label_bin[mask],
        "y_cont": label_cont[mask],
    })

    try:
        df["decile"] = pd.qcut(
            df["prob"],
            10,
            labels=False,
            duplicates="drop"
        )
    except Exception:
        empty_df = pd.DataFrame(
            columns=["decile", "count", "mean_prob", "mean_label_bin", "mean_label_cont"]
        )
        topk_stats = {
            "top10_acc": np.nan,
            "top10_mean_cont": np.nan,
            "top10_n": 0,
            "top30_acc": np.nan,
            "top30_mean_cont": np.nan,
            "top30_n": 0,
        }
        return empty_df, topk_stats

    grouped = df.groupby("decile", as_index=False).agg(
        count=("prob", "size"),
        mean_prob=("prob", "mean"),
        mean_label_bin=("y_bin", "mean"),
        mean_label_cont=("y_cont", "mean"),
    )
    quantile_stats = grouped.sort_values("decile").reset_index(drop=True)

    # Top-10%：最高 decile
    max_dec = df["decile"].max()
    mask_top10 = df["decile"] == max_dec
    top10_n = mask_top10.sum()
    if top10_n > 0:
        top10_acc = df.loc[mask_top10, "y_bin"].mean()
        top10_mean_cont = df.loc[mask_top10, "y_cont"].mean()
    else:
        top10_acc = np.nan
        top10_mean_cont = np.nan

    # Top-30%：最高三个 decile
    min_dec_for_top30 = max(0, max_dec - 2)
    mask_top30 = df["decile"] >= min_dec_for_top30
    top30_n = mask_top30.sum()
    if top30_n > 0:
        top30_acc = df.loc[mask_top30, "y_bin"].mean()
        top30_mean_cont = df.loc[mask_top30, "y_cont"].mean()
    else:
        top30_acc = np.nan
        top30_mean_cont = np.nan

    topk_stats = {
        "top10_acc": float(top10_acc),
        "top10_mean_cont": float(top10_mean_cont),
        "top10_n": int(top10_n),
        "top30_acc": float(top30_acc),
        "top30_mean_cont": float(top30_mean_cont),
        "top30_n": int(top30_n),
    }

    return quantile_stats, topk_stats


def compute_rolling_stats(
    prob: np.ndarray,
    label_bin: np.ndarray,
    label_cont: np.ndarray,
    times: np.ndarray,
    window_n: int = 50000,
    step_n: int = 10000,
) -> pd.DataFrame:
    """
    简单的滚动 AUC / IC（时间序列窗口）。
    返回 DataFrame: columns = ['time', 'auc', 'ic']
    """
    mask = (~np.isnan(prob) &
            ~np.isnan(label_bin) &
            ~np.isnan(label_cont))
    prob_c = prob[mask]
    label_bin_c = label_bin[mask]
    label_cont_c = label_cont[mask]
    times_c = times[mask]

    n = len(prob_c)
    if n < window_n:
        return pd.DataFrame(columns=["time", "auc", "ic"])

    rows = []
    from scipy.stats import spearmanr

    start = 0
    while start + window_n <= n:
        end = start + window_n
        p_win = prob_c[start:end]
        yb_win = label_bin_c[start:end]
        yc_win = label_cont_c[start:end]

        # AUC
        auc_val = np.nan
        if len(np.unique(yb_win)) >= 2:
            try:
                auc_val = roc_auc_score(yb_win, p_win)
            except Exception:
                auc_val = np.nan

        # Spearman IC
        ic_val = np.nan
        try:
            ic_val, _ = spearmanr(p_win, yc_win)
        except Exception:
            ic_val = np.nan

        t_mid = times_c[start + window_n // 2]
        rows.append({"time": t_mid, "auc": auc_val, "ic": ic_val})

        start += step_n

    roll_df = pd.DataFrame(rows)
    roll_df = roll_df.dropna(subset=["time"]).reset_index(drop=True)
    return roll_df


def ensure_train_test_flags(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    如果 df 中没有 is_train / is_test 列，则按照时间顺序做一个 70% / 30% split，
    并补充 is_train, is_test 两列。
    """
    if ("is_train" in df.columns) and ("is_test" in df.columns):
        print(f"[INFO] {name}: is_train/is_test already present.")
        return df

    print(f"[WARN] {name}: is_train/is_test not found, creating by 70/30 time split...")
    df_sorted = df.sort_index()
    n = len(df_sorted)
    cutoff = int(n * 0.7)
    is_train = np.zeros(n, dtype=bool)
    is_train[:cutoff] = True
    is_test = ~is_train
    df_sorted["is_train"] = is_train
    df_sorted["is_test"] = is_test
    return df_sorted


# =============== Load data ===============

def load_labels() -> pd.DataFrame:
    path = os.path.join(BASE_DIR, LABEL_FILE)
    labels = pd.read_parquet(path)
    labels["datetime"] = pd.to_datetime(labels["datetime"], utc=True).dt.tz_localize(None)
    labels = labels.set_index("datetime").sort_index()
    needed_cols = ["y_dir_h240_s1", "y_vol_h240_s1"]
    labels = labels[needed_cols]
    return labels


def load_variant_combined(name: str, filename: str) -> pd.DataFrame:
    path = os.path.join(BASE_DIR, filename)
    df = pd.read_parquet(path)
    # 对齐 datetime
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
        df = df.set_index("datetime").sort_index()
    else:
        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
        df = df.sort_index()

    print(f"[INFO] {name} combined signal loaded, shape: {df.shape}")
    return df


# =============== Evaluation per variant ===============

def evaluate_variant(
    name: str,
    combined_df: pd.DataFrame,
    labels: pd.DataFrame,
    global_vol_threshold: float,
) -> Dict[str, Any]:
    """
    Evaluate one variant (IPCA or RAW) against labels.
    Returns a dict with metrics, curves, quantiles, top-k, rolling stats.
    """
    # Merge with labels（保持 is_train/is_test）
    df = combined_df.join(labels, how="inner")
    df = df.sort_index()

    if "is_train" not in df.columns or "is_test" not in df.columns:
        raise ValueError(f"{name} combined DF missing is_train/is_test columns even after ensure_train_test_flags.")

    # Direction binary label
    df["y_dir_bin"] = (df["y_dir_h240_s1"] > 0).astype(int)
    # Vol binary label
    df["y_vol_high"] = (df["y_vol_h240_s1"] >= global_vol_threshold).astype(int)

    # Drop rows with NaNs in critical columns
    df = safe_dropna_for_cols(
        df,
        ["p_dir", "p_vol",
         "y_dir_h240_s1", "y_dir_bin",
         "y_vol_h240_s1", "y_vol_high"]
    )

    # Train / Test masks
    train_mask = df["is_train"].astype(bool)
    test_mask = df["is_test"].astype(bool)

    results: Dict[str, Any] = {}

    # ---------- Direction metrics ----------
    for split_name, mask in [("train", train_mask), ("test", test_mask)]:
        sub = df[mask]
        y_true_dir = sub["y_dir_bin"].values
        p_dir = sub["p_dir"].values

        dir_metrics = compute_classification_metrics(y_true_dir, p_dir, f"{name}_dir_{split_name}")
        dir_ic = compute_spearman_ic(p_dir, sub["y_dir_h240_s1"].values)

        results[f"dir_{split_name}"] = dir_metrics
        results[f"dir_{split_name}"]["ic_spearman"] = dir_ic
        results[f"dir_{split_name}"]["n_samples"] = len(sub)

    # ---------- Volatility metrics ----------
    for split_name, mask in [("train", train_mask), ("test", test_mask)]:
        sub = df[mask]
        y_true_vol = sub["y_vol_high"].values
        p_vol = sub["p_vol"].values

        vol_metrics = compute_classification_metrics(y_true_vol, p_vol, f"{name}_vol_{split_name}")
        vol_ic = compute_spearman_ic(p_vol, sub["y_vol_h240_s1"].values)

        results[f"vol_{split_name}"] = vol_metrics
        results[f"vol_{split_name}"]["ic_spearman"] = vol_ic
        results[f"vol_{split_name}"]["n_samples"] = len(sub)

    # ---------- PnL (test only) ----------
    test = df[test_mask]
    pnl_stats = compute_pnl_stats(
        test["y_dir_h240_s1"].values,
        test["final_signal"].values,
        annualization_factor=2190.0,
    )
    results["pnl_test"] = pnl_stats

    mask_p = ~np.isnan(test["y_dir_h240_s1"].values) & ~np.isnan(test["final_signal"].values)
    strat_ret = test["y_dir_h240_s1"].values[mask_p] * test["final_signal"].values[mask_p]
    dates = test.index.values[mask_p]
    cum_pnl = np.cumsum(strat_ret)
    results["pnl_curve"] = (dates, cum_pnl)

    # ---------- Quantile & Top-k (Direction, test only) ----------
    dir_q_stats, dir_topk = compute_quantile_and_topk(
        prob=test["p_dir"].values,
        label_bin=test["y_dir_bin"].values,
        label_cont=test["y_dir_h240_s1"].values,
    )
    results["dir_quantiles"] = dir_q_stats
    results["dir_topk"] = dir_topk

    # ---------- Quantile (Volatility, test only) ----------
    vol_q_stats, vol_topk = compute_quantile_and_topk(
        prob=test["p_vol"].values,
        label_bin=test["y_vol_high"].values,
        label_cont=test["y_vol_h240_s1"].values,
    )
    results["vol_quantiles"] = vol_q_stats
    results["vol_topk"] = vol_topk  # 先存着，以后想用可以用

    # ---------- Rolling IC / AUC ----------
    dir_roll = compute_rolling_stats(
        prob=test["p_dir"].values,
        label_bin=test["y_dir_bin"].values,
        label_cont=test["y_dir_h240_s1"].values,
        times=test.index.values,
        window_n=50000,
        step_n=10000,
    )
    results["dir_rolling"] = dir_roll

    vol_roll = compute_rolling_stats(
        prob=test["p_vol"].values,
        label_bin=test["y_vol_high"].values,
        label_cont=test["y_vol_h240_s1"].values,
        times=test.index.values,
        window_n=50000,
        step_n=10000,
    )
    results["vol_rolling"] = vol_roll

    # 存 df
    results["df_merged"] = df

    return results


# =============== Plotting helpers ===============

def plot_auc_bar(dir_metrics_ipca, dir_metrics_raw, vol_metrics_ipca, vol_metrics_raw):
    """Bar charts for train/test AUC of IPCA vs RAW (dir & vol)."""
    labels = ["Train", "Test"]
    x = np.arange(len(labels))
    width = 0.35

    # Direction AUC
    fig, ax = plt.subplots(figsize=(6, 4))
    dir_auc_ipca = [dir_metrics_ipca["dir_train"]["auc"], dir_metrics_ipca["dir_test"]["auc"]]
    dir_auc_raw = [dir_metrics_raw["dir_train"]["auc"], dir_metrics_raw["dir_test"]["auc"]]

    ax.bar(x - width / 2, dir_auc_ipca, width, label="IPCA")
    ax.bar(x + width / 2, dir_auc_raw, width, label="RAW")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("AUC")
    ax.set_title("Directional AUC: IPCA vs RAW")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, "step10_dir_auc_bar.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] Saved: {out_path}")

    # Volatility AUC
    fig, ax = plt.subplots(figsize=(6, 4))
    vol_auc_ipca = [vol_metrics_ipca["vol_train"]["auc"], vol_metrics_ipca["vol_test"]["auc"]]
    vol_auc_raw = [vol_metrics_raw["vol_train"]["auc"], vol_metrics_raw["vol_test"]["auc"]]

    ax.bar(x - width / 2, vol_auc_ipca, width, label="IPCA")
    ax.bar(x + width / 2, vol_auc_raw, width, label="RAW")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("AUC")
    ax.set_title("Volatility AUC: IPCA vs RAW")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, "step10_vol_auc_bar.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] Saved: {out_path}")


def plot_roc_comparison(
    df_ipca: pd.DataFrame,
    df_raw: pd.DataFrame,
    label_col: str,
    prob_col: str,
    high_label: bool,
    title: str,
    filename: str,
):
    ipca_sub = df_ipca[df_ipca["is_test"].astype(bool)].copy()
    raw_sub = df_raw[df_raw["is_test"].astype(bool)].copy()

    ipca_sub = safe_dropna_for_cols(ipca_sub, [label_col, prob_col])
    raw_sub = safe_dropna_for_cols(raw_sub, [label_col, prob_col])

    if ipca_sub.empty or raw_sub.empty:
        print(f"[WARN] Not enough data for ROC plot: {filename}")
        return

    y_ipca = ipca_sub[label_col].values
    p_ipca = ipca_sub[prob_col].values
    y_raw = raw_sub[label_col].values
    p_raw = raw_sub[prob_col].values

    fpr_ipca, tpr_ipca, _ = roc_curve(y_ipca, p_ipca)
    fpr_raw, tpr_raw, _ = roc_curve(y_raw, p_raw)

    auc_ipca = roc_auc_score(y_ipca, p_ipca) if len(np.unique(y_ipca)) > 1 else np.nan
    auc_raw = roc_auc_score(y_raw, p_raw) if len(np.unique(y_raw)) > 1 else np.nan

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr_ipca, tpr_ipca, label=f"IPCA (AUC={auc_ipca:.3f})")
    ax.plot(fpr_raw, tpr_raw, label=f"RAW (AUC={auc_raw:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, filename)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] Saved: {out_path}")


def plot_pnl_curves(
    pnl_ipca: Tuple[np.ndarray, np.ndarray],
    pnl_raw: Tuple[np.ndarray, np.ndarray],
):
    dates_ipca, cum_pnl_ipca = pnl_ipca
    dates_raw, cum_pnl_raw = pnl_raw

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(dates_ipca, cum_pnl_ipca, label="IPCA")
    ax.plot(dates_raw, cum_pnl_raw, label="RAW", alpha=0.8)
    ax.set_title("Strategy cumulative PnL (test only)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Cumulative PnL (arbitrary units)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, "step10_pnl_ipca_vs_raw.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] Saved: {out_path}")


def plot_rolling_metric(
    roll_ipca: pd.DataFrame,
    roll_raw: pd.DataFrame,
    col: str,
    title: str,
    filename: str,
):
    if roll_ipca.empty or roll_raw.empty:
        print(f"[WARN] Rolling data empty for {filename}")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(roll_ipca["time"], roll_ipca[col], label=f"IPCA {col.upper()}")
    ax.plot(roll_raw["time"], roll_raw[col], label=f"RAW {col.upper()}", alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel(col.upper())
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, filename)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] Saved: {out_path}")


# =============== Main ===============

def main():
    print("[INFO] Step10 evaluation (IPCA vs RAW) started.")
    print(f"[INFO] Base directory: {BASE_DIR}")

    # 1. Load labels
    labels = load_labels()
    print(f"[OK] Labels loaded, shape: {labels.shape}")

    # 2. Load combined signals
    df_ipca = load_variant_combined("IPCA", "step9_combined_signal.parquet")
    df_raw = load_variant_combined("RAW", "step9_raw_combined_signal.parquet")

    # 2.1 确保 is_train / is_test 存在
    df_ipca = ensure_train_test_flags(df_ipca, "IPCA")
    df_raw = ensure_train_test_flags(df_raw, "RAW")

    # 3. Global high-vol threshold (基于 IPCA train)
    df_ipca_lab = df_ipca.join(labels, how="inner").sort_index()
    if "is_train" not in df_ipca_lab.columns:
        raise ValueError("After ensure_train_test_flags, IPCA df still has no is_train column.")
    train_mask_ipca = df_ipca_lab["is_train"].astype(bool)
    vol_train = df_ipca_lab.loc[train_mask_ipca, "y_vol_h240_s1"].values
    vol_train = vol_train[~np.isnan(vol_train)]
    if len(vol_train) == 0:
        raise ValueError("No training vol data to compute high-vol threshold.")
    global_vol_threshold = np.quantile(vol_train, 0.7)
    print(f"[INFO] Global high-vol threshold (70%% train quantile): {global_vol_threshold:.6f}")

    # 4. Evaluate variants
    print("\n[INFO] Evaluating IPCA variant...")
    ipca_results = evaluate_variant("IPCA", df_ipca, labels, global_vol_threshold)

    print("\n[INFO] Evaluating RAW variant...")
    raw_results = evaluate_variant("RAW", df_raw, labels, global_vol_threshold)

    # 5. Plots
    print("\n[INFO] Generating comparison plots...")

    plot_auc_bar(ipca_results, raw_results, ipca_results, raw_results)

    df_ipca_full = ipca_results["df_merged"]
    df_raw_full = raw_results["df_merged"]
    plot_roc_comparison(
        df_ipca_full,
        df_raw_full,
        label_col="y_dir_bin",
        prob_col="p_dir",
        high_label=True,
        title="Direction ROC (test): IPCA vs RAW",
        filename="step10_dir_roc_ipca_vs_raw.png",
    )
    plot_roc_comparison(
        df_ipca_full,
        df_raw_full,
        label_col="y_vol_high",
        prob_col="p_vol",
        high_label=True,
        title="High-Vol ROC (test): IPCA vs RAW",
        filename="step10_vol_roc_ipca_vs_raw.png",
    )

    plot_pnl_curves(
        ipca_results["pnl_curve"],
        raw_results["pnl_curve"],
    )

    plot_rolling_metric(
        ipca_results["dir_rolling"],
        raw_results["dir_rolling"],
        col="auc",
        title="Rolling AUC (Direction, test)",
        filename="step10_dir_rolling_auc.png",
    )
    plot_rolling_metric(
        ipca_results["dir_rolling"],
        raw_results["dir_rolling"],
        col="ic",
        title="Rolling Spearman IC (Direction, test)",
        filename="step10_dir_rolling_ic.png",
    )
    plot_rolling_metric(
        ipca_results["vol_rolling"],
        raw_results["vol_rolling"],
        col="auc",
        title="Rolling AUC (Volatility, test)",
        filename="step10_vol_rolling_auc.png",
    )
    plot_rolling_metric(
        ipca_results["vol_rolling"],
        raw_results["vol_rolling"],
        col="ic",
        title="Rolling Spearman IC (Volatility, test)",
        filename="step10_vol_rolling_ic.png",
    )

    # 6. Text report
    report_path = os.path.join(BASE_DIR, REPORT_FILE)
    print(f"\n[INFO] Writing text report to: {report_path}")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("STEP10 Evaluation Report: IPCA vs RAW\n")
        f.write("======================================\n\n")
        f.write(f"Base directory: {BASE_DIR}\n")
        f.write(f"Global high-vol threshold (train 70% quantile of y_vol_h240_s1): {global_vol_threshold:.6f}\n\n")

        def write_block(title: str, res_ipca: Dict[str, Any], res_raw: Dict[str, Any], key_prefix: str):
            f.write(f"{title}\n")
            f.write("-" * len(title) + "\n")
            for split in ["train", "test"]:
                key = f"{key_prefix}_{split}"
                mi = res_ipca[key]
                mr = res_raw[key]
                f.write(
                    f"  [{split.upper()}]\n"
                    f"    IPCA: AUC={mi['auc']:.4f}, Brier={mi['brier']:.4f}, LogLoss={mi['logloss']:.4f}, "
                    f"Acc={mi['acc']:.4f}, Prec={mi['prec']:.4f}, Rec={mi['rec']:.4f}, "
                    f"IC_spearman={mi['ic_spearman']:.4f}, N={mi['n_samples']}\n"
                )
                f.write(
                    f"    RAW : AUC={mr['auc']:.4f}, Brier={mr['brier']:.4f}, LogLoss={mr['logloss']:.4f}, "
                    f"Acc={mr['acc']:.4f}, Prec={mr['prec']:.4f}, Rec={mr['rec']:.4f}, "
                    f"IC_spearman={mr['ic_spearman']:.4f}, N={mr['n_samples']}\n"
                )
            f.write("\n")

        write_block("Directional Model (p_dir)", ipca_results, raw_results, "dir")
        write_block("Volatility Model (p_vol)", ipca_results, raw_results, "vol")

        pnl_ipca = ipca_results["pnl_test"]
        pnl_raw = raw_results["pnl_test"]
        f.write("Strategy PnL on TEST (final_signal * y_dir_h240_s1)\n")
        f.write("--------------------------------------------------\n")
        f.write(
            f"  IPCA: mean_ret={pnl_ipca['mean_ret']:.6e}, std_ret={pnl_ipca['std_ret']:.6e}, "
            f"sharpe={pnl_ipca['sharpe']:.4f}, hit_ratio={pnl_ipca['hit_ratio']:.4f}, "
            f"num_trades={pnl_ipca['num_trades']}\n"
        )
        f.write(
            f"  RAW : mean_ret={pnl_raw['mean_ret']:.6e}, std_ret={pnl_raw['std_ret']:.6e}, "
            f"sharpe={pnl_raw['sharpe']:.4f}, hit_ratio={pnl_raw['hit_ratio']:.4f}, "
            f"num_trades={pnl_raw['num_trades']}\n\n"
        )

        # Top-k & quantile summary (Direction)
        f.write("Directional Top-k accuracy (TEST, by p_dir ranking)\n")
        f.write("---------------------------------------------------\n")
        dt_ipca = ipca_results["dir_topk"]
        dt_raw = raw_results["dir_topk"]
        f.write(
            "  IPCA: Top10%  acc={:.4f}, mean_ret={:.6e}, N={}\n".format(
                dt_ipca["top10_acc"], dt_ipca["top10_mean_cont"], dt_ipca["top10_n"]
            )
        )
        f.write(
            "        Top30%  acc={:.4f}, mean_ret={:.6e}, N={}\n".format(
                dt_ipca["top30_acc"], dt_ipca["top30_mean_cont"], dt_ipca["top30_n"]
            )
        )
        f.write(
            "  RAW : Top10%  acc={:.4f}, mean_ret={:.6e}, N={}\n".format(
                dt_raw["top10_acc"], dt_raw["top10_mean_cont"], dt_raw["top10_n"]
            )
        )
        f.write(
            "        Top30%  acc={:.4f}, mean_ret={:.6e}, N={}\n\n".format(
                dt_raw["top30_acc"], dt_raw["top30_mean_cont"], dt_raw["top30_n"]
            )
        )

        f.write("Directional quantile buckets (TEST, p_dir, top 30%)\n")
        f.write("--------------------------------------------------\n")
        f.write("  Columns: decile, count, mean_prob, mean_label_bin, mean_label_cont\n")

        dq_ipca = ipca_results["dir_quantiles"]
        dq_raw = raw_results["dir_quantiles"]

        if not dq_ipca.empty:
            max_dec_ipca = dq_ipca["decile"].max()
            f.write("  IPCA (decile >= {}):\n".format(max_dec_ipca - 2))
            for _, row in dq_ipca[dq_ipca["decile"] >= max_dec_ipca - 2].iterrows():
                f.write(
                    "    decile={:.0f}, count={}, mean_prob={:.4f}, mean_y_bin={:.4f}, mean_y_cont={:.6e}\n".format(
                        row["decile"], int(row["count"]),
                        row["mean_prob"], row["mean_label_bin"], row["mean_label_cont"]
                    )
                )
        else:
            f.write("  IPCA: (no quantile stats)\n")
        f.write("\n")

        if not dq_raw.empty:
            max_dec_raw = dq_raw["decile"].max()
            f.write("  RAW (decile >= {}):\n".format(max_dec_raw - 2))
            for _, row in dq_raw[dq_raw["decile"] >= max_dec_raw - 2].iterrows():
                f.write(
                    "    decile={:.0f}, count={}, mean_prob={:.4f}, mean_y_bin={:.4f}, mean_y_cont={:.6e}\n".format(
                        row["decile"], int(row["count"]),
                        row["mean_prob"], row["mean_label_bin"], row["mean_label_cont"]
                    )
                )
        else:
            f.write("  RAW: (no quantile stats)\n")
        f.write("\n")

        # Vol quantile summary（简略）
        f.write("Volatility quantile buckets (TEST, p_vol, top 30%)\n")
        f.write("--------------------------------------------------\n")
        vq_ipca = ipca_results["vol_quantiles"]
        vq_raw = raw_results["vol_quantiles"]

        if not vq_ipca.empty:
            max_dec_ipca = vq_ipca["decile"].max()
            f.write("  IPCA (decile >= {}):\n".format(max_dec_ipca - 2))
            for _, row in vq_ipca[vq_ipca["decile"] >= max_dec_ipca - 2].iterrows():
                f.write(
                    "    decile={:.0f}, count={}, mean_prob={:.4f}, mean_y_high={:.4f}, mean_vol={:.6e}\n".format(
                        row["decile"], int(row["count"]),
                        row["mean_prob"], row["mean_label_bin"], row["mean_label_cont"]
                    )
                )
        else:
            f.write("  IPCA: (no quantile stats)\n")
        f.write("\n")

        if not vq_raw.empty:
            max_dec_raw = vq_raw["decile"].max()
            f.write("  RAW (decile >= {}):\n".format(max_dec_raw - 2))
            for _, row in vq_raw[vq_raw["decile"] >= max_dec_raw - 2].iterrows():
                f.write(
                    "    decile={:.0f}, count={}, mean_prob={:.4f}, mean_y_high={:.4f}, mean_vol={:.6e}\n".format(
                        row["decile"], int(row["count"]),
                        row["mean_prob"], row["mean_label_bin"], row["mean_label_cont"]
                    )
                )
        else:
            f.write("  RAW: (no quantile stats)\n")
        f.write("\n")

        # Rolling summary
        def write_rolling_summary(block_name: str, roll_ipca: pd.DataFrame, roll_raw: pd.DataFrame):
            f.write(f"{block_name}\n")
            f.write("-" * len(block_name) + "\n")
            if roll_ipca.empty or roll_raw.empty:
                f.write("  (rolling data not available)\n\n")
                return

            def summarize(df: pd.DataFrame, col: str) -> Tuple[float, float, float, float]:
                return (
                    float(df[col].mean()),
                    float(df[col].std()),
                    float(df[col].min()),
                    float(df[col].max()),
                )

            auc_i = summarize(roll_ipca, "auc")
            ic_i = summarize(roll_ipca, "ic")
            auc_r = summarize(roll_raw, "auc")
            ic_r = summarize(roll_raw, "ic")

            f.write(
                "  IPCA AUC: mean={:.4f}, std={:.4f}, min={:.4f}, max={:.4f}\n".format(
                    auc_i[0], auc_i[1], auc_i[2], auc_i[3]
                )
            )
            f.write(
                "  IPCA IC : mean={:.4f}, std={:.4f}, min={:.4f}, max={:.4f}\n".format(
                    ic_i[0], ic_i[1], ic_i[2], ic_i[3]
                )
            )
            f.write(
                "  RAW  AUC: mean={:.4f}, std={:.4f}, min={:.4f}, max={:.4f}\n".format(
                    auc_r[0], auc_r[1], auc_r[2], auc_r[3]
                )
            )
            f.write(
                "  RAW  IC : mean={:.4f}, std={:.4f}, min={:.4f}, max={:.4f}\n\n".format(
                    ic_r[0], ic_r[1], ic_r[2], ic_r[3]
                )
            )

        write_rolling_summary(
            "Rolling AUC / IC (Direction, TEST)",
            ipca_results["dir_rolling"],
            raw_results["dir_rolling"],
        )
        write_rolling_summary(
            "Rolling AUC / IC (Volatility, TEST)",
            ipca_results["vol_rolling"],
            raw_results["vol_rolling"],
        )

    print("[OK] Text report written.")
    print("[SUCCESS] Step10 evaluation completed.")


if __name__ == "__main__":
    main()