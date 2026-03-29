#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step8_baseline_horizon_plot.py

Baseline Horizon Visualization based on Step7 filtered factors
- 使用 step7_dir_only.parquet / step7_vol_only.parquet 中已经“正向化”的因子
- 在不同 horizon 上重新计算指标，并生成 4 张图：
    * step8_dir_auc.png:        directional AUC (箱线图 + 热力图)
    * step8_dir_ic.png:         directional IC (箱线图 + 热力图)
    * step8_dir_topbottom.png:  directional Top-Bottom (箱线图 + 热力图)
    * step8_vol_ic.png:         volatility IC (箱线图 + 热力图)

设计要点：
- 所有因子已经在 step7 中完成“正向化”，这里不再区分 pos/neg，也不再翻号。
- 方向图：使用 step7_dir_only.parquet 中的所有列（通常为 *_dir 或 *_dir(neg)）
- 波动图：使用 step7_vol_only.parquet 中的所有列（通常为 *_vol 或 *_vol(neg)）
"""

import os
import warnings
from typing import Dict, Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # 保留以防之后扩展
from scipy.stats import spearmanr
from matplotlib.colors import TwoSlopeNorm  # 双极标准化

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ================= 配置 =================
BASE_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone"

LABEL_FILE = "step4_label.parquet"
DIR_ONLY_FILE = "step7_dir_only.parquet"
VOL_ONLY_FILE = "step7_vol_only.parquet"

# Horizon configuration（与 step6 保持一致；需要可以自行修改）
H_DIR = [5, 15, 30, 60, 120, 240, 480, 720, 1440]      # Direction label horizons (minutes)
H_VOL = [10, 30, 60, 120, 240, 360, 720, 1440]         # Volatility label horizons (minutes)


# ================= 基本统计函数 =================
def _robust_auc(y: np.ndarray, score: np.ndarray) -> Optional[float]:
    """Robust AUC calculation using Mann-Whitney U, returns NaN for edge cases."""
    y = y.astype(int)
    if y.sum() == 0 or y.sum() == len(y) or len(y) < 10:
        return np.nan

    # Sort and compute ranks
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1, dtype=float)

    # Handle ties -> average ranks
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    cumsum = np.cumsum(counts)
    starts = np.concatenate(([0], cumsum[:-1]))
    avg_rank = (starts + cumsum + 1) / 2.0
    ranks = avg_rank[inv]

    # Calculate sum of ranks for positive class
    R1 = ranks[y == 1].sum()
    m = y.sum()
    n = len(y) - m
    auc = (R1 - m * (m + 1) / 2.0) / (m * n)
    return float(auc)


def _spearman_ic(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Spearman correlation coefficient with error handling."""
    if len(x) < 10:
        return np.nan
    try:
        corr, _ = spearmanr(x, y, nan_policy="omit")
        return float(corr) if not np.isnan(corr) else np.nan
    except Exception:
        return np.nan


def _top_bottom_return(
    factor: np.ndarray,
    returns: np.ndarray,
    top_pct: float = 0.1,
    bottom_pct: float = 0.1,
) -> Optional[float]:
    """Calculate Top-Bottom return difference: top 10% - bottom 10%."""
    if len(factor) < 20:  # Need at least 20 samples
        return np.nan

    # Remove NaN values
    mask = ~(np.isnan(factor) | np.isnan(returns))
    if mask.sum() < 20:
        return np.nan

    factor_clean = factor[mask]
    returns_clean = returns[mask]

    # Calculate quantiles
    n = len(factor_clean)
    top_n = max(1, int(n * top_pct))
    bottom_n = max(1, int(n * bottom_pct))

    # Sort and get top and bottom
    sorted_idx = np.argsort(factor_clean)
    top_returns = returns_clean[sorted_idx[-top_n:]]
    bottom_returns = returns_clean[sorted_idx[:bottom_n]]

    top_mean = np.mean(top_returns)
    bottom_mean = np.mean(bottom_returns)

    return float(top_mean - bottom_mean)


# ================== 数据加载 ==================
def load_labels() -> pd.DataFrame:
    """Load label data with datetime index."""
    print("Loading label data...")
    labels = pd.read_parquet(os.path.join(BASE_DIR, LABEL_FILE))
    labels["datetime"] = pd.to_datetime(labels["datetime"], utc=True)
    labels = labels.set_index("datetime")
    print(f"  labels shape: {labels.shape}")
    return labels


def load_step7_factors(filename: str) -> pd.DataFrame:
    """
    加载 step7 导出的因子文件（dir_only / vol_only），返回以 datetime 为 index 的 DataFrame。
    文件结构：包含 'datetime' 列 + 多个因子列。
    """
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        print(f"[WARN] Factor file not found: {path}")
        return pd.DataFrame()

    df = pd.read_parquet(path)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.set_index("datetime")
    df = df.sort_index()
    print(f"Loaded {filename}: {df.shape}")
    return df


# ================== 单因子多 horizon 统计 ==================
def calculate_metrics_for_factor(
    factor_series: pd.Series,
    labels: pd.DataFrame,
) -> Dict[str, Dict[int, float]]:
    """
    Calculate metrics for a single factor across all horizons.

    Metrics:
      - 'auc'      : directional AUC (y_dir > 0 vs <= 0)
      - 'ic'       : directional IC (Spearman vs y_dir)
      - 'topbottom': top-bottom spread using y_dir
      - 'vol_ic'   : volatility IC (Spearman vs y_vol)

    注意：此处的 factor_series 已经是从 step7 读取的“正向化之后”的因子。
    """
    results: Dict[str, Dict[int, float]] = {
        "auc": {},
        "ic": {},
        "topbottom": {},
        "vol_ic": {},
    }

    # Merge data（按索引对齐）
    merged = pd.concat([factor_series.rename("factor"), labels], axis=1, join="inner")
    merged = merged.dropna(subset=["factor"])

    if len(merged) < 100:
        return results

    # --- Directional metrics (AUC, IC, TopBottom) ---
    for h in H_DIR:
        y_col = f"y_dir_h{h}_s1"
        if y_col not in merged.columns:
            continue

        y_continuous = merged[y_col].values
        y_binary = (y_continuous > 0).astype(int)
        factor_vals = merged["factor"].values

        # Remove NaN
        mask = ~(np.isnan(factor_vals) | np.isnan(y_continuous))
        if mask.sum() < 50:
            continue

        factor_clean = factor_vals[mask]
        y_cont_clean = y_continuous[mask]
        y_bin_clean = y_binary[mask]

        auc_val = _robust_auc(y_bin_clean, factor_clean)
        ic_val = _spearman_ic(factor_clean, y_cont_clean)
        tb_val = _top_bottom_return(factor_clean, y_cont_clean)

        results["auc"][h] = auc_val
        results["ic"][h] = ic_val
        results["topbottom"][h] = tb_val

    # --- Volatility IC metrics ---
    for h in H_VOL:
        y_col = f"y_vol_h{h}_s1"
        if y_col not in merged.columns:
            continue

        y_vol = merged[y_col].values
        factor_vals = merged["factor"].values

        mask = ~(np.isnan(factor_vals) | np.isnan(y_vol))
        if mask.sum() < 50:
            continue

        factor_clean = factor_vals[mask]
        y_vol_clean = y_vol[mask]

        ic_vol_val = _spearman_ic(factor_clean, y_vol_clean)
        results["vol_ic"][h] = ic_vol_val

    return results


# ================== 全因子统计 ==================
def compute_dir_metrics_for_all_factors(
    labels: pd.DataFrame,
    df_dir: pd.DataFrame,
) -> pd.DataFrame:
    """
    对 step7_dir_only.parquet 中的所有因子计算方向相关指标：
      - auc, ic, topbottom
    """
    all_results: List[Dict] = []

    if df_dir.empty:
        return pd.DataFrame(columns=["factor_name", "horizon", "metric_type", "value"])

    for factor_name in df_dir.columns:
        print(f"[DIR] Computing metrics for factor: {factor_name}")
        factor_series = df_dir[factor_name]
        metrics = calculate_metrics_for_factor(factor_series, labels)

        for metric_type in ["auc", "ic", "topbottom"]:
            for horizon, value in metrics[metric_type].items():
                if value is not None and not np.isnan(value):
                    all_results.append(
                        {
                            "factor_name": factor_name,
                            "horizon": horizon,
                            "metric_type": metric_type,
                            "value": value,
                        }
                    )

    return pd.DataFrame(all_results)


def compute_vol_metrics_for_all_factors(
    labels: pd.DataFrame,
    df_vol: pd.DataFrame,
) -> pd.DataFrame:
    """
    对 step7_vol_only.parquet 中的所有因子计算波动相关指标：
      - vol_ic
    """
    all_results: List[Dict] = []

    if df_vol.empty:
        return pd.DataFrame(columns=["factor_name", "horizon", "metric_type", "value"])

    for factor_name in df_vol.columns:
        print(f"[VOL] Computing vol_ic for factor: {factor_name}")
        factor_series = df_vol[factor_name]
        metrics = calculate_metrics_for_factor(factor_series, labels)

        for horizon, value in metrics["vol_ic"].items():
            if value is not None and not np.isnan(value):
                all_results.append(
                    {
                        "factor_name": factor_name,
                        "horizon": horizon,
                        "metric_type": "vol_ic",
                        "value": value,
                    }
                )

    return pd.DataFrame(all_results)


# ================== 画图 ==================
def create_visualization(
    results_df: pd.DataFrame,
    metric_type: str,
    save_path: str,
    title_suffix: str,
):
    """Create box plot + heatmap visualization."""
    metric_data = results_df[results_df["metric_type"] == metric_type].copy()

    if metric_data.empty:
        print(f"No data for {metric_type}")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # ---------- 左图：按 horizon 的分布（箱线图） ----------
    horizon_data = []
    horizon_labels = []

    for h in sorted(metric_data["horizon"].unique()):
        h_values = metric_data[metric_data["horizon"] == h]["value"].values
        if len(h_values) > 0:
            horizon_data.append(h_values)
            horizon_labels.append(f"{h}m")

    if horizon_data:
        bp = ax1.boxplot(horizon_data, labels=horizon_labels, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("lightblue")
            patch.set_alpha(0.7)

    ax1.set_xlabel("Horizon (minutes)", fontsize=9)
    ax1.set_ylabel(f"{metric_type.upper()} Value", fontsize=9)
    ax1.set_title(f"{metric_type.upper()} Distribution by Horizon", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis="x", rotation=45, labelsize=8)
    ax1.tick_params(axis="y", labelsize=8)

    # ---------- 右图：因子 × horizon 热力图 ----------
    pivot_data = metric_data.pivot_table(
        index="factor_name", columns="horizon", values="value", aggfunc="mean"
    )

    if not pivot_data.empty:
        values = pivot_data.values
        vmin = np.nanmin(values)
        vmax = np.nanmax(values)

        # 为不同 metric 设置 “中点” 强调
        center = None
        if metric_type == "auc":
            center = 0.5
        elif metric_type in ("ic", "vol_ic"):
            center = 0.015
        elif metric_type == "topbottom":
            center = 0.0

        norm = None
        cmap = "RdBu_r"  # 发散色图，更突出中心点

        if center is not None and vmin < center < vmax:
            max_delta = max(center - vmin, vmax - center)
            vmin = center - max_delta
            vmax = center + max_delta
            norm = TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax)

        im = ax2.imshow(values, aspect="auto", cmap=cmap, norm=norm)
        ax2.set_xticks(range(len(pivot_data.columns)))
        ax2.set_xticklabels([f"{h}m" for h in pivot_data.columns], fontsize=8)
        ax2.set_yticks(range(len(pivot_data.index)))
        ax2.set_yticklabels(pivot_data.index, fontsize=6)
        ax2.set_xlabel("Horizon (minutes)", fontsize=9)
        ax2.set_ylabel("Factor Name", fontsize=9)
        ax2.set_title(f"{metric_type.upper()} Heatmap: Factor vs Horizon", fontsize=10)

        cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        cbar.set_label(f"{metric_type.upper()}", fontsize=9)
        cbar.ax.tick_params(labelsize=8)

    plt.suptitle(f"Signal Performance Analysis: {title_suffix}", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ================== 主流程 ==================
def main():
    """Main function."""
    print("Step 8: Baseline Horizon Plot from Step7 Filtered Factors")

    # 1. 读取标签
    labels = load_labels()

    print(f"Available directional horizons: {H_DIR}")
    print(f"Available volatility horizons:  {H_VOL}")
    print(
        f"Direction label columns: {[col for col in labels.columns if 'y_dir' in col]}"
    )
    print(f"Volatility label columns: {[col for col in labels.columns if 'y_vol' in col]}")

    # 2. 读取 step7_dir_only / step7_vol_only
    df_dir = load_step7_factors(DIR_ONLY_FILE)
    df_vol = load_step7_factors(VOL_ONLY_FILE)

    # 3. 方向因子可视化
    if not df_dir.empty:
        print("\nCalculating directional metrics from step7_dir_only...")
        results_dir = compute_dir_metrics_for_all_factors(labels, df_dir)
        print(f"Directional metric rows: {len(results_dir)}")

        if not results_dir.empty:
            print("Directional metrics by type:")
            print(results_dir.groupby("metric_type").size())

            # Directional AUC
            create_visualization(
                results_dir,
                "auc",
                os.path.join(BASE_DIR, "step8_dir_auc.png"),
                "Directional AUC (Step7 Dir Only)",
            )

            # Directional IC
            create_visualization(
                results_dir,
                "ic",
                os.path.join(BASE_DIR, "step8_dir_ic.png"),
                "Directional IC (Step7 Dir Only)",
            )

            # Directional Top-Bottom
            create_visualization(
                results_dir,
                "topbottom",
                os.path.join(BASE_DIR, "step8_dir_topbottom.png"),
                "Directional Top-Bottom (Step7 Dir Only)",
            )
        else:
            print("No directional metrics calculated from step7_dir_only.")
    else:
        print("[WARN] step7_dir_only.parquet is empty or not found, skip directional plots.")

    # 4. 波动因子可视化
    if not df_vol.empty:
        print("\nCalculating volatility metrics from step7_vol_only...")
        results_vol = compute_vol_metrics_for_all_factors(labels, df_vol)
        print(f"Volatility metric rows: {len(results_vol)}")

        if not results_vol.empty:
            print("Volatility metrics by type:")
            print(results_vol.groupby("metric_type").size())

            # Volatility IC
            create_visualization(
                results_vol,
                "vol_ic",
                os.path.join(BASE_DIR, "step8_vol_ic.png"),
                "Volatility IC (Step7 Vol Only)",
            )

            print("\n[OK] All Step8 visualizations generated successfully!")
            print("Generated files:")
            print("- step8_dir_auc.png")
            print("- step8_dir_ic.png")
            print("- step8_dir_topbottom.png")
            print("- step8_vol_ic.png")
        else:
            print("No volatility metrics calculated from step7_vol_only.")
    else:
        print("[WARN] step7_vol_only.parquet is empty or not found, skip volatility plots.")


if __name__ == "__main__":
    main()