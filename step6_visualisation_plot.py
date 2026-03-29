#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step6_visualisation_plot.py
- Analyze signal performance across different horizons
- Generate four types of visualizations:
    * step6_dir_auc.png:        directional AUC (box + heatmap)
    * step6_dir_ic.png:         directional IC (box + heatmap)
    * step6_dir_topbottom.png:  directional Top-Bottom (box + heatmap)
    * step6_vol_ic.png:         volatility IC (box + heatmap)

设计要点（和 step5 对齐）：
- 对于“方向图”（step6_dir_*.png）：
    * 使用 step5 的 dual + dir_only 因子，但只取 *_dir 列。
    * 对 dual_neg / dir_only_neg 组的 *_dir 因子统一乘 -1，
      让它们在图里表示的是“按我们定义买入方向后的正向 IC / TopBottom”。

- 对于“波动图”（step6_vol_ic.png）：
    * 使用 step5 的 dual + vol_only 因子，但只取 *_vol 列。
    * 对 dual_neg 组的 *_vol 因子统一乘 -1，让 Vol_IC 也在图里统一为“正向预测波动”的口径。

- 不再抽样，完全使用 step5 那样的全样本方式：
    * 对每个因子单独与 labels 做拼接，按 Spearman IC 直接在完整样本上计算。
"""
import os
import warnings
from typing import Dict, Tuple, Optional, Iterable, List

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

# Horizon configuration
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


def load_factor_data(data_files: Iterable[str]) -> Dict[str, pd.DataFrame]:
    """
    根据给定的 parquet 文件列表加载因子数据。
    key 为 group 名（dual_pos / dual_neg / dir_only_pos / dir_only_neg / vol_only 等）。
    """
    factor_data: Dict[str, pd.DataFrame] = {}
    print("Loading factor data...")
    for file in data_files:
        name = file.replace("step5_data_", "").replace(".parquet", "")
        path = os.path.join(BASE_DIR, file)
        df = pd.read_parquet(path)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.set_index("datetime")
        factor_data[name] = df
        print(f"  {name}: {df.shape}")
    return factor_data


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

    注意：此处的 factor_series 已经是“统一方向之后”的因子
          （neg 组在调用前已乘以 -1）。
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

        # Calculate metrics（统一方向之后的因子）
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
def calculate_all_metrics(
    labels: pd.DataFrame,
    factor_data: Dict[str, pd.DataFrame],
    include_metrics: Iterable[str],
    neg_groups: Iterable[str],
    suffix: Optional[str],
) -> pd.DataFrame:
    """
    Calculate metrics for all factors.

    参数：
      - labels:    完整标签 DataFrame
      - factor_data: {group_name: df}，df.index 为 datetime
      - include_metrics: 需要输出的 metric_type 列表（如 ["auc","ic","topbottom"] 或 ["vol_ic"]）
      - neg_groups: 需要翻转符号的 group 名（如 {"dual_neg","dir_only_neg"} 或 {"dual_neg"}）
      - suffix: 只选择以该后缀结尾的列（"_dir" 或 "_vol"）；None 表示全列。
    """
    all_results: List[Dict] = []
    neg_groups = set(neg_groups)

    for data_type, df in factor_data.items():
        print(f"Processing group: {data_type}...")
        # 选择需要的列
        factor_cols = list(df.columns)
        if suffix is not None:
            factor_cols = [c for c in factor_cols if c.endswith(suffix)]

        if not factor_cols:
            continue

        is_neg_group = data_type in neg_groups

        for factor_name in factor_cols:
            print(f"  Computing metrics for {factor_name} (group={data_type})")

            factor_series_raw = df[factor_name]

            # 统一方向逻辑
            if is_neg_group:
                factor_series = -factor_series_raw
                display_name = f"{factor_name} (neg)"
                effective_sign = -1
            else:
                factor_series = factor_series_raw
                display_name = factor_name
                effective_sign = 1

            metrics = calculate_metrics_for_factor(factor_series, labels)

            # Convert results to long format（只保留需要的 metric_type）
            for metric_type in include_metrics:
                for horizon, value in metrics[metric_type].items():
                    if value is not None and not np.isnan(value):
                        all_results.append(
                            {
                                "factor_name": display_name,
                                "data_type": data_type,
                                "horizon": horizon,
                                "metric_type": metric_type,
                                "value": value,
                                "sign": effective_sign,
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

        # 设定不同 metric 的中心阈值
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
    print("Step 6: Signal Performance Visualization")

    # 1. 读取标签
    labels = load_labels()

    print(f"Available directional horizons: {H_DIR}")
    print(f"Available volatility horizons:  {H_VOL}")
    print(
        f"Direction label columns: {[col for col in labels.columns if 'y_dir' in col]}"
    )
    print(f"Volatility label columns: {[col for col in labels.columns if 'y_vol' in col]}")

    # 2. 方向类图：dual + dir_only，且只取 *_dir
    dir_files = [
        "step5_data_dual_pos.parquet",
        "step5_data_dual_neg.parquet",
        "step5_data_dir_only_pos.parquet",
        "step5_data_dir_only_neg.parquet",
    ]
    factor_data_dir = load_factor_data(dir_files)

    print("\nCalculating directional metrics (dual + dir_only, *_dir)...")
    results_dir = calculate_all_metrics(
        labels=labels,
        factor_data=factor_data_dir,
        include_metrics=["auc", "ic", "topbottom"],
        neg_groups={"dual_neg", "dir_only_neg"},
        suffix="_dir",
    )
    print(f"Directional metric rows: {len(results_dir)}")

    if len(results_dir) > 0:
        print("Directional metrics by type:")
        print(results_dir.groupby("metric_type").size())

        # Directional AUC
        create_visualization(
            results_dir,
            "auc",
            os.path.join(BASE_DIR, "step6_dir_auc.png"),
            "Directional AUC Performance",
        )

        # Directional IC
        create_visualization(
            results_dir,
            "ic",
            os.path.join(BASE_DIR, "step6_dir_ic.png"),
            "Directional IC Performance",
        )

        # Directional Top-Bottom
        create_visualization(
            results_dir,
            "topbottom",
            os.path.join(BASE_DIR, "step6_dir_topbottom.png"),
            "Directional Top-Bottom Performance",
        )

    else:
        print("No directional metrics calculated.")

    # 3. 波动类图：dual + vol_only，且只取 *_vol
    vol_files = [
        "step5_data_dual_pos.parquet",
        "step5_data_dual_neg.parquet",
        "step5_data_vol_only.parquet",
    ]
    factor_data_vol = load_factor_data(vol_files)

    print("\nCalculating volatility metrics (dual + vol_only, *_vol)...")
    results_vol = calculate_all_metrics(
        labels=labels,
        factor_data=factor_data_vol,
        include_metrics=["vol_ic"],
        neg_groups={"dual_neg"},   # dual_neg 里的 *_vol 是 vol_neg，需要翻号
        suffix="_vol",
    )
    print(f"Volatility metric rows: {len(results_vol)}")

    if len(results_vol) > 0:
        print("Volatility metrics by type:")
        print(results_vol.groupby("metric_type").size())

        # Volatility IC
        create_visualization(
            results_vol,
            "vol_ic",
            os.path.join(BASE_DIR, "step6_vol_ic.png"),
            "Volatility IC Performance",
        )

        print("\n[OK] All visualizations generated successfully!")
        print("Generated files:")
        print("- step6_dir_auc.png")
        print("- step6_dir_ic.png")
        print("- step6_dir_topbottom.png")
        print("- step6_vol_ic.png")
    else:
        print("No volatility metrics calculated.")


if __name__ == "__main__":
    main()