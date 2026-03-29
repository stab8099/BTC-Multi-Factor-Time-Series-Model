#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step0_ret_dist_qq_h240m.py

用途
----
从 1 分钟 BTC_USDT K 线数据构造 240 分钟 (4 小时) 对数收益:
    r_t^h = ln(M_{t+h}) − ln(M_t)

其中 M_t 用收盘价 close 近似。
然后：
1. 使用 Freedman–Diaconis 规则确定直方图的 bin 数；
2. 将横轴视野裁剪在样本 0.5%–99.5% 分位之间以稳定尾部展示；
3. 绘制收益分布 + KDE 曲线，以及相对于正态分布的 QQ-plot，
   并给出 QQ-plot 的相关系数 R。

输入
----
/Users/liuqinyu/Desktop/crypto/Capstone/Dataset/BTC_USDT_1m.csv

输出
----
在脚本所在目录生成:
    step0_ret_dist_qq_h240m.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


# --------------------------- 配置区域 -----------------------------------------

# 原始 1 分钟数据路径
CSV_PATH = "/Users/liuqinyu/Desktop/crypto/Capstone/Dataset/BTC_USDT_1m.csv"

# 预测步长（单位：分钟，对应行数）
H_MINUTES = 240   # 4 小时

# 直方图横轴裁剪分位数
X_CLIP_QUANTILES = (0.005, 0.995)


# ------------------------ 工具函数：FD 规则 -----------------------------------

def freedman_diaconis_bins(x: np.ndarray,
                           clip_quantiles=(0.005, 0.995),
                           min_bins: int = 20,
                           max_bins: int = 400):
    """
    使用 Freedman–Diaconis 规则计算合适的直方图 bin 数。

    参数
    ----
    x : np.ndarray
        一维数据，已去除 NaN。
    clip_quantiles : tuple
        用于确定横轴显示范围 (q_low, q_high) 的分位数。
    min_bins / max_bins : int
        对 bin 数做一个安全的上下界。

    返回
    ----
    bins : int
        建议的 bin 数。
    x_lim : tuple
        (x_min, x_max)，这里取裁剪后的 0.5%–99.5% 分位区间。
    """
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("freedman_diaconis_bins: 输入数组为空。")

    # 按要求裁掉极端尾部，只用于确定横轴范围和 bins
    q_low, q_high = np.quantile(x, clip_quantiles)
    x_clip = x[(x >= q_low) & (x <= q_high)]

    if x_clip.size == 0:
        # 极端情况：所有点都在裁剪区间外，退回到未裁剪数据
        x_clip = x.copy()
        q_low, q_high = float(x_clip.min()), float(x_clip.max())

    q1, q3 = np.percentile(x_clip, [25, 75])
    iqr = q3 - q1

    data_range = float(x_clip.max() - x_clip.min())
    n = x_clip.size

    if iqr <= 0 or data_range <= 0 or n <= 1:
        # 退化情况，给一个默认值
        bins = min_bins
    else:
        bin_width = 2 * iqr / (n ** (1.0 / 3.0))
        if bin_width <= 0:
            bins = min_bins
        else:
            bins = int(np.ceil(data_range / bin_width))
            bins = max(min_bins, min(bins, max_bins))

    return bins, (float(q_low), float(q_high))


# ------------------------ 主流程 ---------------------------------------------

def main():
    # 1. 读取数据
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"找不到数据文件: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    # 尝试寻找收盘价列名，默认 'close'
    close_col_candidates = ["close", "Close", "CLOSE"]
    close_col = None
    for c in close_col_candidates:
        if c in df.columns:
            close_col = c
            break
    if close_col is None:
        raise KeyError(f"在 {CSV_PATH} 中找不到收盘价列: {close_col_candidates}")

    price = df[close_col].astype(float)

    # 2. 构造 h 步对数收益: r_t^h = ln(M_{t+h}) − ln(M_t)
    log_price = np.log(price.replace(0, np.nan))
    returns = log_price.shift(-H_MINUTES) - log_price
    returns = returns.dropna().to_numpy()
    returns = returns[np.isfinite(returns)]

    if returns.size == 0:
        raise RuntimeError("构造出来的收益序列为空，请检查数据或 H_MINUTES 设置。")

    # 3. 使用 FD 规则确定 bin 数，并得到横轴范围
    bins, (x_min, x_max) = freedman_diaconis_bins(
        returns,
        clip_quantiles=X_CLIP_QUANTILES
    )
    print(f"[INFO] 使用 Freedman–Diaconis 规则得到 bins = {bins}")
    print(f"[INFO] x 轴显示范围约为 [{x_min:.2e}, {x_max:.2e}]")

    # 4. 准备 QQ-plot 所需数据 (与标准正态分布对比)
    (osm, osr), (slope, intercept, r) = stats.probplot(
        returns,
        dist="norm",
        fit=True
    )

    # 5. 绘图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ---------------- 左图：收益分布 + KDE ----------------
    ax_hist = axes[0]

    # 直方图（仅在裁剪区间内计数，更稳定展示尾部）
    ax_hist.hist(
        returns,
        bins=bins,
        range=(x_min, x_max),
        density=True,
        alpha=0.7,
        edgecolor="none"
    )

    # KDE 平滑曲线
    kde = stats.gaussian_kde(returns)
    x_grid = np.linspace(x_min, x_max, 400)
    ax_hist.plot(x_grid, kde(x_grid), lw=2)

    ax_hist.set_xlabel("log return")
    ax_hist.set_ylabel("density")
    ax_hist.set_title(f"Return Distribution (h={H_MINUTES}m) | bins={bins} (fd)")
    ax_hist.set_xlim(x_min, x_max)

    # 科学记数法显示 x 轴 (例如 ×10^-4)
    ax_hist.ticklabel_format(axis="x", style="sci", scilimits=(-4, 4))

    # ---------------- 右图：QQ-plot ----------------
    ax_qq = axes[1]
    ax_qq.scatter(osm, osr, s=10, alpha=0.7)

    # 拟合直线
    x_line = np.linspace(osm.min(), osm.max(), 200)
    y_line = slope * x_line + intercept
    ax_qq.plot(x_line, y_line, lw=2)

    ax_qq.set_xlabel("Theoretical Quantiles")
    ax_qq.set_ylabel("Sample Quantiles")
    ax_qq.set_title(f"QQ-plot (h={H_MINUTES}m) vs Normal (R={r:.3f})")

    ax_qq.ticklabel_format(axis="y", style="sci", scilimits=(-4, 4))

    plt.tight_layout()

    # 6. 保存图片
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(script_dir, "step0_ret_dist_qq_h240m.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"[INFO] 图像已保存至: {out_path}")


if __name__ == "__main__":
    main()