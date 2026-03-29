#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step0_signature_plot.py
- 读取 1m 现货 K 线 (BTC_USDT_1m.csv)
- 生成两张签名图：
    1) Variance Signature Plot: VPS(h) = Var(r_h) / h （按分钟归一）
    2) Return Signature Plot:   日度折外 AUC@h、Spearman IC@h、Sign Corr@h
- 落地汇总 CSV: step0_h_scan_summary.csv
- 全程避免未来数据泄露（评估使用 t 时刻可见量；AUC/IC 按自然日聚合）
"""
import os
import math
import argparse
import warnings
from typing import Iterable, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------- 配置区 ---------------------
DATA_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone/Dataset"
OUT_DIR  = "/Users/liuqinyu/Desktop/crypto/Capstone"
DEFAULT_FILE = "BTC_USDT_1m.csv"

# 候选 h（分钟）
H_GRID = [1, 2, 5, 10, 15, 30, 60, 120, 240, 360, 720, 1440]

# RSP 的基准动量窗口 k（分钟）
K_MOM = 5  # s_t = r^{(k)}_t
# ------------------------------------------------

warnings.filterwarnings("ignore", category=RuntimeWarning)

def _parse_timecol(s: pd.Series) -> pd.DatetimeIndex:
    """将 open_time 转为 UTC DatetimeIndex，兼容毫秒/秒/ISO。"""
    if np.issubdtype(s.dtype, np.number):
        mx = s.dropna().astype(float).max()
        # 13~17 位视作毫秒
        unit = "ms" if mx > 1e12 else "s"
        return pd.to_datetime(s, unit=unit, utc=True)
    else:
        return pd.to_datetime(s, utc=True)

def _robust_auc(y: np.ndarray, score: np.ndarray) -> Optional[float]:
    """无依赖版 AUC (Mann-Whitney U)，全 0 或全 1 返回 NaN。"""
    y = y.astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    # 排序并计算秩
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1, dtype=float)
    # 处理分数相同 -> 平均秩
    # 找到相同分段
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    cumsum = np.cumsum(counts)
    starts = np.concatenate(([0], cumsum[:-1]))
    avg_rank = (starts + cumsum + 1) / 2.0
    ranks = avg_rank[inv]
    # 计算正例秩和
    R1 = ranks[y == 1].sum()
    m = y.sum()
    n = len(y) - m
    auc = (R1 - m * (m + 1) / 2.0) / (m * n)
    return float(auc)

def _spearman_ic(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """无依赖 Spearman（秩相关），返回 NaN 当样本太少或方差为 0。"""
    if len(x) < 3:
        return np.nan
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()
    if np.std(xr) == 0 or np.std(yr) == 0:
        return np.nan
    return float(np.corrcoef(xr, yr)[0,1])

def _corr_safe(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """皮尔逊相关，若方差为 0 返回 NaN。"""
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0,1])

def prepare_series(fp: str) -> pd.DataFrame:
    """读取 CSV 并返回含 logC 与 1m log return 的 DataFrame（UTC 索引）"""
    usecols = None
    df = pd.read_csv(os.path.join(DATA_DIR, fp), usecols=usecols)
    # 列名兼容
    time_col_candidates = [c for c in df.columns if c.lower() in ("open_time","timestamp","time","date")]
    assert len(time_col_candidates) > 0, "未找到 open_time/timestamp 列"
    tcol = time_col_candidates[0]
    df["dt"] = _parse_timecol(df[tcol])
    df = df.sort_values("dt").drop_duplicates("dt")
    df = df.set_index("dt")
    price_col = None
    for c in ["close","Close","c","CLOSE"]:
        if c in df.columns:
            price_col = c
            break
    assert price_col is not None, "未找到收盘价列（close）"
    close = df[price_col].astype(float).replace([np.inf,-np.inf], np.nan).dropna()
    logC = np.log(close)
    r1 = logC.diff()
    out = pd.DataFrame({"logC": logC, "r1": r1})
    out = out.dropna()
    return out

def future_return(logC: pd.Series, h: int) -> pd.Series:
    """r_h(t) = logC(t+h) - logC(t)（基于 1m 索引的步进）"""
    return logC.shift(-h) - logC

def run_vsp(df: pd.DataFrame, hs: Iterable[int]) -> pd.DataFrame:
    """Variance Signature: VPS(h) = Var(r_h) / h（每分钟标准化）"""
    res = []
    for h in hs:
        r_h = future_return(df["logC"], h).dropna()
        v = float(np.var(r_h.values, ddof=1))
        res.append({"h": h, "var_rh": v, "vsp_per_min": v / h})
    return pd.DataFrame(res)

def run_rsp_daily(df: pd.DataFrame, hs: Iterable[int], k_mom: int) -> pd.DataFrame:
    """
    Return Signature（日度折外度量）:
      - s_t = r_k(t) 作为打分
      - AUC@h: s_t vs 1{r_h>0}
      - IC@h:  Spearman(s_t, r_h)
      - Corr_sign@h: corr(sign s_t, sign r_h)
    """
    # 打分序列（当下可见）：r_k = logC - logC.shift(k)
    s = df["logC"] - df["logC"].shift(k_mom)
    out_rows = []
    # 自然日（UTC）分组
    daily_grp = df.index.tz_convert("UTC").floor("D")
    for h in hs:
        r_h = future_return(df["logC"], h)
        y_bin = (r_h > 0).astype(int)
        tmp = pd.DataFrame({
            "s": s,
            "r_h": r_h,
            "y": y_bin,
            "d": daily_grp
        }).dropna()

        # 按日计算三项指标
        day_stats = []
        for d, g in tmp.groupby("d"):
            if len(g) < 50:
                continue
            auc = _robust_auc(g["y"].values, g["s"].values)
            ic  = _spearman_ic(g["s"].values, g["r_h"].values)
            # Corr_sign：使用 sign(r_k) 与 sign(r_h)
            sg = np.sign(g["s"].values)
            tg = np.sign(g["r_h"].values)
            cs  = _corr_safe(sg, tg)
            day_stats.append((auc, ic, cs))

        if len(day_stats) == 0:
            out_rows.append({
                "h": h, "auc_daily_median": np.nan, "auc_pos_share": np.nan,
                "ic_daily_median": np.nan, "ic_pos_share": np.nan,
                "signcorr_daily_median": np.nan, "signcorr_pos_share": np.nan,
                "n_days": 0
            })
            continue

        day_arr = np.array(day_stats, dtype=float)
        auc_med = np.nanmedian(day_arr[:,0])
        ic_med  = np.nanmedian(day_arr[:,1])
        cs_med  = np.nanmedian(day_arr[:,2])

        # “同号/为正”占比
        auc_pos = float(np.nanmean(day_arr[:,0] > 0.5))
        ic_pos  = float(np.nanmean(day_arr[:,1] > 0.0))
        cs_pos  = float(np.nanmean(day_arr[:,2] > 0.0))

        out_rows.append({
            "h": h,
            "auc_daily_median": auc_med, "auc_pos_share": auc_pos,
            "ic_daily_median": ic_med,   "ic_pos_share": ic_pos,
            "signcorr_daily_median": cs_med, "signcorr_pos_share": cs_pos,
            "n_days": int(day_arr.shape[0])
        })
    return pd.DataFrame(out_rows)

def plot_vsp(df_vsp: pd.DataFrame, save_path: str):
    plt.figure(figsize=(8,5))
    plt.plot(df_vsp["h"], df_vsp["vsp_per_min"], marker="o")
    plt.xlabel("h (minutes)")
    plt.ylabel("VPS(h) = Var(r_h)/h (per minute)")
    plt.title("Variance Signature Plot (per minute)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_rsp(df_rsp: pd.DataFrame, save_path: str):
    plt.figure(figsize=(9,6))
    # 为可读性：AUC-0.5 居中到 0 轴；IC、SignCorr 原值
    x = df_rsp["h"].values
    auc_centered = df_rsp["auc_daily_median"].values - 0.5
    ic_vals  = df_rsp["ic_daily_median"].values
    cs_vals  = df_rsp["signcorr_daily_median"].values

    plt.plot(x, auc_centered, marker="o", label="AUC@h (daily median) - 0.5")
    plt.plot(x, ic_vals,      marker="s", label="Spearman IC@h (daily median)")
    plt.plot(x, cs_vals,      marker="^", label="Sign Corr@h (daily median)")

    plt.axhline(0.0, color="black", linewidth=1)
    plt.xlabel("h (minutes)")
    plt.ylabel("Score")
    plt.title(f"Return Signature Plot (k={K_MOM}m baseline)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=DEFAULT_FILE, type=str,
                        help="输入现货 1m CSV 文件名（位于 DATA_DIR）")
    parser.add_argument("--outdir", default=OUT_DIR, type=str,
                        help="输出目录")
    parser.add_argument("--k_mom", default=K_MOM, type=int,
                        help="RSP 中基准动量窗口（分钟），默认 5")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = prepare_series(args.file)

    # 1) VSP
    vsp = run_vsp(df, H_GRID)
    vsp_csv = os.path.join(args.outdir, "step0_vsp.csv")
    vsp.to_csv(vsp_csv, index=False)
    plot_vsp(vsp, os.path.join(args.outdir, "step0_vsp.png"))

    # 2) RSP（日度）
    rsp = run_rsp_daily(df, H_GRID, args.k_mom)
    rsp_csv = os.path.join(args.outdir, "step0_rsp_daily.csv")
    rsp.to_csv(rsp_csv, index=False)
    plot_rsp(rsp, os.path.join(args.outdir, "step0_rsp.png"))

    # 3) 合并汇总（方便浏览）
    summary = vsp.merge(rsp, on="h", how="outer").sort_values("h")
    summary.to_csv(os.path.join(args.outdir, "step0_h_scan_summary.csv"), index=False)

    print(f"[OK] VSP/RSP 已输出：\n- {vsp_csv}\n- {rsp_csv}\n- {os.path.join(args.outdir,'step0_h_scan_summary.csv')}\n"
          f"并生成图像：step0_vsp.png, step0_rsp.png")

if __name__ == "__main__":
    main()