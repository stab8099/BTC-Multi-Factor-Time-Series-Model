#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step0_return_acf.py
- 读取 1m 现货 K 线 (BTC_USDT_1m.csv)
- 计算在给定滞后集合 H 上的自相关：
    1) ACF_ret(h):   corr(r_1m(t), r_1m(t+h))
    2) ACF_sign(h):  corr(sign r_1m(t), sign r_1m(t+h))
    3) ACF_abs(h):   corr(|r_1m(t)|, |r_1m(t+h)|)
- 输出 CSV:  step0_return_acf.csv
- 输出图:   step0_return_acf.png
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------- 配置区 ---------------------
DATA_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone/Dataset"
OUT_DIR  = "/Users/liuqinyu/Desktop/crypto/Capstone"
DEFAULT_FILE = "BTC_USDT_1m.csv"
H_GRID = [1, 2, 5, 10, 15, 30, 60, 120, 240, 360, 720, 1440]
# ------------------------------------------------

def _parse_timecol(s: pd.Series) -> pd.DatetimeIndex:
    if np.issubdtype(s.dtype, np.number):
        mx = s.dropna().astype(float).max()
        unit = "ms" if mx > 1e12 else "s"
        return pd.to_datetime(s, unit=unit, utc=True)
    else:
        return pd.to_datetime(s, utc=True)

def prepare_returns(fp: str) -> pd.Series:
    df = pd.read_csv(os.path.join(DATA_DIR, fp))
    # 寻找时间列/收盘价列
    tcol = None
    for c in df.columns:
        if c.lower() in ("open_time","timestamp","time","date"):
            tcol = c; break
    assert tcol is not None, "未找到 open_time/timestamp 列"
    df["dt"] = _parse_timecol(df[tcol])
    df = df.sort_values("dt").drop_duplicates("dt").set_index("dt")
    price_col = None
    for c in ["close","Close","c","CLOSE"]:
        if c in df.columns:
            price_col = c
            break
    assert price_col is not None, "未找到收盘价列（close）"
    close = df[price_col].astype(float).replace([np.inf,-np.inf], np.nan).dropna()
    r1 = np.log(close).diff().dropna()
    return r1

def autocorr_at_lag(x: np.ndarray, lag: int) -> float:
    """皮尔逊自相关（滞后 lag），不足返回 NaN。"""
    if lag <= 0 or lag >= len(x):
        return np.nan
    a = x[:-lag]
    b = x[lag:]
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0,1])

def run_acf(r1: pd.Series, hs) -> pd.DataFrame:
    x = r1.values
    signx = np.sign(x)
    absx  = np.abs(x)
    rows = []
    for h in hs:
        acf_r   = autocorr_at_lag(x, h)
        acf_sgn = autocorr_at_lag(signx, h)
        acf_abs = autocorr_at_lag(absx, h)
        rows.append({"h": h, "acf_ret": acf_r, "acf_sign": acf_sgn, "acf_abs": acf_abs})
    return pd.DataFrame(rows)

def plot_acf(df_acf: pd.DataFrame, save_path: str):
    plt.figure(figsize=(9,6))
    x = df_acf["h"].values
    plt.plot(x, df_acf["acf_ret"].values,  marker="o", label="ACF of returns")
    plt.plot(x, df_acf["acf_sign"].values, marker="s", label="ACF of sign(returns)")
    plt.plot(x, df_acf["acf_abs"].values,  marker="^", label="ACF of |returns|")
    plt.axhline(0.0, color="black", linewidth=1)
    plt.xlabel("lag h (minutes)")
    plt.ylabel("autocorrelation")
    plt.title("Return Autocorrelation (1-minute series)")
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
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    r1 = prepare_returns(args.file)
    acf = run_acf(r1, H_GRID)
    csv_path = os.path.join(args.outdir, "step0_return_acf.csv")
    fig_path = os.path.join(args.outdir, "step0_return_acf.png")
    acf.to_csv(csv_path, index=False)
    plot_acf(acf, fig_path)
    print(f"[OK] 已输出：\n- {csv_path}\n并生成图像：step0_return_acf.png")

if __name__ == "__main__":
    main()