#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step5_feature_filtering.py
(STREAMING, LOW-MEM, 10-FOLD IC, TWO-SIDED, PROGRESS, TZ-FIX,
 SIGN-AWARE COUNTS, POS/NEG DUAL-SELECT, 5 PARQUETS + NEW TXT NAMES)

新增与变更要点
- 按你的新规则筛选：
  * dual_pos（dir_pos + vol_pos 同一“基底”同时满足）
  * dual_neg（dir_neg + vol_neg 同一“基底”同时满足）
  * dir_only_pos（满足 dir_pos 且不在 dual_pos 基底中）
  * dir_only_neg（满足 dir_neg 且不在 dual_neg 基底中）
  * vol_only（满足 vol_pos，且其“基底”不在 dual_pos/dual_neg 中；并强制 IC_vol>0）
- 生成 5 个 parquet（列名来自通过条件的列；dual_* 包含对应基底下通过条件的 *_dir 与 *_vol 列）
- 统计 TXT 中将“Median_IC_day”重命名展示为 “Median_IC_10folds”，
  “Same_sign_8_folds/ratio”重命名展示为 “Same_sign_10folds”
"""

import os
import json
import gc
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# 进度条（tqdm 或降级）
try:
    from tqdm import tqdm as _tqdm  # type: ignore
    def tqdm(iterable=None, *args, **kwargs):
        if iterable is None:
            return _tqdm(*args, **kwargs)
        return _tqdm(iterable, *args, **kwargs)
    HAS_TQDM = True
except Exception:
    HAS_TQDM = False
    def tqdm(iterable=None, *args, **kwargs):
        total = kwargs.get("total", None)
        desc = kwargs.get("desc", "")
        if iterable is None:
            class DummyBar:
                def __init__(self, total, desc):
                    self.i = 0; self.total = total; self.desc = desc
                def update(self, n=1):
                    self.i += n
                    if self.i == 1 or self.i % 50 == 0 or (self.total and self.i == self.total):
                        print(f"{self.desc} {self.i}/{self.total if self.total else '?'}")
                def close(self): pass
            return DummyBar(total, desc)
        try:
            _len = len(iterable)
        except Exception:
            _len = total
        i = 0
        for item in iterable:
            i += 1
            if i == 1 or (i % 50 == 0) or (_len is not None and i == _len):
                if _len is not None:
                    print(f"{desc} {i}/{_len}")
                else:
                    print(f"{desc} {i}")
            yield item

warnings.filterwarnings("ignore")

# ===================== 配置 =====================
BASE_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone"

# 输入文件
CATEGORICAL_DIR_FILE = "step3_data_categorical_dir_final.parquet"
CATEGORICAL_VOL_FILE = "step3_data_categorical_vol_final.parquet"
CONTINUOUS_DIR_FILE  = "step3_data_continuous_dir_final.parquet"
CONTINUOUS_VOL_FILE  = "step3_data_continuous_vol_final.parquet"
LABEL_FILE           = "step4_label.parquet"

# 输出（以 step5_ 开头）
OUTPUT_JSON = "step5_factor_filtering_results.json"
OUTPUT_CSV  = "step5_factor_metrics.csv"         # 逐因子指标明细
OUTPUT_TXT  = "step5_selection_summary.txt"      # 统计文本（新命名项）

# “选择后的数据”导出文件（5 份）
OUT_PARQ_DUAL_POS     = "step5_data_dual_pos.parquet"
OUT_PARQ_DUAL_NEG     = "step5_data_dual_neg.parquet"
OUT_PARQ_DIR_ONLY_POS = "step5_data_dir_only_pos.parquet"
OUT_PARQ_DIR_ONLY_NEG = "step5_data_dir_only_neg.parquet"
OUT_PARQ_VOL_ONLY     = "step5_data_vol_only.parquet"

# 标签列
DIR_LABEL_COL = "y_dir_h240_s1"   # 4h 方向
VOL_LABEL_COL = "y_vol_h360_s1"   # 6h 波动

# ===== 阈值常量（统一在此处修改）=====
# —— 方向因子
IC_DIR_ABS = 0.015          # |IC_dir| 阈值；正向/负向组合用 >= +IC / <= -IC
AUC_MIN    = 0.500          # AUC 阈值（pos 用 >=，neg 用 <=）
MONO_MIN   = 0.70           # 单调性下限（绝对单调，方向用 TopBottom 符号区分）
TOPBOT_MIN = 2e-5           # TopBottom 正阈值（neg 用其相反数）
MEDIAN_IC_MIN_DIR = 0.005   # 十折交叉验证 IC 中位数（pos 用 >=，neg 用 <= -thr）
SAME_SIGN_MIN_DIR = 0.7     # 十折交叉验证同号占比

# —— 波动因子（注意：本任务中 vol_only 强制 “IC_vol>0”）
IC_VOL_ABS        = 0.015   # |IC_vol| 基准；pos 用 >= +IC，neg 用 <= -IC
MEDIAN_IC_MIN_VOL = 0.005   # 十折交叉验证 IC 中位数（pos >= thr，neg <= -thr）
SAME_SIGN_MIN_VOL = 0.7     # 十折交叉验证同号占比
# =================================================

# 用 pyarrow 精准按列读取
import pyarrow.parquet as pq


# ================== 评估工具 ===================
class FactorEvaluator:
    @staticmethod
    def robust_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
        """
        AUC（基于秩）：U = P(score_pos > score_neg) + 0.5 * P(tie)
        """
        y = y_true.astype(int)
        n = len(y)
        if n < 10:
            return np.nan
        m = y.sum()
        if m == 0 or m == n:
            return np.nan
        # 平均秩（处理 ties）
        _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
        cs = np.cumsum(counts)
        starts = np.concatenate(([0], cs[:-1]))
        avg_rank = (starts + cs + 1) / 2.0
        ranks = avg_rank[inv]
        R1 = ranks[y == 1].sum()
        auc = (R1 - m * (m + 1) / 2.0) / (m * (n - m))
        return float(auc)

    @staticmethod
    def spearman_ic(x: np.ndarray, y: np.ndarray, min_len: int = 10) -> Optional[float]:
        if len(x) < min_len:
            return np.nan
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < min_len:
            return np.nan
        x_, y_ = x[mask], y[mask]
        if np.std(x_) == 0 or np.std(y_) == 0:
            return np.nan
        corr, _ = spearmanr(x_, y_)
        return float(corr) if not np.isnan(corr) else np.nan

    @staticmethod
    def fold_ic_stats(factor: pd.Series,
                      label: pd.Series,
                      n_folds: int = 10,
                      min_fold_len: int = 50) -> Tuple[Optional[float], Optional[float]]:
        df = pd.DataFrame({"f": factor, "y": label}).dropna()
        if len(df) < n_folds * min_fold_len:
            return np.nan, np.nan
        df = df.sort_index()
        N = len(df)
        blocks = np.array_split(np.arange(N), n_folds)
        fold_ics = []
        for blk in blocks:
            if len(blk) < min_fold_len:
                fold_ics.append(np.nan); continue
            ic = FactorEvaluator.spearman_ic(df["f"].iloc[blk].values,
                                             df["y"].iloc[blk].values,
                                             min_len=min_fold_len)
            fold_ics.append(ic)
        fold_ics = np.array([v for v in fold_ics if not pd.isna(v)], dtype=float)
        if len(fold_ics) < max(5, n_folds // 2):
            return np.nan, np.nan
        median_ic = float(np.median(fold_ics))
        pos = int(np.sum(fold_ics >= 0.0))
        neg = int(np.sum(fold_ics < 0.0))
        same_sign_ratio = float(max(pos, neg) / len(fold_ics))
        return median_ic, same_sign_ratio

    @staticmethod
    def monotonicity(factor: pd.Series, label: pd.Series, n_quantiles: int = 5) -> Optional[float]:
        df = pd.DataFrame({"f": factor, "y": label}).dropna()
        if len(df) < 50:
            return np.nan
        try:
            df["q"] = pd.qcut(df["f"], n_quantiles, labels=False, duplicates="drop")
            if df["q"].nunique() < 3:
                return np.nan
            means = df.groupby("q")["y"].mean()
            corr, _ = spearmanr(means.index.values, means.values)
            return abs(float(corr)) if not np.isnan(corr) else np.nan
        except Exception:
            return np.nan


# ================== 主过滤器 ===================
class FactorFilter:
    def __init__(self):
        self.evaluator = FactorEvaluator()
        self.results = {
            "directional_factors": {},
            "volatility_factors": {},
            "summary": {}
        }
        self.metrics_rows = []  # 逐因子明细
        self.labels: Optional[pd.DataFrame] = None

    # ---------- 工具：名称解析 ----------
    @staticmethod
    def _split_factor_id(fid: str) -> Tuple[str, str]:
        p, c = fid.split("::", 1)
        return p, c

    @staticmethod
    def _base_from_col(col: str) -> str:
        if col.endswith("_dir"):
            return col[:-4]
        if col.endswith("_vol"):
            return col[:-4]
        return col

    # ---------- 标签只加载一次 ----------
    def load_labels(self) -> pd.DataFrame:
        path = os.path.join(BASE_DIR, LABEL_FILE)
        print(f"[OK] Loading labels: {LABEL_FILE}")
        df = pd.read_parquet(path)
        if "datetime" not in df.columns:
            raise RuntimeError("标签文件缺少 datetime 列。")
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce").dt.tz_convert(None)
        df = df.set_index("datetime").sort_index()
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].astype("float32")
        for col in [DIR_LABEL_COL, VOL_LABEL_COL]:
            if col not in df.columns:
                raise RuntimeError(f"标签文件缺少列：{col}")
        print(f"[OK] Labels loaded: {df.shape}")
        return df

    # ---------- 列扫描（不加载数据） ----------
    @staticmethod
    def _parquet_schema_columns(path: str) -> List[str]:
        pf = pq.ParquetFile(path)
        return list(pf.schema.names)

    def scan_factor_columns(self) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        candidates = [
            CATEGORICAL_DIR_FILE, CATEGORICAL_VOL_FILE,
            CONTINUOUS_DIR_FILE, CONTINUOUS_VOL_FILE
        ]
        dir_map: Dict[str, List[str]] = {}
        vol_map: Dict[str, List[str]] = {}

        print("[INFO] Scanning factor files (schema only)...")
        for fname in candidates:
            fpath = os.path.join(BASE_DIR, fname)
            if not os.path.exists(fpath):
                print(f"  [MISS] {fname}")
                continue
            try:
                cols = self._parquet_schema_columns(fpath)
                dir_cols = [c for c in cols if c.endswith("_dir") and c != "datetime"]
                vol_cols = [c for c in cols if c.endswith("_vol") and c != "datetime"]
                if dir_cols:
                    dir_map[fpath] = dir_cols
                if vol_cols:
                    vol_map[fpath] = vol_cols
                print(f"  [OK] {fname}: dir={len(dir_cols)}  vol={len(vol_cols)}")
            except Exception as e:
                print(f"  [ERR] {fname}: {e}")
        return dir_map, vol_map

    # ---------- 按列读取（两列：datetime + 因子列） ----------
    @staticmethod
    def _read_factor_series(path: str, col: str) -> pd.Series:
        pf = pq.ParquetFile(path)
        table = pf.read(columns=["datetime", col])
        pdf = table.to_pandas()
        pdf["datetime"] = pd.to_datetime(pdf["datetime"], utc=True, errors="coerce").dt.tz_convert(None)
        pdf = pdf.set_index("datetime").sort_index()
        s = pd.to_numeric(pdf[col], errors="coerce").astype("float32")
        del table, pdf
        return s

    # ---------- 单因子评估 ----------
    def evaluate_single_factor(self, factor: pd.Series, label: pd.Series,
                               factor_name: str, ftype: str) -> Dict:
        df = pd.DataFrame({"f": factor, "y": label}).dropna()
        n = len(df)
        if n < 100:
            res = {k: np.nan for k in
                   ["ic_spearman", "auc", "monotonicity", "topbottom",
                    "median_ic_10folds", "same_sign_ratio", "sample_count"]}
            res["sample_count"] = n
            return res

        ic_spearman = self.evaluator.spearman_ic(df["f"].values, df["y"].values)

        auc = np.nan
        if ftype == "directional":
            y_bin = (df["y"].values > 0).astype(int)
            auc = self.evaluator.robust_auc(y_bin, df["f"].values)

        monotonicity = self.evaluator.monotonicity(df["f"], df["y"])
        # TopBottom：Q90 - Q10 的标签均值
        topbottom = self._topbottom(df["f"], df["y"])

        median_ic_fold, same_sign_ratio = self.evaluator.fold_ic_stats(
            df["f"], df["y"], n_folds=10, min_fold_len=50
        )

        row = {
            "factor": factor_name,
            "type": ftype,
            "ic_spearman": ic_spearman,
            "auc": auc,
            "monotonicity": monotonicity,
            "topbottom": topbottom,
            "median_ic_10folds": median_ic_fold,  # 字段名与实际功能保持一致：10折交叉验证IC中位数
            "same_sign_ratio": same_sign_ratio,  # 10折交叉验证同号占比
            "samples": n
        }
        self.metrics_rows.append(row)

        return {
            "ic_spearman": ic_spearman,
            "auc": auc,
            "monotonicity": monotonicity,
            "topbottom": topbottom,
            "median_ic_10folds": median_ic_fold,
            "same_sign_ratio": same_sign_ratio,
            "sample_count": n
        }

    @staticmethod
    def _topbottom(f: pd.Series, y: pd.Series, q: float = 0.1) -> Optional[float]:
        df = pd.DataFrame({"f": f, "y": y}).dropna()
        if len(df) < 100:
            return np.nan
        try:
            lo = df["f"].quantile(q)
            hi = df["f"].quantile(1 - q)
            top = df.loc[df["f"] >= hi, "y"].mean()
            bot = df.loc[df["f"] <= lo, "y"].mean()
            if pd.isna(top) or pd.isna(bot):
                return np.nan
            return float(top - bot)
        except Exception:
            return np.nan

    # ---------- 计数汇总 ----------
    @staticmethod
    def _count_with_rules(results: Dict, rules: List[Tuple[str, callable]]) -> Dict:
        counts = {}
        for name, cond in rules:
            cnt = sum(1 for r in results.values() if r["sample_count"] >= 100 and cond(r))
            counts[name] = cnt
            print(f"  {name}: {cnt}")
        return counts

    # ---------- 方向因子 ----------
    def filter_directional(self, dir_map: Dict[str, List[str]]) -> Dict:
        print("Evaluating directional factors (h=240m)...")
        y = self.labels[DIR_LABEL_COL]

        total = sum(len(v) for v in dir_map.values())
        print(f"  collected directional columns: {total}")

        factor_results = {}
        bar = tqdm(total=total, desc="Directional factors") if HAS_TQDM else tqdm(total=total, desc="Directional factors")

        for fpath, cols in dir_map.items():
            for c in cols:
                s = None
                try:
                    s = self._read_factor_series(fpath, c)
                    res = self.evaluate_single_factor(s, y, f"{os.path.basename(fpath)}::{c}", "directional")
                    factor_results[f"{fpath}::{c}"] = res
                except Exception as e:
                    print(f"  [SKIP] {os.path.basename(fpath)}::{c}  err={e}")
                finally:
                    if s is not None:
                        del s
                    gc.collect()
                    bar.update(1)
        if HAS_TQDM:
            bar.close()

        # ---------- 单独条件（为了统计展示） ----------
        def cond_ic_abs(r):   return (not pd.isna(r["ic_spearman"])) and (abs(r["ic_spearman"]) >= IC_DIR_ABS)
        def cond_auc_pos(r):  return (not pd.isna(r["auc"])) and (r["auc"] >= AUC_MIN)
        def cond_auc_neg(r):  return (not pd.isna(r["auc"])) and (r["auc"] <= AUC_MIN)
        def cond_mono(r):     return (not pd.isna(r["monotonicity"])) and (r["monotonicity"] >= MONO_MIN)
        def cond_tb_pos(r):   return (not pd.isna(r["topbottom"])) and (r["topbottom"] >= TOPBOT_MIN)
        def cond_tb_neg(r):   return (not pd.isna(r["topbottom"])) and (r["topbottom"] <= -TOPBOT_MIN)
        def cond_med_pos(r):
            return ((not pd.isna(r["median_ic_10folds"])) and
                    (r["median_ic_10folds"] >= MEDIAN_IC_MIN_DIR))
        def cond_med_neg(r):
            return ((not pd.isna(r["median_ic_10folds"])) and
                    (r["median_ic_10folds"] <= -MEDIAN_IC_MIN_DIR))
        def cond_same(r):     return (not pd.isna(r["same_sign_ratio"])) and (r["same_sign_ratio"] >= SAME_SIGN_MIN_DIR)

        # ---------- 组合：pos / neg ----------
        def pos_ic_auc(r):    return ((not pd.isna(r["ic_spearman"])) and r["ic_spearman"] >= IC_DIR_ABS) and cond_auc_pos(r)
        def pos_mono_tb(r):   return cond_mono(r) and cond_tb_pos(r)
        def pos_med_same(r):  return cond_med_pos(r) and cond_same(r)
        def pos_all(r):       return pos_ic_auc(r) and pos_mono_tb(r) and pos_med_same(r)

        def neg_ic_auc(r):    return ((not pd.isna(r["ic_spearman"])) and r["ic_spearman"] <= -IC_DIR_ABS) and cond_auc_neg(r)
        def neg_mono_tb(r):   return cond_mono(r) and cond_tb_neg(r)
        def neg_med_same(r):  return cond_med_neg(r) and cond_same(r)
        def neg_all(r):       return neg_ic_auc(r) and neg_mono_tb(r) and neg_med_same(r)

        rules = [
            # 单项
            (f"SINGLE |IC| >= {IC_DIR_ABS:.3f}", cond_ic_abs),
            (f"SINGLE AUC >= {AUC_MIN:.3f}",     cond_auc_pos),
            (f"SINGLE AUC <= {AUC_MIN:.3f}",     cond_auc_neg),
            (f"SINGLE Monotonicity >= {MONO_MIN:.2f}", cond_mono),
            (f"SINGLE TopBottom >= {TOPBOT_MIN}",      cond_tb_pos),
            (f"SINGLE TopBottom <= -{TOPBOT_MIN}",     cond_tb_neg),
            (f"SINGLE Median_IC_10folds >= {MEDIAN_IC_MIN_DIR:.3f}", cond_med_pos),
            (f"SINGLE Median_IC_10folds <= -{MEDIAN_IC_MIN_DIR:.3f}", cond_med_neg),
            (f"SINGLE Same_sign_10folds >= {SAME_SIGN_MIN_DIR}",     cond_same),

            # 组合
            (f"POS: IC >= {IC_DIR_ABS:.3f} AND AUC >= {AUC_MIN:.3f}",                 pos_ic_auc),
            (f"POS: Monotonicity >= {MONO_MIN:.2f} AND TopBottom >= {TOPBOT_MIN}",    pos_mono_tb),
            (f"POS: Median_IC_10folds >= {MEDIAN_IC_MIN_DIR:.3f} AND Same_sign_10folds >= {SAME_SIGN_MIN_DIR}", pos_med_same),
            ("POS: ALL_THREE (IC&AUC AND Mono&TB AND MedianIC&SameSign)",             pos_all),

            (f"NEG: IC <= -{IC_DIR_ABS:.3f} AND AUC <= {AUC_MIN:.3f}",                neg_ic_auc),
            (f"NEG: Monotonicity >= {MONO_MIN:.2f} AND TopBottom <= -{TOPBOT_MIN}",   neg_mono_tb),
            (f"NEG: Median_IC_10folds <= -{MEDIAN_IC_MIN_DIR:.3f} AND Same_sign_10folds >= {SAME_SIGN_MIN_DIR}", neg_med_same),
            ("NEG: ALL_THREE (IC&AUC AND Mono&TB AND MedianIC&SameSign)",             neg_all),
        ]
        criteria_counts = self._count_with_rules(factor_results, rules)

        # 额外返回 pos_all/neg_all 以供后续 dual 判断
        return {
            "factor_results": factor_results,
            "criteria_counts": criteria_counts,
            "total_factors": total,
            "pos_all_func": pos_all,
            "neg_all_func": neg_all,
        }

    # ---------- 波动因子 ----------
    def filter_volatility(self, vol_map: Dict[str, List[str]]) -> Dict:
        print("Evaluating volatility factors (h=360m)...")
        y = self.labels[VOL_LABEL_COL]

        total = sum(len(v) for v in vol_map.values())
        print(f"  collected volatility columns: {total}")

        factor_results = {}
        bar = tqdm(total=total, desc="Volatility factors") if HAS_TQDM else tqdm(total=total, desc="Volatility factors")

        for fpath, cols in vol_map.items():
            for c in cols:
                s = None
                try:
                    s = self._read_factor_series(fpath, c)
                    res = self.evaluate_single_factor(s, y, f"{os.path.basename(fpath)}::{c}", "volatility")
                    factor_results[f"{fpath}::{c}"] = res
                except Exception as e:
                    print(f"  [SKIP] {os.path.basename(fpath)}::{c}  err={e}")
                finally:
                    if s is not None:
                        del s
                    gc.collect()
                    bar.update(1)
        if HAS_TQDM:
            bar.close()

        # 单项（展示名用新命名）
        def cond_ic_pos(r):   return (not pd.isna(r["ic_spearman"])) and (r["ic_spearman"] >= IC_VOL_ABS)
        def cond_ic_neg(r):   return (not pd.isna(r["ic_spearman"])) and (r["ic_spearman"] <= -IC_VOL_ABS)
        def cond_med_pos(r):
            return ((not pd.isna(r["median_ic_10folds"])) and
                    (r["median_ic_10folds"] >= MEDIAN_IC_MIN_VOL))
        def cond_med_neg(r):
            return ((not pd.isna(r["median_ic_10folds"])) and
                    (r["median_ic_10folds"] <= -MEDIAN_IC_MIN_VOL))
        def cond_same(r):     return (not pd.isna(r["same_sign_ratio"])) and (r["same_sign_ratio"] >= SAME_SIGN_MIN_VOL)

        # 组合（pos / neg）
        def pos_all(r):       return cond_ic_pos(r) and cond_med_pos(r) and cond_same(r)
        def neg_all(r):       return cond_ic_neg(r) and cond_med_neg(r) and cond_same(r)

        rules = [
            (f"SINGLE IC_vol >= {IC_VOL_ABS:.3f}",                   cond_ic_pos),
            (f"SINGLE IC_vol <= -{IC_VOL_ABS:.3f}",                  cond_ic_neg),
            (f"SINGLE Median_IC_10folds >= {MEDIAN_IC_MIN_VOL:.3f}", cond_med_pos),
            (f"SINGLE Median_IC_10folds <= -{MEDIAN_IC_MIN_VOL:.3f}",cond_med_neg),
            (f"SINGLE Same_sign_10folds >= {SAME_SIGN_MIN_VOL}",     cond_same),

            ("VOL POS: IC>=thr AND Median_IC_10folds>=thr AND Same_sign_10folds>=thr", pos_all),
            ("VOL NEG: IC<=-thr AND Median_IC_10folds<=-thr AND Same_sign_10folds>=thr", neg_all),
        ]
        criteria_counts = self._count_with_rules(factor_results, rules)

        return {
            "factor_results": factor_results,
            "criteria_counts": criteria_counts,
            "total_factors": total,
            "pos_all_func": pos_all,
            "neg_all_func": neg_all,
        }

    # ---------- 选择集判定（根据 pos/neg 组合） ----------
    def _dir_pass_pos(self, r: Dict) -> bool:
        if r.get("sample_count", 0) < 100:
            return False
        ic, auc, mono, tb, med, same = (
            r.get("ic_spearman"), r.get("auc"),
            r.get("monotonicity"), r.get("topbottom"),
            r.get("median_ic_10folds"), r.get("same_sign_ratio")
        )
        if any(pd.isna(v) for v in [ic, auc, mono, tb, med, same]):
            return False
        return ((ic >= IC_DIR_ABS) and (auc >= AUC_MIN) and
                (mono >= MONO_MIN) and (tb >= TOPBOT_MIN) and
                (med >= MEDIAN_IC_MIN_DIR) and (same >= SAME_SIGN_MIN_DIR))

    def _dir_pass_neg(self, r: Dict) -> bool:
        if r.get("sample_count", 0) < 100:
            return False
        ic, auc, mono, tb, med, same = (
            r.get("ic_spearman"), r.get("auc"),
            r.get("monotonicity"), r.get("topbottom"),
            r.get("median_ic_10folds"), r.get("same_sign_ratio")
        )
        if any(pd.isna(v) for v in [ic, auc, mono, tb, med, same]):
            return False
        return ((ic <= -IC_DIR_ABS) and (auc <= AUC_MIN) and
                (mono >= MONO_MIN) and (tb <= -TOPBOT_MIN) and
                (med <= -MEDIAN_IC_MIN_DIR) and (same >= SAME_SIGN_MIN_DIR))

    def _vol_pass_pos(self, r: Dict) -> bool:
        if r.get("sample_count", 0) < 100:
            return False
        ic, med, same = (
            r.get("ic_spearman"), r.get("median_ic_10folds"),
            r.get("same_sign_ratio")
        )
        if any(pd.isna(v) for v in [ic, med, same]):
            return False
        return ((ic >= IC_VOL_ABS) and (med >= MEDIAN_IC_MIN_VOL) and
                (same >= SAME_SIGN_MIN_VOL))

    def _vol_pass_neg(self, r: Dict) -> bool:
        if r.get("sample_count", 0) < 100:
            return False
        ic, med, same = (
            r.get("ic_spearman"), r.get("median_ic_10folds"),
            r.get("same_sign_ratio")
        )
        if any(pd.isna(v) for v in [ic, med, same]):
            return False
        return ((ic <= -IC_VOL_ABS) and (med <= -MEDIAN_IC_MIN_VOL) and
                (same >= SAME_SIGN_MIN_VOL))

    # ---------- 将选择的因子ID聚合为 {path: [cols]} ----------
    @staticmethod
    def _ids_to_selectors(ids: Iterable[str]) -> Dict[str, List[str]]:
        sel: Dict[str, List[str]] = {}
        for fid in ids:
            path, col = fid.split("::", 1)
            sel.setdefault(path, []).append(col)
        # 去重并保持稳定顺序
        for p in sel:
            seen = set()
            uniq = []
            for c in sel[p]:
                if c not in seen:
                    uniq.append(c); seen.add(c)
            sel[p] = uniq
        return sel

    # ---------- 读取 selectors 并合并写出 ----------
    def _write_selected_parquet(self, selectors: Dict[str, List[str]], out_name: str):
        out_path = os.path.join(BASE_DIR, out_name)
        if not selectors:
            # 仍写占位文件
            dt_index = self.labels.index.unique().sort_values()
            pd.DataFrame({"datetime": dt_index}).to_parquet(out_path, index=False)
            print(f"[WARN] No columns selected for {out_name}. Wrote datetime-only file.")
            return

        df_agg = None
        for fpath, cols in selectors.items():
            if not cols:
                continue
            pf = pq.ParquetFile(fpath)
            read_cols = ["datetime"] + cols
            table = pf.read(columns=read_cols)
            pdf = table.to_pandas()
            pdf["datetime"] = pd.to_datetime(pdf["datetime"], utc=True, errors="coerce").dt.tz_convert(None)
            pdf = pdf.set_index("datetime").sort_index()
            for c in cols:
                pdf[c] = pd.to_numeric(pdf[c], errors="coerce").astype("float32")
            if df_agg is None:
                df_agg = pdf
            else:
                df_agg = df_agg.join(pdf, how="outer")
            del table, pdf
            gc.collect()

        if df_agg is None:
            dt_index = self.labels.index.unique().sort_values()
            pd.DataFrame({"datetime": dt_index}).to_parquet(out_path, index=False)
            print(f"[WARN] No data assembled for {out_name}. Wrote datetime-only file.")
            return

        df_agg.reset_index().to_parquet(out_path, index=False)
        print(f"[OK] Selected data saved: {out_path}  (cols={len(df_agg.columns)})")

    # ---------- 构造 5 类集合并导出 + 写统计TXT ----------
    def export_selected_and_stats(self, dir_res: Dict, vol_res: Dict):
        dir_results = dir_res.get("factor_results", {})
        vol_results = vol_res.get("factor_results", {})

        # 标记通过 pos/neg
        dir_pos_ids = [fid for fid, r in dir_results.items() if self._dir_pass_pos(r)]
        dir_neg_ids = [fid for fid, r in dir_results.items() if self._dir_pass_neg(r)]
        vol_pos_ids = [fid for fid, r in vol_results.items() if self._vol_pass_pos(r)]
        vol_neg_ids = [fid for fid, r in vol_results.items() if self._vol_pass_neg(r)]

        # 基底集合
        def base_from_id(fid: str) -> str:
            _, col = self._split_factor_id(fid)
            return self._base_from_col(col)

        dir_pos_bases = {base_from_id(fid) for fid in dir_pos_ids}
        dir_neg_bases = {base_from_id(fid) for fid in dir_neg_ids}
        vol_pos_bases = {base_from_id(fid) for fid in vol_pos_ids}
        vol_neg_bases = {base_from_id(fid) for fid in vol_neg_ids}

        # dual
        dual_pos_bases = dir_pos_bases & vol_pos_bases
        dual_neg_bases = dir_neg_bases & vol_neg_bases

        # 5 组 ID（只收“通过条件的列”）
        dual_pos_ids = [fid for fid in dir_pos_ids if base_from_id(fid) in dual_pos_bases] \
                     + [fid for fid in vol_pos_ids if base_from_id(fid) in dual_pos_bases]

        dual_neg_ids = [fid for fid in dir_neg_ids if base_from_id(fid) in dual_neg_bases] \
                     + [fid for fid in vol_neg_ids if base_from_id(fid) in dual_neg_bases]

        dir_only_pos_ids = [fid for fid in dir_pos_ids if base_from_id(fid) not in dual_pos_bases]
        dir_only_neg_ids = [fid for fid in dir_neg_ids if base_from_id(fid) not in dual_neg_bases]

        # vol_only：只能是 vol_pos，且基底不在任一 dual 基底内
        dual_all_bases = dual_pos_bases | dual_neg_bases
        vol_only_ids = [fid for fid in vol_pos_ids if base_from_id(fid) not in dual_all_bases]

        # 写 parquet
        self._write_selected_parquet(self._ids_to_selectors(dual_pos_ids),     OUT_PARQ_DUAL_POS)
        self._write_selected_parquet(self._ids_to_selectors(dual_neg_ids),     OUT_PARQ_DUAL_NEG)
        self._write_selected_parquet(self._ids_to_selectors(dir_only_pos_ids), OUT_PARQ_DIR_ONLY_POS)
        self._write_selected_parquet(self._ids_to_selectors(dir_only_neg_ids), OUT_PARQ_DIR_ONLY_NEG)
        self._write_selected_parquet(self._ids_to_selectors(vol_only_ids),     OUT_PARQ_VOL_ONLY)

        # 统计 TXT
        txt_path = os.path.join(BASE_DIR, OUTPUT_TXT)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("STEP5 FACTOR FILTERING — SELECTION SUMMARY\n")
            f.write(f"Generated at: {datetime.now().isoformat()}\n")
            f.write("="*78 + "\n\n")

            # Directional counts（展示时用新命名）
            f.write("[Directional criteria counts]\n")
            for k, v in dir_res.get("criteria_counts", {}).items():
                k = k.replace("Median_IC_day", "Median_IC_10folds") \
                     .replace("Same_sign_8_folds", "Same_sign_10folds") \
                     .replace("Same_sign_8", "Same_sign_10folds") \
                     .replace("Same_sign", "Same_sign_10folds")
                f.write(f"  {k}: {v}\n")
            f.write("\n")

            # Volatility counts（展示时用新命名）
            f.write("[Volatility criteria counts]\n")
            for k, v in vol_res.get("criteria_counts", {}).items():
                k = k.replace("Median_IC_day", "Median_IC_10folds") \
                     .replace("Same_sign_8_folds", "Same_sign_10folds") \
                     .replace("Same_sign", "Same_sign_10folds")
                f.write(f"  {k}: {v}\n")
            f.write("\n")

            # 五个文件的清单
            def write_list(title: str, ids: List[str]):
                f.write(f"{title}: {len(ids)} columns\n")
                if ids:
                    for fid in sorted(set(ids)):
                        f.write(f"  - {fid}\n")
                f.write("\n")

            write_list(f"[{OUT_PARQ_DUAL_POS}]  (dual_pos: dir_pos & vol_pos by base)", dual_pos_ids)
            write_list(f"[{OUT_PARQ_DUAL_NEG}]  (dual_neg: dir_neg & vol_neg by base)", dual_neg_ids)
            write_list(f"[{OUT_PARQ_DIR_ONLY_POS}]  (only dir_pos; not in dual_pos bases)", dir_only_pos_ids)
            write_list(f"[{OUT_PARQ_DIR_ONLY_NEG}]  (only dir_neg; not in dual_neg bases)", dir_only_neg_ids)
            write_list(f"[{OUT_PARQ_VOL_ONLY}]  (only vol_pos; IC_vol>0; not in any dual bases)", vol_only_ids)

        print(f"[OK] Selection stats saved: {txt_path}")

    # ---------- 运行 / 输出 ----------
    def run(self, mode: str = "both"):
        """
        mode: "both" | "dir" | "vol"
        """
        print(f"[INFO] tqdm available: {HAS_TQDM}")
        self.labels = self.load_labels()

        dir_map, vol_map = self.scan_factor_columns()

        empty_res = {"factor_results": {}, "criteria_counts": {}, "total_factors": 0}
        dir_res = empty_res
        vol_res = empty_res

        if mode in ("dir", "both") and dir_map:
            dir_res = self.filter_directional(dir_map)
        if mode in ("vol", "both") and vol_map:
            vol_res = self.filter_volatility(vol_map)

        self.results["directional_factors"] = dir_res
        self.results["volatility_factors"]  = vol_res
        self.results["summary"] = {
            "execution_time": datetime.now().isoformat(),
            "total_directional_factors": dir_res.get("total_factors", 0),
            "total_volatility_factors":  vol_res.get("total_factors", 0),
            "directional_criteria_counts": dir_res.get("criteria_counts", {}),
            "volatility_criteria_counts":  vol_res.get("criteria_counts", {})
        }

        # 输出 JSON（只写 counts 与汇总，明细另存 CSV）
        out_json = os.path.join(BASE_DIR, OUTPUT_JSON)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({
                "directional_factors": {
                    "criteria_counts": self.results["directional_factors"]["criteria_counts"],
                    "total_factors": self.results["directional_factors"]["total_factors"] if "total_factors" in self.results["directional_factors"] else 0
                },
                "volatility_factors": {
                    "criteria_counts": self.results["volatility_factors"]["criteria_counts"],
                    "total_factors": self.results["volatility_factors"]["total_factors"] if "total_factors" in self.results["volatility_factors"] else 0
                },
                "summary": self.results["summary"]
            }, f, indent=2, ensure_ascii=False)
        print(f"\n[OK] Results saved: {out_json}")

        # 逐因子明细 CSV
        if self.metrics_rows:
            out_csv = os.path.join(BASE_DIR, OUTPUT_CSV)
            pd.DataFrame(self.metrics_rows).to_csv(out_csv, index=False)
            print(f"[OK] Factor metrics saved: {out_csv}")

        # 导出 5 份数据 + TXT
        self.export_selected_and_stats(dir_res, vol_res)

        self.print_summary()

    def print_summary(self):
        print("\n" + "="*60)
        print("FACTOR FILTERING SUMMARY")
        print("="*60)
        print("\nDirectional (h=240m):")
        print(f"  Total: {self.results['directional_factors'].get('total_factors', 0)}")
        for k, v in self.results["directional_factors"].get("criteria_counts", {}).items():
            k = k.replace("Median_IC_day", "Median_IC_10folds").replace("Same_sign", "Same_sign_10folds")
            print(f"    {k}: {v}")

        print("\nVolatility (h=360m):")
        print(f"  Total: {self.results['volatility_factors'].get('total_factors', 0)}")
        for k, v in self.results["volatility_factors"].get("criteria_counts", {}).items():
            k = k.replace("Median_IC_day", "Median_IC_10folds").replace("Same_sign", "Same_sign_10folds")
            print(f"    {k}: {v}")
        print("\n" + "="*60)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["both", "dir", "vol"], default="both",
                        help="选择只跑方向因子(dir)、只跑波动因子(vol)，或两者皆跑(both)")
    args = parser.parse_args()

    ff = FactorFilter()
    ff.run(mode=args.only)

if __name__ == "__main__":
    main()