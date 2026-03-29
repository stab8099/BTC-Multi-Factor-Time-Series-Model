#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step3_build_categorical_factors.py  (FIXED & STABLE)

修复要点
- 彻底修正“应用期写回”导致的切片长度不匹配：使用索引对齐的向量化赋值。
- 宽表一次性写出，显式 'datetime' 列；不重复时间轴、不丢索引。
- 保存前将所有因子对齐到真实观测到的分钟索引（来自行情）。
- y_vol 不做全样本分位截尾（避免轻微看未来）。
- 类别过滤仅保留 min_count / min_ratio 两个阈值。
- Sign_Change 标签改为 SC_FreqChange / SC_ModChange / SC_RareChange。
- 指数权过滤使用 N_eff = (Σw)^2 / Σ(w^2)。

备注：脚本仅依赖 step1_config / step1_factor_utils 中的参数与函数。
"""

import os
import sys
import gc
import logging
import warnings
import argparse
from typing import Dict, Tuple, Optional
from datetime import timedelta
from collections import defaultdict

import numpy as np
import pandas as pd

# ==== 外部依赖（你的项目内） ====
sys.path.append('/Users/liuqinyu/Desktop/crypto/Capstone')
from step1_factor_utils import (
    bollinger_breakthrough, keltner_breakthrough, donchian_breakthrough,
    atr_channel_breakthrough, choppiness_breakthrough, box_breakthrough,
    FactorUtils
)
from step1_config import (
    BOLLINGER_BREAKTHROUGH_PARAMS, KELTNER_BREAKTHROUGH_PARAMS,
    DONCHIAN_BREAKTHROUGH_PARAMS, ATR_CHANNEL_BREAKTHROUGH_PARAMS,
    CHOPPINESS_BREAKTHROUGH_PARAMS, BOX_BREAKTHROUGH_PARAMS,
    STATISTICAL_PARAMS
)

warnings.filterwarnings('ignore')


# ===================== 配置 =====================
class Config:
    BASE_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone"
    DATA_FILE = os.path.join(BASE_DIR, "Dataset", "BTC_USDT_1m.csv")

    # 输出：各写一张“宽表” parquet
    OUTPUT_DIR_FACTORS = os.path.join(BASE_DIR, "step3_data_categorical_dir_fixed.parquet")
    OUTPUT_VOL_FACTORS = os.path.join(BASE_DIR, "step3_data_categorical_vol_fixed.parquet")

    # 时间参数
    ANCHOR_START = "2020-03-15 00:00:00"   # UTC
    TRAINING_DAYS = 60
    UPDATE_DAYS = 7

    # 数据范围
    MAX_ROWS_TO_PROCESS = None
    DATA_START_DATE = "2020-01-01"
    DATA_END_DATE = "2025-10-31"

    # 进度/内存
    MEMORY_CLEANUP_INTERVAL = 10
    PROGRESS_LOG_INTERVAL = 5

    # 加权
    USE_EXPONENTIAL_DECAY = False
    DECAY_HALF_LIFE_HOURS = 24 * 7

    # 贝叶斯平滑
    BAYESIAN_PARAMS = {
        'dir': {'N_star': 1000, 'w_star': 0.6},
        'vol': {'N_star': 2000, 'w_star': 0.5}
    }

    # 类别过滤（仅保留生效键）
    CATEGORY_FILTERS = {
        'dir': {'min_count': 1000, 'min_ratio': 2e-4},
        'vol': {'min_count': 2000, 'min_ratio': 2e-4}
    }

    # 编码值裁剪
    CLIP_RANGE = (-5.0, 5.0)

    # 日志/压缩
    LOG_LEVEL = 'INFO'
    COMPRESSION = 'zstd'


logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(levelname)s:%(name)s:%(message)s'
)
logger = logging.getLogger(__name__)


# ===================== 工具函数 =====================
def parse_ts(s: str) -> pd.Timestamp:
    return pd.to_datetime(s, utc=True)

def bayes_s(N_star: float, w_star: float) -> float:
    # s = N_star * (1 - w_star) / w_star
    return float(N_star) * (1.0 - float(w_star)) / float(w_star)


# ===================== 数据 & 标签 =====================
class DataLoader:
    def __init__(self, path: str):
        self.path = path
        self.data: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        logger.info(f"Loading 1m BTC data from: {self.path}")
        if Config.MAX_ROWS_TO_PROCESS is not None:
            df = pd.read_csv(self.path, nrows=Config.MAX_ROWS_TO_PROCESS)
        else:
            df = pd.read_csv(self.path)

        df['datetime'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        df = df.set_index('datetime').sort_index()

        if Config.DATA_START_DATE:
            df = df[df.index >= pd.to_datetime(Config.DATA_START_DATE, utc=True)]
        if Config.DATA_END_DATE:
            df = df[df.index <= pd.to_datetime(Config.DATA_END_DATE, utc=True)]

        self.data = df[['open', 'high', 'low', 'close', 'volume']].copy()
        logger.info(f"Price range: {self.data.index[0]} → {self.data.index[-1]} (rows={len(self.data):,})")
        return self.data

    def labels(self) -> Dict[str, pd.Series]:
        if self.data is None:
            raise ValueError("Call load() first.")
        close = self.data['close']
        y_dir = np.log(close.shift(-1) / close)
        y_vol = y_dir ** 2  # 不做 winsorization
        return {'y_dir': y_dir, 'y_vol': y_vol}


# ===================== 类别信号生成 =====================
class CategoricalSignalGenerator:
    def __init__(self, price: pd.DataFrame):
        self.price = price
        self.close = price['close']
        self.high = price['high']
        self.low = price['low']

    def generate(self) -> Dict[str, pd.Series]:
        sigs: Dict[str, pd.Series] = {}
        sigs.update(self._atr())
        sigs.update(self._bb())
        sigs.update(self._box())
        sigs.update(self._chop())
        sigs.update(self._dc())
        sigs.update(self._fractals())
        sigs.update(self._kc())
        sigs.update(self._sc())
        logger.info(f"Generated {len(sigs)} categorical signals.")
        return sigs

    @staticmethod
    def _to_cat(signal: pd.Series, name: str) -> pd.Series:
        # 0: Inside, >0: Above, <0: Below
        conds = [signal == 0, signal > 0, signal < 0]
        choices = ['Inside', 'Above', 'Below']
        return pd.Series(np.select(conds, choices, default='Inside'),
                         index=signal.index, name=name)

    def _atr(self) -> Dict[str, pd.Series]:
        out = {}
        for i, (period, mult) in enumerate(ATR_CHANNEL_BREAKTHROUGH_PARAMS):
            for side in ['upper', 'lower', 'both']:
                try:
                    sig = atr_channel_breakthrough(self.close, self.high, self.low, period, mult, side)
                    key = f"ATR_Breakthrough_{side.title()}_{i+1}"
                    out[key] = self._to_cat(sig, key)
                except Exception as e:
                    logger.warning(f"ATR fail ({side} #{i+1}): {e}")
        return out

    def _bb(self) -> Dict[str, pd.Series]:
        out = {}
        for i, (period, nstd) in enumerate(BOLLINGER_BREAKTHROUGH_PARAMS):
            for side in ['upper', 'lower', 'both']:
                try:
                    sig = bollinger_breakthrough(self.close, period, nstd, side)
                    key = f"BB_Breakthrough_{side.title()}_{i+1}"
                    out[key] = self._to_cat(sig, key)
                except Exception as e:
                    logger.warning(f"BB fail ({side} #{i+1}): {e}")
        return out

    def _box(self) -> Dict[str, pd.Series]:
        out = {}
        for period in BOX_BREAKTHROUGH_PARAMS:
            try:
                sig = box_breakthrough(self.close, self.high, self.low, period)
                key = f"Box_Breakthrough_{period}"
                out[key] = self._to_cat(sig, key)
            except Exception as e:
                logger.warning(f"Box fail (p={period}): {e}")
        return out

    def _chop(self) -> Dict[str, pd.Series]:
        out = {}
        periods = CHOPPINESS_BREAKTHROUGH_PARAMS['periods']
        t_th = CHOPPINESS_BREAKTHROUGH_PARAMS['trend_threshold']
        s_th = CHOPPINESS_BREAKTHROUGH_PARAMS['sideways_threshold']
        for p in periods:
            try:
                trend_sig, side_sig = choppiness_breakthrough(self.high, self.low, self.close, p, t_th, s_th)
                out[f"Choppiness_Breakthrough_Trend_{p}"] = self._to_cat(trend_sig, f"Choppiness_Breakthrough_Trend_{p}")
                out[f"Choppiness_Breakthrough_Sideways_{p}"] = self._to_cat(side_sig, f"Choppiness_Breakthrough_Sideways_{p}")
            except Exception as e:
                logger.warning(f"Chop fail (p={p}): {e}")
        return out

    def _dc(self) -> Dict[str, pd.Series]:
        out = {}
        for i, period in enumerate(DONCHIAN_BREAKTHROUGH_PARAMS):
            for side in ['upper', 'lower', 'both']:
                try:
                    sig = donchian_breakthrough(self.close, self.high, self.low, period, side)
                    key = f"DC_Breakthrough_{side.title()}_{i+1}"
                    out[key] = self._to_cat(sig, key)
                except Exception as e:
                    logger.warning(f"DC fail ({side} #{i+1}): {e}")
        return out

    def _fractals(self) -> Dict[str, pd.Series]:
        out = {}
        try:
            up, down = FactorUtils.calculate_fractals(self.high, self.low, window=5)
            up = up.shift(2)    # 避免未来信息（5-bar fractal 需 2 根确认）
            down = down.shift(2)
            out["Fractals_Up"] = up.map({0: "No_Fractal", 1: "Up_Fractal"})
            out["Fractals_Down"] = down.map({0: "No_Fractal", 1: "Down_Fractal"})
        except Exception as e:
            logger.warning(f"Fractals fail: {e}")
        return out

    def _kc(self) -> Dict[str, pd.Series]:
        out = {}
        for i, (period, mult) in enumerate(KELTNER_BREAKTHROUGH_PARAMS):
            for side in ['upper', 'lower', 'both']:
                try:
                    sig = keltner_breakthrough(self.close, self.high, self.low, period, mult, side)
                    key = f"KC_Breakthrough_{side.title()}_{i+1}"
                    out[key] = self._to_cat(sig, key)
                except Exception as e:
                    logger.warning(f"KC fail ({side} #{i+1}): {e}")
        return out

    def _sc(self) -> Dict[str, pd.Series]:
        out = {}
        for window in STATISTICAL_PARAMS['Sign_Change']:
            try:
                r = self.close.pct_change()
                sc_rate = FactorUtils.calculate_sign_change_rate(r, window)  # 0~1
                conditions = [
                    sc_rate < 0.3,
                    (sc_rate >= 0.3) & (sc_rate < 0.7),
                    sc_rate >= 0.7
                ]
                choices = ['SC_FreqChange', 'SC_ModChange', 'SC_RareChange']
                key = f"Sign_Change_{window}"
                out[key] = pd.Series(np.select(conditions, choices, default='SC_ModChange'),
                                     index=sc_rate.index, name=key).fillna('SC_ModChange')
            except Exception as e:
                logger.warning(f"Sign_Change fail (w={window}): {e}")
        return out


# ===================== Rolling Target Encoding =====================
class RollingTargetEncoder:
    def __init__(self,
                 method: str = 'uniform',
                 half_life_hours: float = 24 * 7,
                 bayes_cfg: Dict = None,
                 cat_filters: Dict = None):
        self.method = method
        self.half_life_hours = half_life_hours
        self.bayes_cfg = bayes_cfg or Config.BAYESIAN_PARAMS
        self.cat_filters = cat_filters or Config.CATEGORY_FILTERS

        if self.method == 'exponential':
            self.decay_lambda = np.log(2.0) / float(self.half_life_hours)

        # 预计算 s
        self.s_param = {
            k: bayes_s(v['N_star'], v['w_star']) for k, v in self.bayes_cfg.items()
        }

        logger.info(f"TargetEncoder: method={self.method}, half_life={self.half_life_hours}h")
        logger.info(f"Bayesian s params: {self.s_param}")

    def fit_transform(self,
                      cat_sigs: Dict[str, pd.Series],
                      labels: Dict[str, pd.Series],
                      start_time: pd.Timestamp,
                      training_days: int,
                      update_days: int) -> Dict[str, pd.Series]:
        encoded: Dict[str, pd.Series] = {}
        total = len(cat_sigs) * 2
        n = 0

        for lbl in ['dir', 'vol']:
            y = labels[f'y_{lbl}']
            for name, cats in cat_sigs.items():
                n += 1
                factor_name = f"{name}_{lbl}"
                if n % Config.PROGRESS_LOG_INTERVAL == 0 or n <= 5:
                    logger.info(f"[{n}/{total}] Encoding {factor_name}")
                try:
                    encoded[factor_name] = self._encode_one(
                        cats, y, factor_name, start_time,
                        training_days, update_days, lbl
                    )
                except Exception as e:
                    logger.error(f"Encoding failed ({factor_name}): {e}")
                    # 兜底：按分钟网格填 0
                    idx = pd.date_range(start=start_time, end=y.index[-1], freq='min', tz='UTC')
                    encoded[factor_name] = pd.Series(0.0, index=idx, name=factor_name)

                if n % Config.MEMORY_CLEANUP_INTERVAL == 0:
                    gc.collect()

        logger.info(f"Encoded total factors: {len(encoded)}")
        return encoded

    def _encode_one(self, s_cat: pd.Series, y: pd.Series,
                    fname: str, start_time: pd.Timestamp,
                    training_days: int, update_days: int, lbl: str) -> pd.Series:

        # 对齐
        common = s_cat.index.intersection(y.index)
        s = s_cat.reindex(common)
        t = y.reindex(common)
        mask = s.notna() & t.notna()
        s, t = s[mask], t[mask]
        if len(s) == 0:
            idx = pd.date_range(start=start_time, end=y.index[-1], freq='min', tz='UTC')
            return pd.Series(0.0, index=idx, name=fname)

        # 输出索引（分钟网格）
        end_eff = min(s.index[-1], pd.to_datetime(Config.DATA_END_DATE, utc=True))
        out_idx = pd.date_range(start=start_time, end=end_eff, freq='min', tz='UTC')
        out = pd.Series(np.nan, index=out_idx, name=fname)

        train_delta = timedelta(days=training_days)
        upd_delta = timedelta(days=update_days)
        anchor = start_time

        # 统计容器
        stats = defaultdict(lambda: {'N': 0.0, 'S': 0.0, 'W2': 0.0})
        first = True

        while anchor <= s.index[-1]:
            win_start = anchor - train_delta
            win_end = anchor

            if self.method == 'uniform':
                stats = self._upd_uniform(s, t, win_start, win_end, stats, upd_delta, first)
            else:
                stats = self._upd_exp(s, t, win_start, win_end, stats, anchor, upd_delta, first)
            first = False

            # 过滤类别
            filtered = self._filter(stats, lbl)

            # 类均值（贝叶斯平滑）
            means = self._bayes_means(filtered, lbl)

            # 冻结标准化参数
            mu, sigma = self._frozen_std(means, filtered)

            # === 应用期：向量化、索引对齐赋值，杜绝长度不匹配 ===
            apply_start = anchor + pd.Timedelta(minutes=1)
            apply_end = min(anchor + upd_delta, s.index[-1])
            if apply_start <= apply_end:
                period_mask = (s.index > apply_start) & (s.index <= apply_end)
                if period_mask.any():
                    cats_period = s[period_mask]

                    # 映射到类别均值（不存在则用 __OTHER__，仍无则 NaN→0）
                    other_val = means.get('__OTHER__', np.nan)
                    vals = cats_period.map(lambda c: means.get(c, other_val))

                    # 冻结标准化
                    vals = (vals - mu) / (sigma if sigma > 1e-12 else np.inf)
                    vals = vals.replace([np.inf, -np.inf], 0.0).fillna(0.0)
                    vals = vals.clip(*Config.CLIP_RANGE).astype('float32')

                    # 与 out 索引求交集后再写入（两边索引一致，长度绝对匹配）
                    common_idx = vals.index.intersection(out.index)
                    if len(common_idx) > 0:
                        out.loc[common_idx] = vals.loc[common_idx]

            anchor += upd_delta

        return out.ffill().fillna(0.0).clip(*Config.CLIP_RANGE)

    # ---- 统计更新（uniform / exponential） ----
    def _upd_uniform(self, s: pd.Series, y: pd.Series,
                     t_start: pd.Timestamp, t_end: pd.Timestamp,
                     cur: Dict, upd: timedelta, first: bool) -> Dict:
        if first or not cur:
            new = defaultdict(lambda: {'N': 0.0, 'S': 0.0, 'W2': 0.0})
            m = (s.index >= t_start) & (s.index < t_end)
            if m.any():
                s_win, y_win = s[m], y[m]
                for cat in s_win.unique():
                    sel = (s_win == cat)
                    n = float(sel.sum())
                    S = float(y_win[sel].sum())
                    new[cat]['N'] = n
                    new[cat]['S'] = S
                    new[cat]['W2'] = n  # uniform -> Σw^2 = N
            return new

        updated = defaultdict(lambda: {'N': 0.0, 'S': 0.0, 'W2': 0.0})
        for c, st in cur.items():
            updated[c] = {'N': st['N'], 'S': st['S'], 'W2': st['W2']}

        # 移除旧块 [t_start - upd, t_start)
        rem_start, rem_end = t_start - upd, t_start
        mrem = (s.index >= rem_start) & (s.index < rem_end)
        if mrem.any():
            s_rem, y_rem = s[mrem], y[mrem]
            for cat in s_rem.unique():
                sel = (s_rem == cat)
                n = float(sel.sum())
                S = float(y_rem[sel].sum())
                if cat in updated:
                    updated[cat]['N'] = max(0.0, updated[cat]['N'] - n)
                    updated[cat]['S'] -= S
                    updated[cat]['W2'] = max(0.0, updated[cat]['W2'] - n)

        # 增加新块 [t_end - upd, t_end)
        add_start, add_end = t_end - upd, t_end
        madd = (s.index >= add_start) & (s.index < add_end)
        if madd.any():
            s_add, y_add = s[madd], y[madd]
            for cat in s_add.unique():
                sel = (s_add == cat)
                n = float(sel.sum())
                S = float(y_add[sel].sum())
                updated[cat]['N'] += n
                updated[cat]['S'] += S
                updated[cat]['W2'] += n

        return {c: st for c, st in updated.items() if st['N'] > 0.0}

    def _upd_exp(self, s: pd.Series, y: pd.Series,
                 t_start: pd.Timestamp, t_end: pd.Timestamp,
                 cur: Dict, anchor: pd.Timestamp, upd: timedelta, first: bool) -> Dict:
        if first or not cur:
            new = defaultdict(lambda: {'N': 0.0, 'S': 0.0, 'W2': 0.0})
            m = (s.index >= t_start) & (s.index < t_end)
            if m.any():
                s_win, y_win = s[m], y[m]
                t_win = s_win.index
                hours = (anchor - t_win).total_seconds() / 3600.0
                w = np.exp(-self.decay_lambda * hours)
                for cat in s_win.unique():
                    sel = (s_win == cat)
                    wc = w[sel]
                    yc = y_win[sel].values
                    new[cat]['N'] = float(wc.sum())
                    new[cat]['S'] = float((yc * wc).sum())
                    new[cat]['W2'] = float((wc ** 2).sum())
            return new

        updated = defaultdict(lambda: {'N': 0.0, 'S': 0.0, 'W2': 0.0})
        hours = upd.total_seconds() / 3600.0
        decay = float(np.exp(-self.decay_lambda * hours))
        decay2 = decay * decay
        for c, st in cur.items():
            updated[c]['N'] = st['N'] * decay
            updated[c]['S'] = st['S'] * decay
            updated[c]['W2'] = st['W2'] * decay2

        add_start, add_end = t_end - upd, t_end
        madd = (s.index >= add_start) & (s.index < add_end)
        if madd.any():
            s_add, y_add = s[madd], y[madd]
            t_add = s_add.index
            hours_add = (anchor - t_add).total_seconds() / 3600.0
            w = np.exp(-self.decay_lambda * hours_add)
            for cat in s_add.unique():
                sel = (s_add == cat)
                wc = w[sel]
                yc = y_add[sel].values
                updated[cat]['N'] += float(wc.sum())
                updated[cat]['S'] += float((yc * wc).sum())
                updated[cat]['W2'] += float((wc ** 2).sum())

        eps = 1e-8
        return {c: st for c, st in updated.items() if st['N'] > eps}

    # ---- 过滤 / 平滑 / 标准化 ----
    def _filter(self, stats: Dict, lbl: str) -> Dict:
        if not stats:
            return {}
        f = self.cat_filters[lbl]
        min_count = float(f['min_count'])
        min_ratio = float(f['min_ratio'])

        if self.method == 'exponential':
            # N_eff = (Σw)^2 / Σ(w^2)
            N_eff_map = {c: (st['N'] ** 2) / max(st['W2'], 1e-12) for c, st in stats.items()}
            total_eff = sum(N_eff_map.values())
            out, other = {}, {'N': 0.0, 'S': 0.0, 'W2': 0.0}
            for c, st in stats.items():
                N_eff = N_eff_map[c]
                ratio_eff = (N_eff / total_eff) if total_eff > 0 else 0.0
                if (N_eff >= min_count) and (ratio_eff >= min_ratio):
                    out[c] = st
                else:
                    other['N'] += st['N']; other['S'] += st['S']; other['W2'] += st['W2']
            if other['N'] > 0.0:
                out['__OTHER__'] = other
            return out

        total_N = sum(st['N'] for st in stats.values())
        out, other = {}, {'N': 0.0, 'S': 0.0, 'W2': 0.0}
        for c, st in stats.items():
            ratio = (st['N'] / total_N) if total_N > 0 else 0.0
            if (st['N'] >= min_count) and (ratio >= min_ratio):
                out[c] = st
            else:
                other['N'] += st['N']; other['S'] += st['S']; other['W2'] += st['W2']
        if other['N'] > 0.0:
            out['__OTHER__'] = other
        return out

    def _bayes_means(self, stats: Dict, lbl: str) -> Dict[str, float]:
        if not stats:
            return {}
        total_S = sum(st['S'] for st in stats.values())
        total_N = sum(st['N'] for st in stats.values())
        if total_N <= 0:
            return {}
        g = total_S / total_N
        s = self.s_param[lbl]
        return {c: (st['S'] + s * g) / (st['N'] + s) for c, st in stats.items()}

    @staticmethod
    def _frozen_std(means: Dict[str, float], stats: Dict) -> Tuple[float, float]:
        if not means or not stats:
            return 0.0, 1.0
        w = np.array([stats[c]['N'] for c in means.keys()], dtype=float)
        v = np.array([means[c] for c in means.keys()], dtype=float)
        W = w.sum()
        if W <= 0:
            return 0.0, 1.0
        mu = float((w * v).sum() / W)
        var = float((w * (v - mu) ** 2).sum() / W)
        sigma = float(np.sqrt(max(var, 1e-12)))
        return mu, sigma


# ===================== Builder & Save（宽表） =====================
class CategoricalFactorBuilder:
    def __init__(self, cfg: Config = None):
        self.cfg = cfg or Config()
        self.loader: Optional[DataLoader] = None
        self.signals: Optional[CategoricalSignalGenerator] = None
        self.encoder: Optional[RollingTargetEncoder] = None
        self.price: Optional[pd.DataFrame] = None

    def run(self):
        logger.info("=== STEP3: Categorical Factor Reconstruction (BTC only) ===")
        logger.info(f"Time target: {self.cfg.ANCHOR_START} → {self.cfg.DATA_END_DATE}")

        self.loader = DataLoader(self.cfg.DATA_FILE)
        self.price = self.loader.load()
        labels = self.loader.labels()

        self.signals = CategoricalSignalGenerator(self.price)
        cat_sigs = self.signals.generate()

        method = 'exponential' if self.cfg.USE_EXPONENTIAL_DECAY else 'uniform'
        self.encoder = RollingTargetEncoder(method,
                                            self.cfg.DECAY_HALF_LIFE_HOURS,
                                            self.cfg.BAYESIAN_PARAMS,
                                            self.cfg.CATEGORY_FILTERS)

        start_time = parse_ts(self.cfg.ANCHOR_START)
        encoded = self.encoder.fit_transform(
            cat_sigs, labels, start_time,
            self.cfg.TRAINING_DAYS, self.cfg.UPDATE_DAYS
        )

        dir_f = {k: v for k, v in encoded.items() if k.endswith('_dir')}
        vol_f = {k: v for k, v in encoded.items() if k.endswith('_vol')}
        logger.info(f"Encoded factors: dir={len(dir_f)}, vol={len(vol_f)}, total={len(encoded)}")

        self._save_wide(dir_f, self.cfg.OUTPUT_DIR_FACTORS, group="direction")
        self._save_wide(vol_f, self.cfg.OUTPUT_VOL_FACTORS, group="volatility")
        logger.info("Done.")

    def _common_index(self, start_time: pd.Timestamp) -> pd.DatetimeIndex:
        end_time = pd.to_datetime(self.cfg.DATA_END_DATE, utc=True)
        idx = self.price.index
        grid = idx[(idx >= start_time) & (idx <= end_time)]
        return pd.DatetimeIndex(grid).unique().sort_values()

    def _save_wide(self, factors: Dict[str, pd.Series], path: str, group: str):
        if not factors:
            logger.warning(f"No factors to save for group: {group}")
            return

        start_time = parse_ts(self.cfg.ANCHOR_START)
        common_idx = self._common_index(start_time)
        logger.info(f"[{group}] rows={len(common_idx):,}")

        cols = {name: ser.reindex(common_idx).astype('float32') for name, ser in factors.items()}
        wide = pd.DataFrame(cols, index=common_idx).reset_index().rename(columns={'index': 'datetime'})
        os.makedirs(os.path.dirname(path), exist_ok=True)
        wide.to_parquet(path, index=False, engine='pyarrow', compression=self.cfg.COMPRESSION)

        size_mb = os.path.getsize(path) / (1024 * 1024)
        miss_pct = float(wide.drop(columns=['datetime']).isna().values.mean() * 100.0)
        logger.info(f"[{group}] Saved → {path} ({size_mb:.1f} MB), missing={miss_pct:.2f}%")

        del wide
        gc.collect()


# ===================== CLI =====================
def main():
    parser = argparse.ArgumentParser(
        description='Rebuild categorical factors (BTC-only) with rolling TE; save as wide parquet tables.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--use-decay', action='store_true', help='Use exponential decay weighting')
    parser.add_argument('--decay-hours', type=float, default=24*7, help='Half-life (hours) for exponential weighting')
    parser.add_argument('--output-dir', type=str, help='Override output directory')
    parser.add_argument('--training-days', type=int, default=60)
    parser.add_argument('--update-days', type=int, default=7)
    parser.add_argument('--max-rows', type=int)
    parser.add_argument('--start-date', type=str, default="2020-01-01")
    parser.add_argument('--end-date', type=str, default="2025-10-31")
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], default='INFO')
    args = parser.parse_args()

    if args.use_decay:
        Config.USE_EXPONENTIAL_DECAY = True
        Config.DECAY_HALF_LIFE_HOURS = args.decay_hours
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        Config.OUTPUT_DIR_FACTORS = os.path.join(args.output_dir, "step3_data_categorical_dir_fixed.parquet")
        Config.OUTPUT_VOL_FACTORS = os.path.join(args.output_dir, "step3_data_categorical_vol_fixed.parquet")
    if args.training_days:
        Config.TRAINING_DAYS = int(args.training_days)
    if args.update_days:
        Config.UPDATE_DAYS = int(args.update_days)
    if args.max_rows:
        Config.MAX_ROWS_TO_PROCESS = int(args.max_rows)
        logger.warning(f"Testing mode: limit rows to {args.max_rows}")
    if args.start_date:
        Config.DATA_START_DATE = args.start_date
    if args.end_date:
        Config.DATA_END_DATE = args.end_date

    logging.getLogger().setLevel(getattr(logging, args.log_level))

    logger.info("============================================================")
    logger.info("STEP3 CONFIG")
    logger.info("============================================================")
    logger.info(f"use_decay={Config.USE_EXPONENTIAL_DECAY}, half_life={Config.DECAY_HALF_LIFE_HOURS}h")
    logger.info(f"training_days={Config.TRAINING_DAYS}, update_days={Config.UPDATE_DAYS}")
    logger.info(f"range={Config.DATA_START_DATE} → {Config.DATA_END_DATE}")
    if args.max_rows:
        logger.info(f"max_rows={Config.MAX_ROWS_TO_PROCESS}")
    logger.info("=" * 60)

    # Run
    builder = CategoricalFactorBuilder(Config)
    builder.run()
    logger.info("✅ Completed step3 categorical factor pipeline.")

if __name__ == "__main__":
    main()