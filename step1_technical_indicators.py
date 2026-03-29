# -*- coding: utf-8 -*-
"""
step1_technical_indicators.py

封装技术指标与因子计算的统一入口：
- 提供基础指标（SMA/EMA/STD/Bollinger等）以保持向后兼容
- 新增 11 类指标（Money Flow Ratio、RVOL/VROC/Volume Z/CV、Taker B/S、
  Dev_MA、Slope_MA、ER/SC、Box Ratio、Fractals(事件→指数衰减)、
  Regression Channel Deviation、VWAP/相对VWAP偏离）

说明：
- 所有 rolling/回归/事件衰减均仅使用“过去窗口”，避免未来数据泄露
- 仅依赖 pandas/numpy 与 step1_factor_utils 中的原子函数
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import pandas as pd
import numpy as np

# —— 从工具模块导入原子函数（上一条消息已给出完整实现） ——
from step1_factor_utils import (
    # 标准化/安全
    safe_divide, zscore_clip, exp_decay_asof,

    # 量能
    money_flow_ratio as _mfr,
    rvol as _rvol,
    vroc as _vroc,
    vol_zscore as _vol_z,
    volume_cv as _vol_cv,
    taker_bs_ratio as _taker_bs,

    # 均线派生
    ma as _ma,
    dev_from_ma as _dev_ma,
    slope_of_ma as _slope_ma,

    # KAMA
    efficiency_ratio as _er,
    kama_smoothing_constant as _sc,

    # 形态/通道
    box_ratio as _box_ratio,
    fractal_event as _fractal_event,
    rolling_regression_channel_deviation as _reg_chan_dev,

    # VWAP
    rolling_vwap as _rolling_vwap,
    session_vwap as _session_vwap,
    rel_vwap_dev as _rel_vwap_dev,
)


# ============================ 核心封装类 ============================

@dataclass
class ColumnMap:
    open: str = "open"
    high: str = "high"
    low: str = "low"
    close: str = "close"
    volume: str = "volume"


class TechnicalIndicators:
    """
    统一封装对 DataFrame 的技术指标计算。
    要求 df 至少包含：open/high/low/close/volume（大小写或首字母大写会自动兼容）。
    """

    def __init__(self, df: pd.DataFrame, colmap: Optional[ColumnMap] = None):
        self.df = df.copy()

        # 尽量兼容大小写/常见命名
        cols = {c.lower(): c for c in df.columns}
        def pick(*names):
            for n in names:
                if n in cols:
                    return cols[n]
            return None

        self.colmap = colmap or ColumnMap(
            open=pick("open", "o", "Open"),
            high=pick("high", "h", "High"),
            low=pick("low", "l", "Low"),
            close=pick("close", "c", "Close"),
            volume=pick("volume", "vol", "Volume", "Volume_(BTC)",
                       "Volume_USDT"),
        )

        # 基本校验
        missing = [k for k, v in vars(self.colmap).items() if v is None]
        if missing:
            raise ValueError(f"缺少必要列：{missing}，当前列：{list(df.columns)}")

        # 直接引用常用序列
        self.open   = self.df[self.colmap.open].astype(float)
        self.high   = self.df[self.colmap.high].astype(float)
        self.low    = self.df[self.colmap.low].astype(float)
        self.close  = self.df[self.colmap.close].astype(float)
        self.volume = self.df[self.colmap.volume].astype(float)

        # 索引建议为 DatetimeIndex（VWAP/事件衰减在此情况下最稳）
        # 若不是 DatetimeIndex，工具函数内部会尽力转换。
        self.index = self.df.index

    # ------------------ 保持向后兼容的一些基础指标 ------------------

    def sma(self, window: int) -> pd.Series:
        """简单移动平均"""
        return _ma(self.close, window, ma_type="SMA")

    def ema(self, span: int) -> pd.Series:
        """指数移动平均（用 span 表示窗口近似规模）"""
        return _ma(self.close, span, ma_type="EMA")
    
    def wma(self, window: int) -> pd.Series:
        """加权移动平均"""
        return _ma(self.close, window, ma_type="WMA")
    
    def vwma(self, window: int) -> pd.Series:
        """成交量加权移动平均"""
        try:
            weights = self.volume.rolling(window)
            weighted_price = (self.close * self.volume).rolling(window).sum()
            weight_sum = self.volume.rolling(window).sum()
            return safe_divide(weighted_price, weight_sum, default_value=self.close)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def hma(self, window: int) -> pd.Series:
        """Hull移动平均"""
        try:
            half_window = window // 2
            sqrt_window = int(window ** 0.5)
            wma_half = self._wma_base(self.close, half_window)
            wma_full = self._wma_base(self.close, window)
            raw_hma = 2 * wma_half - wma_full
            return self._wma_base(raw_hma, sqrt_window)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def _wma_base(self, series: pd.Series, window: int) -> pd.Series:
        """WMA基础计算"""
        try:
            weights = pd.Series(range(1, window + 1), dtype=float)
            return series.rolling(window).apply(
                lambda x: (x * weights).sum() / weights.sum(), raw=True
            )
        except Exception:
            return pd.Series(index=series.index, dtype=float)
    
    def dema(self, window: int) -> pd.Series:
        """双指数移动平均"""
        try:
            ema1 = self.close.ewm(span=window).mean()
            ema2 = ema1.ewm(span=window).mean()
            return 2 * ema1 - ema2
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def tema(self, window: int) -> pd.Series:
        """三指数移动平均"""
        try:
            ema1 = self.close.ewm(span=window).mean()
            ema2 = ema1.ewm(span=window).mean()
            ema3 = ema2.ewm(span=window).mean()
            return 3 * ema1 - 3 * ema2 + ema3
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def kama(self, window: int, fast_sc: int = 2, slow_sc: int = 30) -> pd.Series:
        """考夫曼自适应移动平均"""
        try:
            # 计算效率比
            direction = abs(self.close - self.close.shift(window))
            volatility = abs(self.close.diff()).rolling(window).sum()
            er = safe_divide(direction, volatility, default_value=0.0)
            
            # 计算平滑常数
            fastest_sc = 2.0 / (fast_sc + 1)
            slowest_sc = 2.0 / (slow_sc + 1)
            sc = (er * (fastest_sc - slowest_sc) + slowest_sc) ** 2
            
            # 计算KAMA
            kama = pd.Series(index=self.close.index, dtype=float)
            kama.iloc[0] = self.close.iloc[0]
            
            for i in range(1, len(self.close)):
                kama.iloc[i] = kama.iloc[i-1] + sc.iloc[i] * (self.close.iloc[i] - kama.iloc[i-1])
            
            return kama
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)

    def std(self, window: int) -> pd.Series:
        """滚动标准差"""
        return self.close.rolling(window).std()

    def bollinger(self, window: int, nstd: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """布林带：中轨=MA，上下轨=MA±nstd*STD"""
        mid = self.sma(window)
        sd = self.std(window)
        upper = mid + nstd * sd
        lower = mid - nstd * sd
        return lower, mid, upper
    
    def rsi(self, window: int = 14) -> pd.Series:
        """相对强弱指数"""
        try:
            delta = self.close.diff()
            gain = delta.where(delta > 0, 0)
            loss = -delta.where(delta < 0, 0)
            avg_gain = gain.rolling(window).mean()
            avg_loss = loss.rolling(window).mean()
            rs = safe_divide(avg_gain, avg_loss, default_value=1.0)
            return 100 - (100 / (1 + rs))
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def roc(self, window: int) -> pd.Series:
        """变化率指标"""
        try:
            return ((self.close - self.close.shift(window)) / self.close.shift(window)) * 100
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def cci(self, window: int = 20) -> pd.Series:
        """商品通道指数"""
        try:
            tp = (self.high + self.low + self.close) / 3  # typical price
            ma = tp.rolling(window).mean()
            mad = tp.rolling(window).apply(lambda x: abs(x - x.mean()).mean())
            return safe_divide(tp - ma, 0.015 * mad, default_value=0.0)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def atr(self, window: int = 14) -> pd.Series:
        """平均真实范围"""
        try:
            tr1 = self.high - self.low
            tr2 = abs(self.high - self.close.shift(1))
            tr3 = abs(self.low - self.close.shift(1))
            true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            return true_range.rolling(window).mean()
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD指标"""
        try:
            ema_fast = self.close.ewm(span=fast).mean()
            ema_slow = self.close.ewm(span=slow).mean()
            macd_line = ema_fast - ema_slow
            signal_line = macd_line.ewm(span=signal).mean()
            histogram = macd_line - signal_line
            return macd_line, signal_line, histogram
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series, null_series
    
    def bbands(self, window: int = 20, std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """布林带（别名）"""
        return self.bollinger(window, std_dev)
    
    def keltner(self, window: int = 20, atr_mult: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """肯特纳通道"""
        try:
            mid = self.close.ewm(span=window).mean()
            atr_val = self.atr(window)
            upper = mid + atr_mult * atr_val
            lower = mid - atr_mult * atr_val
            return lower, mid, upper
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series, null_series
    
    def donchian(self, window: int = 20) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """唐奇安通道"""
        try:
            upper = self.high.rolling(window).max()
            lower = self.low.rolling(window).min()
            mid = (upper + lower) / 2
            return lower, mid, upper
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series, null_series
    
    # 通道指标别名方法
    def bollinger_bands(self, window: int = 20, std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """布林带（别名）"""
        return self.bollinger(window, std_dev)
    
    def keltner_channel(self, window: int = 20, atr_mult: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """肯特纳通道（别名）"""
        return self.keltner(window, atr_mult)
    
    def donchian_channel(self, window: int = 20) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """唐奇安通道（别名）"""
        return self.donchian(window)
    
    def stochastic(self, k_window: int = 14, d_window: int = 3) -> Tuple[pd.Series, pd.Series]:
        """随机振荡器"""
        try:
            lowest_low = self.low.rolling(k_window).min()
            highest_high = self.high.rolling(k_window).max()
            k_percent = safe_divide(
                (self.close - lowest_low) * 100, 
                (highest_high - lowest_low), 
                default_value=50.0
            )
            d_percent = k_percent.rolling(d_window).mean()
            return k_percent, d_percent
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series
    
    def williams_r(self, window: int = 14) -> pd.Series:
        """威廉指标"""
        try:
            highest_high = self.high.rolling(window).max()
            lowest_low = self.low.rolling(window).min()
            return safe_divide(
                (highest_high - self.close) * (-100),
                (highest_high - lowest_low),
                default_value=-50.0
            )
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def stoch_rsi(self, window: int = 14, k_window: int = 3, d_window: int = 3) -> Tuple[pd.Series, pd.Series]:
        """随机RSI"""
        try:
            rsi_values = self.rsi(window)
            lowest_rsi = rsi_values.rolling(window).min()
            highest_rsi = rsi_values.rolling(window).max()
            k_percent = safe_divide(
                (rsi_values - lowest_rsi) * 100, 
                (highest_rsi - lowest_rsi), 
                default_value=50.0
            )
            d_percent = k_percent.rolling(d_window).mean()
            return k_percent, d_percent
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series
    
    def cmo(self, window: int = 14) -> pd.Series:
        """钱德动量振荡器"""
        try:
            price_change = self.close.diff()
            gains = price_change.where(price_change > 0, 0)
            losses = price_change.where(price_change < 0, 0).abs()
            
            sum_gains = gains.rolling(window).sum()
            sum_losses = losses.rolling(window).sum()
            
            return safe_divide(
                (sum_gains - sum_losses) * 100,
                (sum_gains + sum_losses),
                default_value=0.0
            )
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def tsi(self, window1: int = 25, window2: int = 13) -> pd.Series:
        """真实强度指数"""
        try:
            price_change = self.close.diff()
            
            # 双重平滑
            pc_smooth1 = price_change.ewm(span=window1).mean()
            pc_smooth2 = pc_smooth1.ewm(span=window2).mean()
            
            abs_pc_smooth1 = price_change.abs().ewm(span=window1).mean()
            abs_pc_smooth2 = abs_pc_smooth1.ewm(span=window2).mean()
            
            return safe_divide(pc_smooth2 * 100, abs_pc_smooth2, default_value=0.0)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def ultimate_oscillator(self, period1: int = 7, period2: int = 14, period3: int = 28) -> pd.Series:
        """终极振荡器"""
        try:
            # 计算买压和真实范围
            bp = self.close - pd.concat([self.low, self.close.shift(1)], axis=1).min(axis=1)
            tr1 = self.high - self.low
            tr2 = abs(self.high - self.close.shift(1))
            tr3 = abs(self.low - self.close.shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            
            # 计算三个周期的平均值
            avg1 = safe_divide(bp.rolling(period1).sum(), tr.rolling(period1).sum(), 1.0)
            avg2 = safe_divide(bp.rolling(period2).sum(), tr.rolling(period2).sum(), 1.0) 
            avg3 = safe_divide(bp.rolling(period3).sum(), tr.rolling(period3).sum(), 1.0)
            
            # 计算加权平均
            return ((4 * avg1) + (2 * avg2) + avg3) * 100 / 7
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def awesome_oscillator(self, period1: int = 5, period2: int = 34) -> pd.Series:
        """震荡指标"""
        try:
            median_price = (self.high + self.low) / 2
            sma_fast = median_price.rolling(period1).mean()
            sma_slow = median_price.rolling(period2).mean()
            return sma_fast - sma_slow
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def psy(self, window: int = 12) -> pd.Series:
        """心理线指标"""
        try:
            price_up = (self.close > self.close.shift(1)).astype(int)
            return price_up.rolling(window).mean() * 100
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)

    # ------------------------- 量能 / 资金流 -------------------------

    def money_flow_ratio(self, window: int) -> pd.Series:
        """资金流比率（≠MFI）"""
        return _mfr(self.high, self.low, self.close, self.volume, window)

    def rvol(self, window: int) -> pd.Series:
        """相对量能：V / MA(V, window)"""
        return _rvol(self.volume, window)

    def vroc(self, window: int) -> pd.Series:
        """量能变化率：V_t / V_{t-window} - 1"""
        return _vroc(self.volume, window)

    def vol_z(self, window: int) -> pd.Series:
        """量能 z-score"""
        return _vol_z(self.volume, window)

    def vol_cv(self, window: int) -> pd.Series:
        """量能变异系数：std/mean"""
        return _vol_cv(self.volume, window)

    def taker_bs(self, window: int) -> pd.Series:
        """
        吃单买卖比（近似）：
            sum(taker_buy_base) / sum(volume - taker_buy_base)
        需要 df 中存在 'taker_buy_base' 与 'volume'。
        缺少列时，返回全 NaN 的空序列（上层可据此跳过该因子）。
        """
        return _taker_bs(self.df, window)
    
    # 成交量指标补充
    def obv(self) -> pd.Series:
        """能量潮指标"""
        try:
            price_change = self.close.diff()
            volume_direction = np.where(price_change > 0, self.volume, 
                                      np.where(price_change < 0, -self.volume, 0))
            return pd.Series(volume_direction, index=self.close.index).cumsum()
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def mfi(self, window: int = 14) -> pd.Series:
        """资金流量指数"""
        try:
            typical_price = (self.high + self.low + self.close) / 3
            money_flow = typical_price * self.volume
            
            price_change = typical_price.diff()
            positive_mf = money_flow.where(price_change > 0, 0)
            negative_mf = money_flow.where(price_change < 0, 0)
            
            positive_sum = positive_mf.rolling(window).sum()
            negative_sum = negative_mf.rolling(window).sum()
            
            money_ratio = safe_divide(positive_sum, negative_sum, 1.0)
            return 100 - (100 / (1 + money_ratio))
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def force_index(self, window: int = 13) -> pd.Series:
        """力量指数"""
        try:
            price_change = self.close.diff()
            raw_fi = price_change * self.volume
            return raw_fi.ewm(span=window).mean()
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def ease_of_movement(self, window: int = 14) -> pd.Series:
        """简易波动指标"""
        try:
            distance_moved = ((self.high + self.low)/2).diff()
            box_height = safe_divide(self.volume, (self.high - self.low), 1.0)
            emv = safe_divide(distance_moved, box_height, 0.0)
            return emv.rolling(window).mean()
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def volume_rate(self, window: int = 26) -> pd.Series:
        """成交率"""
        try:
            price_change = self.close.diff()
            up_volume = self.volume.where(price_change > 0, 0)
            down_volume = self.volume.where(price_change < 0, 0)
            
            up_sum = up_volume.rolling(window).sum()
            down_sum = down_volume.rolling(window).sum()
            
            return safe_divide(up_sum, down_sum, 1.0)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def chaikin_oscillator(self, fast: int = 3, slow: int = 10) -> pd.Series:
        """佳庆振荡器"""
        try:
            # 计算ADL (Accumulation/Distribution Line)
            clv = safe_divide((self.close - self.low) - (self.high - self.close), 
                             self.high - self.low, 0.0)
            adl = (clv * self.volume).cumsum()
            
            # 计算振荡器
            fast_ema = adl.ewm(span=fast).mean()
            slow_ema = adl.ewm(span=slow).mean()
            
            return fast_ema - slow_ema
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def klinger_oscillator(self, fast: int = 34, slow: int = 55, signal: int = 13) -> Tuple[pd.Series, pd.Series]:
        """克林格振荡器"""
        try:
            # 计算真实成交量方向
            hlc = (self.high + self.low + self.close) / 3
            hlc_change = hlc.diff()
            volume_direction = np.where(hlc_change > 0, self.volume, -self.volume)
            volume_direction = pd.Series(volume_direction, index=self.close.index)
            
            # 计算KVO
            fast_ema = volume_direction.ewm(span=fast).mean()
            slow_ema = volume_direction.ewm(span=slow).mean()
            kvo = fast_ema - slow_ema
            
            # 信号线
            signal_line = kvo.ewm(span=signal).mean()
            
            return kvo, signal_line
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series

    # --------------------------- 均线派生 ---------------------------

    def dev_ma(self, window: int, ma_type: str = "SMA") -> pd.Series:
        """相对均线偏离：(C - MA) / MA"""
        return _dev_ma(self.close, window, ma_type=ma_type)

    def slope_ma(self, window: int, ma_type: str = "SMA") -> pd.Series:
        """
        均线斜率（相对斜率）：窗口内对 MA 做 OLS 斜率，并除以当前 MA（单位化）
        """
        return _slope_ma(self.close, window, ma_type=ma_type)

    # --------------------------- KAMA 相关 ---------------------------

    def er(self, window: int) -> pd.Series:
        """KAMA 的效率比 ER"""
        return _er(self.close, window)

    def sc(self, er_series: pd.Series, fast: int = 2, slow: int = 30) -> pd.Series:
        """KAMA 的平滑常数 SC（由 ER 推导）"""
        return _sc(er_series, fast=fast, slow=slow)

    # ------------------------- 趋势指标 --------------------------
    
    def adx(self, window: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """平均方向指数 (ADX, +DI, -DI)"""
        try:
            # 计算方向移动
            high_diff = self.high.diff()
            low_diff = self.low.diff()
            
            plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0)
            minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0)
            
            plus_dm = pd.Series(plus_dm, index=self.close.index)
            minus_dm = pd.Series(minus_dm, index=self.close.index)
            
            # 计算ATR
            atr_values = self.atr(window)
            
            # 计算方向指数
            plus_di = 100 * (plus_dm.rolling(window).mean() / atr_values)
            minus_di = 100 * (minus_dm.rolling(window).mean() / atr_values)
            
            # 计算ADX
            dx = safe_divide(abs(plus_di - minus_di), (plus_di + minus_di), 0.0) * 100
            adx_values = dx.rolling(window).mean()
            
            return adx_values, plus_di, minus_di
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series, null_series
    
    def trix(self, window: int = 14) -> pd.Series:
        """三重指数平滑移动平均"""
        try:
            ema1 = self.close.ewm(span=window).mean()
            ema2 = ema1.ewm(span=window).mean()
            ema3 = ema2.ewm(span=window).mean()
            return (ema3.diff() / ema3.shift(1)) * 10000
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def parabolic_sar(self, initial_af: float = 0.02, max_af: float = 0.2, af_step: float = 0.02) -> pd.Series:
        """抛物线SAR"""
        try:
            high_values = self.high.values
            low_values = self.low.values
            close_values = self.close.values
            
            sar = np.zeros(len(close_values))
            af = initial_af
            trend = 1  # 1 for uptrend, -1 for downtrend
            ep = high_values[0] if trend == 1 else low_values[0]  # Extreme Point
            sar[0] = low_values[0] if trend == 1 else high_values[0]
            
            for i in range(1, len(close_values)):
                # 计算SAR
                sar[i] = sar[i-1] + af * (ep - sar[i-1])
                
                # 检查趋势反转
                if trend == 1:  # 上升趋势
                    if low_values[i] <= sar[i]:
                        trend = -1
                        sar[i] = ep
                        ep = low_values[i]
                        af = initial_af
                    else:
                        if high_values[i] > ep:
                            ep = high_values[i]
                            af = min(af + af_step, max_af)
                        # 确保SAR不高于前两日低点
                        sar[i] = min(sar[i], low_values[i-1])
                        if i > 1:
                            sar[i] = min(sar[i], low_values[i-2])
                else:  # 下降趋势
                    if high_values[i] >= sar[i]:
                        trend = 1
                        sar[i] = ep
                        ep = high_values[i]
                        af = initial_af
                    else:
                        if low_values[i] < ep:
                            ep = low_values[i]
                            af = min(af + af_step, max_af)
                        # 确保SAR不低于前两日高点
                        sar[i] = max(sar[i], high_values[i-1])
                        if i > 1:
                            sar[i] = max(sar[i], high_values[i-2])
            
            return pd.Series(sar, index=self.close.index, dtype=np.float32)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def supertrend(self, window: int = 10, multiplier: float = 3.0) -> Tuple[pd.Series, pd.Series]:
        """超级趋势 (SuperTrend, Trend)"""
        try:
            # 计算基础线
            hl2 = (self.high + self.low) / 2
            atr_values = self.atr(window)
            
            upper_band = hl2 + (multiplier * atr_values)
            lower_band = hl2 - (multiplier * atr_values)
            
            supertrend = pd.Series(index=self.close.index, dtype=np.float32)
            trend = pd.Series(1, index=self.close.index, dtype=int)  # 1 for up, -1 for down
            
            # 初始化
            supertrend.iloc[0] = lower_band.iloc[0]
            
            for i in range(1, len(self.close)):
                # 计算最终上下带
                if upper_band.iloc[i] < upper_band.iloc[i-1] or self.close.iloc[i-1] > upper_band.iloc[i-1]:
                    final_upper = upper_band.iloc[i]
                else:
                    final_upper = upper_band.iloc[i-1]
                
                if lower_band.iloc[i] > lower_band.iloc[i-1] or self.close.iloc[i-1] < lower_band.iloc[i-1]:
                    final_lower = lower_band.iloc[i]
                else:
                    final_lower = lower_band.iloc[i-1]
                
                # 确定趋势
                if supertrend.iloc[i-1] == final_upper and self.close.iloc[i] <= final_upper:
                    supertrend.iloc[i] = final_upper
                elif supertrend.iloc[i-1] == final_upper and self.close.iloc[i] > final_upper:
                    supertrend.iloc[i] = final_lower
                elif supertrend.iloc[i-1] == final_lower and self.close.iloc[i] >= final_lower:
                    supertrend.iloc[i] = final_lower
                else:
                    supertrend.iloc[i] = final_upper
                
                # 设置趋势方向
                trend.iloc[i] = 1 if supertrend.iloc[i] == final_lower else -1
            
            return supertrend, trend
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series

    # ------------------------- 形态 / 通道 --------------------------

    def box_ratio(self, window: int) -> pd.Series:
        """
        箱体比率：箱体宽度 / 收盘价 std
          width = max(High, window) - min(Low, window)
          denom = std(Close, window)
        """
        return _box_ratio(self.close, self.high, self.low, window)

    def fractal_decay(self, left: int, right: int, halflife_min: int) -> pd.Series:
        """
        比尔·威廉姆斯分形事件 → 指数衰减成连续值：
          事件值：上分形 +1 / 下分形 -1 / 无 NaN
          事件在“可观测时刻”（右移 right）出现，然后以半衰期 halflife_min 衰减
        """
        events = _fractal_event(self.high, self.low, left=left, right=right)
        return exp_decay_asof(events, halflife_min=halflife_min)

    def reg_chan_dev(self, window: int) -> pd.Series:
        """
        回归通道偏离：窗口内对 close~time 做 OLS，返回末端点的标准化残差
        """
        return _reg_chan_dev(self.close, window)

    # --------------------------- VWAP 系列 --------------------------

    def vwap_rolling(self, window: int) -> pd.Series:
        """滚动 VWAP"""
        return _rolling_vwap(self.close, self.volume, window)

    def vwap_session(self, session: str = "day") -> pd.Series:
        """
        会话 VWAP：按“自然日”重置累计（索引建议 DatetimeIndex）
        """
        return _session_vwap(self.close, self.volume, session=session)

    def rel_vwap_dev_from(self, vwap_series: pd.Series) -> pd.Series:
        """相对 VWAP 偏离：(C - VWAP) / VWAP"""
        return _rel_vwap_dev(self.close, vwap_series)

    # ------------------------ 其他常见便捷接口 -----------------------

    def rolling(self, series: pd.Series, window: int, func: str = "mean") -> pd.Series:
        """通用滚动封装（便于上层快速测试）"""
        if func == "mean":
            return series.rolling(window).mean()
        if func == "std":
            return series.rolling(window).std()
        if func == "sum":
            return series.rolling(window).sum()
        if func == "min":
            return series.rolling(window).min()
        if func == "max":
            return series.rolling(window).max()
        raise ValueError(f"不支持的 func: {func}")

    # ------------------------- 突破型因子方法 -------------------------

    def bb_breakthrough(self, period: int, std_dev: float, 
                       breakthrough_type: str = 'both') -> pd.Series:
        """布林带突破型因子"""
        from step1_factor_utils import bollinger_breakthrough
        return bollinger_breakthrough(self.close, period, std_dev, breakthrough_type)

    def kc_breakthrough(self, period: int, atr_mult: float,
                       breakthrough_type: str = 'both') -> pd.Series:
        """肯特纳通道突破型因子"""
        from step1_factor_utils import keltner_breakthrough
        return keltner_breakthrough(self.close, self.high, self.low, 
                                   period, atr_mult, breakthrough_type)

    def dc_breakthrough(self, period: int, breakthrough_type: str = 'both') -> pd.Series:
        """唐奇安通道突破型因子"""
        from step1_factor_utils import donchian_breakthrough
        return donchian_breakthrough(self.close, self.high, self.low, 
                                    period, breakthrough_type)

    def atr_channel_breakthrough(self, period: int, atr_mult: float,
                                breakthrough_type: str = 'both') -> pd.Series:
        """ATR动态通道突破型因子"""
        from step1_factor_utils import atr_channel_breakthrough
        return atr_channel_breakthrough(self.close, self.high, self.low,
                                       period, atr_mult, breakthrough_type)

    def choppiness_breakthrough(self, period: int, trend_threshold: float = 38.2,
                               sideways_threshold: float = 61.8) -> Tuple[pd.Series, pd.Series]:
        """震荡指数突破型因子"""
        from step1_factor_utils import choppiness_breakthrough
        return choppiness_breakthrough(self.high, self.low, self.close,
                                      period, trend_threshold, sideways_threshold)

    def box_breakthrough(self, period: int) -> pd.Series:
        """箱体突破型因子"""
        from step1_factor_utils import box_breakthrough
        return box_breakthrough(self.close, self.high, self.low, period)
    
    # ------------------------- 波动率指标 -------------------------
    
    def mass_index(self, window: int = 9, period: int = 25) -> pd.Series:
        """质量指数"""
        try:
            high_low_range = self.high - self.low
            ema1 = high_low_range.ewm(span=window).mean()
            ema2 = ema1.ewm(span=window).mean()
            mass_ratio = safe_divide(ema1, ema2, 1.0)
            return mass_ratio.rolling(period).sum()
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def choppiness_index(self, window: int = 14) -> pd.Series:
        """震荡指数"""
        try:
            atr_sum = self.atr(1).rolling(window).sum()  # 使用1期ATR然后求和
            highest_high = self.high.rolling(window).max()
            lowest_low = self.low.rolling(window).min()
            
            range_diff = highest_high - lowest_low
            range_diff = range_diff.where(range_diff > 1e-8, 1e-8)
            
            choppiness = 100 * (np.log10(safe_divide(atr_sum, range_diff, 1.0)) / np.log10(window))
            return choppiness
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def historical_volatility(self, window: int = 20, annualize: bool = True) -> pd.Series:
        """历史波动率"""
        try:
            log_returns = np.log(self.close / self.close.shift(1))
            volatility = log_returns.rolling(window).std()
            
            if annualize:
                # 年化波动率 (假设一年365天)
                volatility = volatility * np.sqrt(365 * 24 * 60)  # 分钟数据
            
            return volatility
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def parkinson_volatility(self, window: int = 20) -> pd.Series:
        """帕金森波动率估计器"""
        try:
            # Parkinson估计器：基于高低价的无偏波动率估计
            high_low_ratio = np.log(self.high / self.low)
            parkinson_estimate = (high_low_ratio ** 2) / (4 * np.log(2))
            return parkinson_estimate.rolling(window).mean()
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def garman_klass_volatility(self, window: int = 20) -> pd.Series:
        """Garman-Klass波动率估计器"""
        try:
            log_hl = np.log(self.high / self.low)
            log_co = np.log(self.close / self.open)
            
            gk_estimate = 0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)
            return gk_estimate.rolling(window).mean()
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def yang_zhang_volatility(self, window: int = 20) -> pd.Series:
        """Yang-Zhang波动率估计器"""
        try:
            log_ho = np.log(self.high / self.open)
            log_lo = np.log(self.low / self.open)
            log_co = np.log(self.close / self.open)
            log_oo = np.log(self.open / self.close.shift(1))
            
            overnight = log_oo ** 2
            rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
            
            yz_estimate = overnight + rs
            return yz_estimate.rolling(window).mean()
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)

    def fibonacci_retracement(self, period: int, levels: list) -> dict:
        """斐波那契回调指标"""
        try:
            high_max = self.high.rolling(period).max()
            low_min = self.low.rolling(period).min()
            range_val = high_max - low_min
            
            fib_dict = {}
            for level in levels:
                fib_dict[f'fibonacci_retracement_{int(level*100)}'] = low_min + range_val * level
            return fib_dict
        except Exception:
            return {f'fibonacci_retracement_{int(level*100)}': pd.Series(index=self.close.index, dtype=float)
                    for level in levels}

    def range_ratio(self, period: int) -> pd.Series:
        """价格范围比率指标"""
        try:
            high_roll = self.high.rolling(period)
            low_roll = self.low.rolling(period)
            true_range = high_roll.max() - low_roll.min()
            avg_range = (self.high - self.low).rolling(period).mean()
            return safe_divide(true_range, avg_range)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    # 一目均衡云指标
    def ichimoku_cloud(self, conversion: int = 9, base: int = 26, span2: int = 52) -> dict:
        """一目均衡云"""
        try:
            # 转换线 (Tenkan-sen)
            tenkan_high = self.high.rolling(conversion).max()
            tenkan_low = self.low.rolling(conversion).min()
            tenkan_sen = (tenkan_high + tenkan_low) / 2
            
            # 基准线 (Kijun-sen)
            kijun_high = self.high.rolling(base).max()
            kijun_low = self.low.rolling(base).min()
            kijun_sen = (kijun_high + kijun_low) / 2
            
            # 先行带A (Senkou Span A) - 向前偏移base期
            senkou_a = ((tenkan_sen + kijun_sen) / 2).shift(base)
            
            # 先行带B (Senkou Span B) - 向前偏移base期
            senkou_b_high = self.high.rolling(span2).max()
            senkou_b_low = self.low.rolling(span2).min()
            senkou_b = ((senkou_b_high + senkou_b_low) / 2).shift(base)
            
            # 滞后带 (Chikou Span) - 向后偏移base期
            chikou_span = self.close.shift(-base)
            
            return {
                'tenkan_sen': tenkan_sen,
                'kijun_sen': kijun_sen,
                'senkou_a': senkou_a,
                'senkou_b': senkou_b,
                'chikou_span': chikou_span
            }
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return {
                'tenkan_sen': null_series,
                'kijun_sen': null_series, 
                'senkou_a': null_series,
                'senkou_b': null_series,
                'chikou_span': null_series
            }

    def heikin_ashi(self) -> dict:
        """平均K线指标"""
        try:
            ha_close = (self.open + self.high + self.low + self.close) / 4
            ha_open = pd.Series(index=self.close.index, dtype=float)
            ha_open.iloc[0] = (self.open.iloc[0] + self.close.iloc[0]) / 2
            
            for i in range(1, len(ha_open)):
                ha_open.iloc[i] = (ha_open.iloc[i-1] + ha_close.iloc[i-1]) / 2
            
            ha_high = pd.concat([self.high, ha_open, ha_close], axis=1).max(axis=1)
            ha_low = pd.concat([self.low, ha_open, ha_close], axis=1).min(axis=1)
            
            return {
                'ha_open': ha_open,
                'ha_high': ha_high,
                'ha_low': ha_low,
                'ha_close': ha_close
            }
        except Exception:
            return {
                'ha_open': pd.Series(index=self.close.index, dtype=float),
                'ha_high': pd.Series(index=self.close.index, dtype=float),
                'ha_low': pd.Series(index=self.close.index, dtype=float),
                'ha_close': pd.Series(index=self.close.index, dtype=float)
            }

    def kdj(self, period: int = 9, k_period: int = 3, d_period: int = 3) -> tuple:
        """KDJ指标"""
        try:
            lowest_low = self.low.rolling(period).min()
            highest_high = self.high.rolling(period).max()
            
            rsv = safe_divide((self.close - lowest_low), (highest_high - lowest_low)) * 100
            
            k = rsv.ewm(span=k_period, adjust=False).mean()
            d = k.ewm(span=d_period, adjust=False).mean()
            j = 3 * k - 2 * d
            
            return k, d, j
        except Exception:
            empty_series = pd.Series(index=self.close.index, dtype=float)
            return empty_series, empty_series, empty_series

    # ========================= 新增缺失指标方法 =========================
    
    def accumulation_distribution_line(self) -> pd.Series:
        """累积分派线（ADL）"""
        try:
            # Money Flow Multiplier
            high_low = self.high - self.low
            # 避免除零
            high_low = high_low.where(high_low > 1e-8, 1e-8)
            mfm = ((self.close - self.low) - (self.high - self.close)) / high_low
            
            # Money Flow Volume
            mfv = mfm * self.volume
            
            # Accumulation/Distribution Line
            adl = mfv.cumsum()
            return adl.astype(np.float32)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def rogers_satchell_volatility(self, window: int = 20) -> pd.Series:
        """Rogers-Satchell波动率估计器"""
        try:
            log_high_open = np.log(self.high / self.open)
            log_high_close = np.log(self.high / self.close)
            log_low_open = np.log(self.low / self.open)
            log_low_close = np.log(self.low / self.close)
            
            rs = (log_high_open * log_high_close + 
                  log_low_open * log_low_close)
            
            # 滚动平均并取平方根
            rs_vol = rs.rolling(window).mean()
            rs_vol = rs_vol.where(rs_vol >= 0, 0).pow(0.5)
            
            return rs_vol.astype(np.float32)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def candlestick_patterns(self) -> dict:
        """K线形态识别（简化版）"""
        try:
            patterns = {}
            
            # Doji（十字星）
            body = abs(self.close - self.open)
            range_hl = self.high - self.low
            doji = (body / range_hl.where(range_hl > 1e-8, 1e-8)) < 0.1
            patterns['doji'] = doji.astype(int)
            
            # Hammer（锤子线）
            lower_shadow = self.open.where(self.open < self.close, self.close) - self.low
            body_size = abs(self.close - self.open)
            hammer = (lower_shadow > 2 * body_size) & (self.close > self.open)
            patterns['hammer'] = hammer.astype(int)
            
            # Shooting Star（流星）
            upper_shadow = self.high - self.open.where(self.open > self.close, self.close)
            shooting_star = (upper_shadow > 2 * body_size) & (self.close < self.open)
            patterns['shooting_star'] = shooting_star.astype(int)
            
            # Engulfing（吞没）
            prev_body = abs(self.close.shift(1) - self.open.shift(1))
            bullish_engulfing = ((self.close > self.open) & 
                               (self.close.shift(1) < self.open.shift(1)) &
                               (self.open < self.close.shift(1)) &
                               (self.close > self.open.shift(1)))
            patterns['bullish_engulfing'] = bullish_engulfing.astype(int)
            
            return patterns
        except Exception:
            null_series = pd.Series(0, index=self.close.index, dtype=int)
            return {
                'doji': null_series,
                'hammer': null_series,
                'shooting_star': null_series,
                'bullish_engulfing': null_series
            }
    
    def connors_rsi(self, rsi_period: int = 3, streak_period: int = 2, rank_period: int = 100) -> pd.Series:
        """ConnorsRSI指标"""
        try:
            # 1. 价格RSI
            price_rsi = self.rsi(rsi_period)
            
            # 2. 连涨连跌RSI
            price_change = self.close.diff()
            streak = pd.Series(0, index=self.close.index)
            
            current_streak = 0
            for i in range(1, len(price_change)):
                if price_change.iloc[i] > 0:
                    current_streak = max(1, current_streak + 1) if current_streak > 0 else 1
                elif price_change.iloc[i] < 0:
                    current_streak = min(-1, current_streak - 1) if current_streak < 0 else -1
                else:
                    current_streak = 0
                streak.iloc[i] = current_streak
            
            streak_rsi = self.rsi_custom(streak, streak_period)
            
            # 3. 百分比排名
            returns = self.close.pct_change()
            percent_rank = returns.rolling(rank_period).rank(pct=True) * 100
            
            # 组合ConnorsRSI
            connors_rsi = (price_rsi + streak_rsi + percent_rank) / 3
            
            return connors_rsi.astype(np.float32)
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def rsi_custom(self, series: pd.Series, window: int) -> pd.Series:
        """自定义RSI计算（用于ConnorsRSI）"""
        try:
            delta = series.diff()
            gain = delta.where(delta > 0, 0)
            loss = -delta.where(delta < 0, 0)
            avg_gain = gain.rolling(window).mean()
            avg_loss = loss.rolling(window).mean()
            rs = safe_divide(avg_gain, avg_loss, 1.0)
            return 100 - (100 / (1 + rs))
        except Exception:
            return pd.Series(index=series.index, dtype=float)
    
    def nvi_pvi(self) -> Tuple[pd.Series, pd.Series]:
        """负量指标（NVI）和正量指标（PVI）"""
        try:
            volume_change = self.volume.diff()
            price_change = self.close.pct_change()
            
            nvi = pd.Series(100, index=self.close.index, dtype=float)
            pvi = pd.Series(100, index=self.close.index, dtype=float)
            
            for i in range(1, len(self.close)):
                if volume_change.iloc[i] < 0:  # 负量日
                    nvi.iloc[i] = nvi.iloc[i-1] * (1 + price_change.iloc[i])
                else:
                    nvi.iloc[i] = nvi.iloc[i-1]
                    
                if volume_change.iloc[i] > 0:  # 正量日
                    pvi.iloc[i] = pvi.iloc[i-1] * (1 + price_change.iloc[i])
                else:
                    pvi.iloc[i] = pvi.iloc[i-1]
            
            return nvi, pvi
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series
    
    def elder_ray(self, period: int = 13) -> Tuple[pd.Series, pd.Series]:
        """Elder Ray指标（多头力量和空头力量）"""
        try:
            ema = self.close.ewm(span=period).mean()
            bull_power = self.high - ema
            bear_power = self.low - ema
            
            return bull_power, bear_power
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series
    
    def vr(self, period: int = 26) -> pd.Series:
        """成交率指标"""
        try:
            price_change = self.close.diff()
            
            up_volume = self.volume.where(price_change > 0, 0)
            down_volume = self.volume.where(price_change < 0, 0)
            equal_volume = self.volume.where(price_change == 0, 0)
            
            avs = up_volume.rolling(period).sum()
            bvs = down_volume.rolling(period).sum()
            cvs = equal_volume.rolling(period).sum()
            
            # VR = (AVS + CVS/2) / (BVS + CVS/2) * 100
            numerator = avs + cvs / 2
            denominator = bvs + cvs / 2
            
            return safe_divide(numerator, denominator, 1.0) * 100
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def brar(self, period: int = 26) -> Tuple[pd.Series, pd.Series]:
        """BR和AR指标"""
        try:
            # AR = sum(H-O) / sum(O-L) * 100
            ho = self.high - self.open
            ol = self.open - self.low
            
            ar = safe_divide(ho.rolling(period).sum(), 
                           ol.rolling(period).sum(), 1.0) * 100
            
            # BR = sum(H-Cy) / sum(Cy-L) * 100
            prev_close = self.close.shift(1)
            hcy = self.high - prev_close
            cyl = prev_close - self.low
            
            br = safe_divide(hcy.rolling(period).sum(),
                           cyl.rolling(period).sum(), 1.0) * 100
            
            return br, ar
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series
    
    def dma(self, short: int = 10, long: int = 50, m: int = 10) -> Tuple[pd.Series, pd.Series]:
        """DMA指标"""
        try:
            short_ma = self.close.rolling(short).mean()
            long_ma = self.close.rolling(long).mean()
            
            dma_line = short_ma - long_ma
            ama_line = dma_line.rolling(m).mean()  # AMA线（信号线）
            
            return dma_line, ama_line
        except Exception:
            null_series = pd.Series(index=self.close.index, dtype=float)
            return null_series, null_series
    
    def amihud_illiquidity(self, period: int = 20) -> pd.Series:
        """Amihud非流动性指标"""
        try:
            daily_returns = abs(self.close.pct_change())
            daily_volume = self.volume
            
            # ILLIQ = |Return| / Volume
            illiq_ratio = safe_divide(daily_returns, daily_volume, 0.0)
            
            # 滚动平均
            amihud_illiq = illiq_ratio.rolling(period).mean() * 1e6  # 放大显示
            
            return amihud_illiq
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)
    
    def vpt(self) -> pd.Series:
        """价量趋势指标（Volume Price Trend）"""
        try:
            price_change_pct = self.close.pct_change()
            vpt = (price_change_pct * self.volume).cumsum()
            
            return vpt
        except Exception:
            return pd.Series(index=self.close.index, dtype=float)


# ============================== 导出符号 ==============================

__all__ = [
    "TechnicalIndicators",
    "ColumnMap",
]
