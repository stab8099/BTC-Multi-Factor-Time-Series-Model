#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step1_factor_utils.py
因子构建工具函数：标准化、编码、衰减等核心功能
"""

import numpy as np
import pandas as pd
from typing import Union, Tuple, Dict, Any
import logging
from scipy.stats import linregress

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FactorUtils:
    """因子构建工具类"""

    @staticmethod
    def calculate_returns(prices: pd.Series, periods: int = 1) -> pd.Series:
        """计算对数收益率"""
        return np.log(prices / prices.shift(periods))
    
    @staticmethod
    def calculate_volatility(returns: pd.Series, window: int) -> pd.Series:
        """计算滚动波动率"""
        return returns.rolling(window).std() * np.sqrt(window)
    
    @staticmethod
    def zscore_normalize(series: pd.Series, window: int = 1440,
                        clip_range: Tuple[float, float] = (-5, 5)) -> pd.Series:
        """
        Z-score标准化 + 截尾
        
        Args:
            series: 输入序列
            window: 滚动窗口大小
            clip_range: 截尾范围
        """
        # 计算滚动均值和标准差
        rolling_mean = series.rolling(
            window, min_periods=max(1, window//4)).mean()
        rolling_std = series.rolling(
            window, min_periods=max(1, window//4)).std()
        
        # 避免除零
        rolling_std = rolling_std.where(rolling_std > 1e-6, 1e-6)
        
        # Z-score标准化
        zscore = (series - rolling_mean) / rolling_std
        
        # 截尾到指定范围
        return zscore.clip(clip_range[0], clip_range[1])
    
    @staticmethod
    def exponential_decay(values: pd.Series, half_life: int) -> pd.Series:
        """
        指数衰减函数
        
        Args:
            values: 输入值序列
            half_life: 半衰期（分钟）
        """
        decay_factor = np.log(0.5) / half_life
        
        result = values.copy()
        last_value = 0
        last_update_time = None
        
        for i, (timestamp, value) in enumerate(values.items()):
            if pd.notna(value):
                # 更新值
                last_value = value
                last_update_time = timestamp
                result.iloc[i] = value
            else:
                if last_update_time is not None:
                    # 计算时间差（分钟）
                    time_diff = (timestamp - last_update_time).total_seconds() / 60
                    # 应用指数衰减
                    decayed_value = last_value * np.exp(decay_factor * time_diff)
                    result.iloc[i] = decayed_value
                else:
                    result.iloc[i] = 0
        
        return result
    
    @staticmethod
    def forward_fill_with_decay(data: pd.DataFrame, value_col: str,
                               time_col: str, target_index: pd.DatetimeIndex,
                               half_life: int = 120) -> pd.Series:
        """
        低频数据的前向填充 + 指数衰减
        
        Args:
            data: 低频数据DataFrame
            value_col: 数值列名
            time_col: 时间列名
            target_index: 目标时间索引（高频）
            half_life: 衰减半衰期
        """
        try:
            # 检查必要的列是否存在
            if time_col not in data.columns:
                raise ValueError(f"Time column '{time_col}' not found in data")
            if value_col not in data.columns:
                raise ValueError(f"Value column '{value_col}' not found in data")
            
            # 确保时间列为datetime
            if not isinstance(data[time_col].dtype, np.dtype('datetime64[ns]')):
                try:
                    data = data.copy()
                    data[time_col] = pd.to_datetime(data[time_col])
                except Exception as e:
                    raise ValueError(f"Cannot convert {time_col} to datetime: {e}")
            
            # 确保数值列为数值类型
            try:
                data = data.copy()
                data[value_col] = pd.to_numeric(data[value_col], errors='coerce')
            except Exception as e:
                raise ValueError(f"Cannot convert {value_col} to numeric: {e}")
            
            # 移除无效数据
            data = data.dropna(subset=[time_col, value_col])
            if len(data) == 0:
                return pd.Series(0.0, index=target_index, dtype=float)
            
            # 对齐到目标索引
            aligned = pd.Series(index=target_index, dtype=float)
            
            # As-of合并：对于每个高频时间点，找到最近的低频数据
            for idx, target_time in enumerate(target_index):
                # 找到在target_time之前的最新数据
                mask = data[time_col] <= target_time
                if mask.any():
                    latest_data = data[mask].iloc[-1]
                    latest_time = latest_data[time_col]
                    latest_value = latest_data[value_col]
                    
                    # 检查是否为有效数值
                    if pd.isna(latest_value) or pd.isna(latest_time):
                        aligned.iloc[idx] = 0
                        continue
                    
                    # 计算时间差（分钟）
                    try:
                        time_diff = (target_time - latest_time).total_seconds() / 60
                        if pd.isna(time_diff) or time_diff < 0:
                            time_diff = 0
                    except Exception:
                        time_diff = 0
                    
                    # 应用指数衰减
                    try:
                        decay_factor = np.log(0.5) / half_life
                        decayed_value = float(latest_value) * np.exp(decay_factor * time_diff)
                        aligned.iloc[idx] = decayed_value
                    except Exception:
                        aligned.iloc[idx] = 0
                else:
                    aligned.iloc[idx] = 0
            
            return aligned
            
        except Exception as e:
            # 如果出现任何错误，返回零序列
            return pd.Series(0.0, index=target_index, dtype=float)
    
    
    @staticmethod
    def calculate_breakout_signals(prices: pd.Series, window: int = 20) -> pd.Series:
        """计算突破信号"""
        high_ma = prices.rolling(window).max()
        low_ma = prices.rolling(window).min()
        
        # 突破上轨为1，突破下轨为-1，否则为0
        signals = pd.Series(0, index=prices.index)
        signals[prices > high_ma.shift(1)] = 1
        signals[prices < low_ma.shift(1)] = -1
        
        return signals
    
    @staticmethod
    def calculate_fractals(high: pd.Series, low: pd.Series, window: int = 5) -> Tuple[pd.Series, pd.Series]:
        """
        计算分型（Fractals）
        
        Returns:
            上分型和下分型的位置标记
        """
        n = len(high)
        up_fractals = pd.Series(0, index=high.index)
        down_fractals = pd.Series(0, index=low.index)
        
        for i in range(window, n - window):
            # 上分型：中间的高点比两边都高
            if all(high.iloc[i] > high.iloc[i-j] for j in range(1, window+1)) and \
               all(high.iloc[i] > high.iloc[i+j] for j in range(1, window+1)):
                up_fractals.iloc[i] = 1
            
            # 下分型：中间的低点比两边都低
            if all(low.iloc[i] < low.iloc[i-j] for j in range(1, window+1)) and \
               all(low.iloc[i] < low.iloc[i+j] for j in range(1, window+1)):
                down_fractals.iloc[i] = 1
        
        return up_fractals, down_fractals
    
    @staticmethod
    def calculate_autocorrelation(series: pd.Series, lag: int, window: int = 100) -> pd.Series:
        """计算滚动自相关"""
        def rolling_corr(x):
            if len(x) < lag + 1:
                return np.nan
            return np.corrcoef(x[:-lag], x[lag:])[0, 1]
        
        return series.rolling(window).apply(rolling_corr, raw=True)
    
    @staticmethod
    def calculate_entropy(series: pd.Series, window: int = 50, bins: int = 10) -> pd.Series:
        """计算滚动熵"""
        def rolling_entropy(x):
            if len(x) < bins:
                return np.nan
            hist, _ = np.histogram(x, bins=bins)
            hist = hist[hist > 0]  # 移除零概率
            prob = hist / hist.sum()
            return -np.sum(prob * np.log2(prob))
        
        return series.rolling(window).apply(rolling_entropy, raw=True)
    
    @staticmethod
    def calculate_hurst_exponent(series: pd.Series, window: int = 100) -> pd.Series:
        """计算Hurst指数（R/S分析）"""
        def rolling_hurst(x):
            if len(x) < 10:
                return np.nan
            
            try:
                # R/S分析
                n = len(x)
                mean_x = np.mean(x)
                y = np.cumsum(x - mean_x)
                r = np.max(y) - np.min(y)
                s = np.std(x)
                
                if s == 0:
                    return np.nan
                
                rs = r / s
                return np.log(rs) / np.log(n)
            except:
                return np.nan
        
        return series.rolling(window).apply(rolling_hurst, raw=True)
    
    @staticmethod
    def calculate_sign_change_rate(series: pd.Series, window: int = 20) -> pd.Series:
        """计算符号翻转率"""
        signs = np.sign(series.diff())
        sign_changes = (signs != signs.shift(1)).astype(int)
        return sign_changes.rolling(window).mean()
    
    @staticmethod
    def validate_factor_quality(factor: pd.Series, min_std: float = 1e-6, 
                               max_missing_ratio: float = 0.1) -> Dict[str, Any]:
        """
        验证因子质量
        
        Returns:
            质量评估结果字典
        """
        total_points = len(factor)
        missing_points = factor.isna().sum()
        missing_ratio = missing_points / total_points
        
        valid_data = factor.dropna()
        std_value = valid_data.std() if len(valid_data) > 1 else 0
        
        quality_check = {
            'total_points': total_points,
            'missing_points': missing_points,
            'missing_ratio': missing_ratio,
            'std': std_value,
            'min_value': valid_data.min() if len(valid_data) > 0 else np.nan,
            'max_value': valid_data.max() if len(valid_data) > 0 else np.nan,
            'is_valid': missing_ratio <= max_missing_ratio and std_value >= min_std
        }
        
        return quality_check
    
    @staticmethod
    def remove_highly_correlated_factors(factor_df: pd.DataFrame, 
                                       threshold: float = 0.95) -> pd.DataFrame:
        """移除高度相关的因子"""
        corr_matrix = factor_df.corr().abs()
        
        # 找到高度相关的因子对
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > threshold:
                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
        
        # 选择要移除的因子（保留名字更短的或更靠前的）
        factors_to_remove = set()
        for factor1, factor2 in high_corr_pairs:
            if len(factor1) > len(factor2):
                factors_to_remove.add(factor1)
            else:
                factors_to_remove.add(factor2)
        
        # 移除因子
        remaining_factors = [col for col in factor_df.columns if col not in factors_to_remove]
        
        logger.info(f"移除了 {len(factors_to_remove)} 个高度相关的因子")
        logger.info(f"剩余 {len(remaining_factors)} 个因子")
        
        return factor_df[remaining_factors]
    
    @staticmethod
    def create_factor_info(factor_dict: Dict[str, pd.Series], 
                          factor_groups: Dict[str, list]) -> pd.DataFrame:
        """创建因子信息表"""
        info_list = []
        
        for factor_name, factor_series in factor_dict.items():
            quality = FactorUtils.validate_factor_quality(factor_series)
            
            # 确定因子分组
            group = 'other'
            for group_name, group_factors in factor_groups.items():
                if any(indicator in factor_name for indicator in group_factors):
                    group = group_name
                    break
            
            info_list.append({
                'factor_name': factor_name,
                'group': group,
                'total_points': quality['total_points'],
                'missing_points': quality['missing_points'],
                'missing_ratio': quality['missing_ratio'],
                'std': quality['std'],
                'min_value': quality['min_value'],
                'max_value': quality['max_value'],
                'is_valid': quality['is_valid']
            })
        
        return pd.DataFrame(info_list)

# 便利函数
def safe_divide(numerator: Union[pd.Series, float], 
               denominator: Union[pd.Series, float], 
               default_value: float = 0) -> pd.Series:
    """安全除法，避免除零错误"""
    if isinstance(numerator, pd.Series) or isinstance(denominator, pd.Series):
        result = numerator / denominator
        if isinstance(result, pd.Series):
            return result.fillna(default_value).replace([np.inf, -np.inf], default_value)
        else:
            return default_value if np.isinf(result) or np.isnan(result) else result
    else:
        return default_value if denominator == 0 else numerator / denominator

def rolling_rank(series: pd.Series, window: int) -> pd.Series:
    """滚动排名（百分位）"""
    return series.rolling(window).rank(pct=True)

def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """滚动Z-score"""
    rolling_mean = series.rolling(window).mean()
    rolling_std = series.rolling(window).std()
    return (series - rolling_mean) / rolling_std


# ==================== 新增缺失指标函数 ====================

def zscore_clip(series: pd.Series, window: int = 1440, 
                clip_range: Tuple[float, float] = (-5, 5)) -> pd.Series:
    """Z-score标准化 + 截尾到指定范围"""
    rolling_mean = series.rolling(window, min_periods=max(1, window//4)).mean()
    rolling_std = series.rolling(window, min_periods=max(1, window//4)).std()
    rolling_std = rolling_std.where(rolling_std > 1e-6, 1e-6)
    zscore = (series - rolling_mean) / rolling_std
    return zscore.clip(clip_range[0], clip_range[1])


def exp_decay_asof(events: pd.Series, halflife_min: int = 120) -> pd.Series:
    """
    事件序列的指数衰减（事件驱动 + as-of 对齐）
    
    Args:
        events: 事件序列，事件时刻为非NaN值，其他为NaN
        halflife_min: 半衰期（分钟）
    """
    try:
        result = pd.Series(0.0, index=events.index)
        decay_factor = np.log(0.5) / halflife_min
        
        last_event_value = 0.0
        last_event_time = None
        
        for i, (timestamp, value) in enumerate(events.items()):
            if pd.notna(value):
                try:
                    last_event_value = float(value)
                    last_event_time = timestamp
                    result.iloc[i] = last_event_value
                except (ValueError, TypeError):
                    result.iloc[i] = 0.0
            else:
                if last_event_time is not None:
                    try:
                        # 处理不同类型的时间差计算
                        if hasattr(timestamp, 'total_seconds') and hasattr(last_event_time, 'total_seconds'):
                            # 都是datetime对象
                            time_diff = (timestamp - last_event_time).total_seconds() / 60
                        elif pd.api.types.is_timedelta64_dtype(type(timestamp - last_event_time)):
                            # 结果是Timedelta
                            time_diff = (timestamp - last_event_time).total_seconds() / 60
                        elif isinstance(timestamp - last_event_time, pd.Timedelta):
                            # pandas Timedelta对象
                            time_diff = (timestamp - last_event_time).total_seconds() / 60
                        else:
                            # 其他类型，尝试转换为float
                            time_diff_val = timestamp - last_event_time
                            if hasattr(time_diff_val, 'total_seconds'):
                                time_diff = time_diff_val.total_seconds() / 60
                            else:
                                time_diff = float(time_diff_val) / 60
                        
                        if pd.isna(time_diff) or time_diff < 0:
                            time_diff = 0
                        
                        decayed_value = last_event_value * np.exp(decay_factor * time_diff)
                        result.iloc[i] = decayed_value
                    except Exception:
                        result.iloc[i] = 0.0
                else:
                    result.iloc[i] = 0.0
        
        return result
    except Exception:
        # 如果出现任何错误，返回零序列
        return pd.Series(0.0, index=events.index)


def money_flow_ratio(high: pd.Series, low: pd.Series, close: pd.Series, 
                     volume: pd.Series, window: int) -> pd.Series:
    """
    资金流比率（Money Flow Ratio）
    
    计算公式：
    typical_price = (high + low + close) / 3
    money_flow = typical_price * volume
    positive_mf = 当 typical_price > 前一日typical_price 时的 money_flow
    negative_mf = 当 typical_price < 前一日typical_price 时的 money_flow
    mfr = positive_mf / negative_mf
    """
    typical_price = (high + low + close) / 3
    money_flow = typical_price * volume
    
    price_change = typical_price.diff()
    positive_mf = money_flow.where(price_change > 0, 0)
    negative_mf = money_flow.where(price_change < 0, 0)
    
    positive_sum = positive_mf.rolling(window).sum()
    negative_sum = negative_mf.rolling(window).sum()
    
    return safe_divide(positive_sum, negative_sum, default_value=1.0)


def rvol(volume: pd.Series, window: int) -> pd.Series:
    """
    相对量能（Relative Volume）
    
    计算公式：
    rvol = volume / MA(volume, window)
    """
    volume_ma = volume.rolling(window).mean()
    return safe_divide(volume, volume_ma, default_value=1.0)


def vroc(volume: pd.Series, window: int) -> pd.Series:
    """
    量能变化率（Volume Rate of Change）
    
    计算公式：
    vroc = (volume_t / volume_{t-window}) - 1
    """
    volume_shifted = volume.shift(window)
    return safe_divide(volume, volume_shifted, default_value=1.0) - 1


def vol_zscore(volume: pd.Series, window: int) -> pd.Series:
    """
    量能Z-score（Volume Z-Score）
    
    计算公式：
    vol_z = (volume - MA(volume, window)) / STD(volume, window)
    """
    volume_ma = volume.rolling(window).mean()
    volume_std = volume.rolling(window).std()
    return safe_divide(volume - volume_ma, volume_std, default_value=0.0)


def volume_cv(volume: pd.Series, window: int) -> pd.Series:
    """
    量能变异系数（Volume Coefficient of Variation）
    
    计算公式：
    vol_cv = STD(volume, window) / MA(volume, window)
    """
    volume_ma = volume.rolling(window).mean()
    volume_std = volume.rolling(window).std()
    return safe_divide(volume_std, volume_ma, default_value=0.0)


def taker_bs_ratio(df: pd.DataFrame, window: int) -> pd.Series:
    """
    吃单买卖比（Taker Buy/Sell Ratio）
    
    计算公式：
    taker_bs = sum(taker_buy_base) / sum(volume - taker_buy_base)
    """
    if 'taker_buy_base' not in df.columns or 'volume' not in df.columns:
        return pd.Series(np.nan, index=df.index)
    
    taker_buy = df['taker_buy_base']
    taker_sell = df['volume'] - taker_buy
    
    taker_buy_sum = taker_buy.rolling(window).sum()
    taker_sell_sum = taker_sell.rolling(window).sum()
    
    return safe_divide(taker_buy_sum, taker_sell_sum, default_value=1.0)


def ma(series: pd.Series, window: int, ma_type: str = "SMA") -> pd.Series:
    """
    移动平均线
    
    Args:
        series: 价格序列
        window: 窗口大小
        ma_type: 移动平均类型 ("SMA", "EMA", "WMA")
    """
    if ma_type == "SMA":
        return series.rolling(window).mean()
    elif ma_type == "EMA":
        return series.ewm(span=window).mean()
    elif ma_type == "WMA":
        weights = np.arange(1, window + 1)
        return series.rolling(window).apply(
            lambda x: np.average(x, weights=weights), raw=True
        )
    else:
        raise ValueError(f"Unsupported MA type: {ma_type}")


def dev_from_ma(close: pd.Series, window: int, ma_type: str = "SMA") -> pd.Series:
    """
    相对均线偏离（Deviation from MA）
    
    计算公式：
    dev_ma = (close - MA) / MA
    """
    ma_values = ma(close, window, ma_type)
    return safe_divide(close - ma_values, ma_values, default_value=0.0)


def slope_of_ma(close: pd.Series, window: int, ma_type: str = "SMA") -> pd.Series:
    """
    均线斜率（Slope of MA）
    
    对窗口内的MA值进行线性回归，返回标准化斜率
    """
    ma_values = ma(close, window, ma_type)
    
    def calculate_slope(y_values):
        if len(y_values) < 3 or np.all(pd.isna(y_values)):
            return np.nan
        x_values = np.arange(len(y_values))
        valid_mask = ~pd.isna(y_values)
        if np.sum(valid_mask) < 3:
            return np.nan
        try:
            slope, _, _, _, _ = linregress(x_values[valid_mask], y_values[valid_mask])
            # 标准化斜率：除以当前MA值
            current_ma = y_values[-1]
            return safe_divide(slope, current_ma, default_value=0.0)
        except:
            return np.nan
    
    return ma_values.rolling(window).apply(calculate_slope, raw=True)


def efficiency_ratio(close: pd.Series, window: int) -> pd.Series:
    """
    KAMA效率比（Efficiency Ratio）
    
    计算公式：
    direction = abs(close - close[window periods ago])
    volatility = sum(abs(close - close[1 period ago]) over window)
    ER = direction / volatility
    """
    direction = np.abs(close - close.shift(window))
    volatility = np.abs(close.diff()).rolling(window).sum()
    return safe_divide(direction, volatility, default_value=0.0)


def kama_smoothing_constant(er_series: pd.Series, fast: int = 2, 
                           slow: int = 30) -> pd.Series:
    """
    KAMA平滑常数（Smoothing Constant）
    
    计算公式：
    fastest_sc = 2 / (fast + 1)
    slowest_sc = 2 / (slow + 1)
    sc = [ER * (fastest_sc - slowest_sc) + slowest_sc]^2
    """
    fastest_sc = 2.0 / (fast + 1)
    slowest_sc = 2.0 / (slow + 1)
    sc = er_series * (fastest_sc - slowest_sc) + slowest_sc
    return sc ** 2


def box_ratio(close: pd.Series, high: pd.Series, low: pd.Series, 
              window: int) -> pd.Series:
    """
    箱体比率（Box Ratio）
    
    计算公式：
    box_width = max(high, window) - min(low, window)
    price_std = std(close, window)
    box_ratio = box_width / price_std
    """
    box_high = high.rolling(window).max()
    box_low = low.rolling(window).min()
    box_width = box_high - box_low
    price_std = close.rolling(window).std()
    return safe_divide(box_width, price_std, default_value=0.0)


def fractal_event(high: pd.Series, low: pd.Series, 
                  left: int = 2, right: int = 2) -> pd.Series:
    """
    比尔·威廉姆斯分形事件检测
    
    返回：
        上分形: +1, 下分形: -1, 无分形: NaN
        注意：分形在确认时刻（向右偏移right）才能识别
    """
    n = len(high)
    events = pd.Series(np.nan, index=high.index)
    
    for i in range(left, n - right):
        # 上分形：中间高点比左右都高
        is_up_fractal = all(high.iloc[i] > high.iloc[i-j] for j in range(1, left+1)) and \
                       all(high.iloc[i] > high.iloc[i+j] for j in range(1, right+1))
        
        # 下分形：中间低点比左右都低
        is_down_fractal = all(low.iloc[i] < low.iloc[i-j] for j in range(1, left+1)) and \
                         all(low.iloc[i] < low.iloc[i+j] for j in range(1, right+1))
        
        # 分形事件在确认时刻（i+right）赋值
        confirm_idx = i + right
        if confirm_idx < n:
            if is_up_fractal:
                events.iloc[confirm_idx] = 1.0
            elif is_down_fractal:
                events.iloc[confirm_idx] = -1.0
    
    return events


def rolling_regression_channel_deviation(close: pd.Series, window: int) -> pd.Series:
    """
    回归通道偏离（Rolling Regression Channel Deviation）
    
    对窗口内的价格进行时间回归，返回标准化残差
    """
    def calculate_deviation(y_values):
        if len(y_values) < 3 or np.all(pd.isna(y_values)):
            return np.nan
        
        x_values = np.arange(len(y_values))
        valid_mask = ~pd.isna(y_values)
        
        if np.sum(valid_mask) < 3:
            return np.nan
        
        try:
            slope, intercept, _, _, _ = linregress(x_values[valid_mask], y_values[valid_mask])
            predicted = slope * x_values + intercept
            residuals = y_values - predicted
            residual_std = np.std(residuals[valid_mask])
            
            if residual_std == 0:
                return 0.0
            
            # 返回最后一个点的标准化残差
            last_residual = residuals[-1]
            return last_residual / residual_std
        except:
            return np.nan
    
    return close.rolling(window).apply(calculate_deviation, raw=True)


def rolling_vwap(close: pd.Series, volume: pd.Series, window: int) -> pd.Series:
    """
    滚动VWAP（Volume Weighted Average Price）
    
    计算公式：
    vwap = sum(close * volume, window) / sum(volume, window)
    """
    try:
        # 确保数据是数值类型
        close_numeric = pd.to_numeric(close, errors='coerce')
        volume_numeric = pd.to_numeric(volume, errors='coerce')
        
        # 安全替换无穷值和NaN，避免replace长度错误
        close_numeric = close_numeric.where(np.isfinite(close_numeric), np.nan)
        volume_numeric = volume_numeric.where(np.isfinite(volume_numeric), np.nan)
        
        # 移除无效数据
        valid_mask = close_numeric.notna() & volume_numeric.notna() & (volume_numeric > 0)
        if not valid_mask.any():
            return pd.Series(np.nan, index=close.index, dtype=np.float32)
        
        pv = close_numeric * volume_numeric
        pv_sum = pv.rolling(window).sum()
        volume_sum = volume_numeric.rolling(window).sum()
        
        # 安全除法
        vwap = pd.Series(np.nan, index=close.index, dtype=np.float32)
        valid_volume = volume_sum > 0
        vwap.loc[valid_volume] = (pv_sum.loc[valid_volume] / volume_sum.loc[valid_volume]).astype(np.float32)
        
        return vwap
    except Exception as e:
        logger.warning(f"VWAP calculation failed: {e}")
        return pd.Series(np.nan, index=close.index, dtype=np.float32)


def session_vwap(close: pd.Series, volume: pd.Series, 
                 session: str = "day") -> pd.Series:
    """
    会话VWAP（Session VWAP）
    
    按照指定会话重置累计计算VWAP
    """
    if not isinstance(close.index, pd.DatetimeIndex):
        try:
            dt_index = pd.to_datetime(close.index)
        except:
            return rolling_vwap(close, volume, 1440)  # fallback to daily rolling
    else:
        dt_index = close.index
    
    # 创建会话分组
    if session == "day":
        groups = dt_index.date
    elif session == "hour":
        groups = dt_index.floor('H')
    else:
        groups = dt_index.date  # default to daily
    
    df = pd.DataFrame({'close': close, 'volume': volume, 'group': groups})
    df['pv'] = df['close'] * df['volume']
    
    # 按组计算累计VWAP
    df['cumsum_pv'] = df.groupby('group')['pv'].cumsum()
    df['cumsum_vol'] = df.groupby('group')['volume'].cumsum()
    
    vwap = safe_divide(df['cumsum_pv'], df['cumsum_vol'], default_value=df['close'])
    vwap.index = close.index
    return vwap


def rel_vwap_dev(close: pd.Series, vwap_series: pd.Series) -> pd.Series:
    """
    相对VWAP偏离（Relative VWAP Deviation）
    
    计算公式：
    rel_vwap_dev = (close - vwap) / vwap
    """
    return safe_divide(close - vwap_series, vwap_series, default_value=0.0)


# ==================== 基差/价差相关函数 ====================

def mark_spot_basis(mark_price: pd.Series, spot_price: pd.Series, 
                    window: int) -> pd.Series:
    """
    Mark-Spot基差（Mark-Spot Basis）
    
    计算公式：
    basis = (mark_price - spot_price) / spot_price
    返回滚动统计量
    """
    basis = safe_divide(mark_price - spot_price, spot_price, default_value=0.0)
    return basis.rolling(window).mean()


def index_spot_deviation(index_price: pd.Series, spot_price: pd.Series, 
                        window: int) -> pd.Series:
    """
    Index-Spot偏离（Index-Spot Deviation）
    
    计算公式：
    deviation = (index_price - spot_price) / spot_price
    返回滚动统计量
    """
    deviation = safe_divide(index_price - spot_price, spot_price, 
                           default_value=0.0)
    return deviation.rolling(window).mean()


def mark_index_spread(mark_price: pd.Series, index_price: pd.Series, 
                      window: int) -> pd.Series:
    """
    Mark-Index价差（Mark-Index Spread）
    
    计算公式：
    spread = (mark_price - index_price) / index_price
    返回滚动统计量
    """
    spread = safe_divide(mark_price - index_price, index_price, 
                        default_value=0.0)
    return spread.rolling(window).mean()


def basis_volatility(price1: pd.Series, price2: pd.Series, 
                     window: int) -> pd.Series:
    """
    基差波动率（Basis Volatility）
    
    计算价差的滚动标准差
    """
    basis = safe_divide(price1 - price2, price2, default_value=0.0)
    return basis.rolling(window).std()


def basis_zscore(price1: pd.Series, price2: pd.Series, 
                 window: int) -> pd.Series:
    """
    基差Z-Score（Basis Z-Score）
    
    计算基差的标准化值
    """
    basis = safe_divide(price1 - price2, price2, default_value=0.0)
    basis_mean = basis.rolling(window).mean()
    basis_std = basis.rolling(window).std()
    return safe_divide(basis - basis_mean, basis_std, default_value=0.0)


# ==================== 宏观数据处理函数 ====================

def parse_stablecoin_data(json_file_path: str) -> pd.DataFrame:
    """
    解析稳定币JSON数据（处理Unix时间戳自动识别）
    
    Args:
        json_file_path: JSON文件路径
        
    Returns:
        DataFrame with datetime index and supply columns
    """
    import json
    
    try:
        with open(json_file_path, 'r') as f:
            data = json.load(f)
        
        # 转换为DataFrame
        if isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, dict):
            df = pd.json_normalize(data)
        else:
            raise ValueError("Invalid JSON format")
        
        # 处理时间列（支持多种时间戳格式）
        time_col = None
        for col_name in ['t', 'timestamp', 'time', 'date', 'x']:
            if col_name in df.columns:
                time_col = col_name
                break
        
        if time_col is None:
            raise ValueError("No valid timestamp column found in stablecoin data")
        
        # 转换时间戳
        ts_values = pd.to_numeric(df[time_col], errors='coerce')
        
        # 自动判断时间戳单位（秒 vs 毫秒）
        median_ts = ts_values.dropna().median()
        if median_ts > 1e12:  # 毫秒时间戳
            df['datetime'] = pd.to_datetime(ts_values, unit='ms', utc=True)
        elif median_ts > 1e9:  # 秒时间戳
            df['datetime'] = pd.to_datetime(ts_values, unit='s', utc=True)
        else:
            # 尝试直接解析
            df['datetime'] = pd.to_datetime(df[time_col], errors='coerce')
        
        # 移除无效时间戳
        df = df[df['datetime'].notna()]
        
        df.set_index('datetime', inplace=True)
        df.sort_index(inplace=True)
        
        # 确保数值列为float32
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].astype(np.float32)
        
        return df
        
    except Exception as e:
        logger.warning(f"Failed to parse stablecoin data: {e}")
        return pd.DataFrame()


def parse_address_data(json_file_path: str) -> pd.DataFrame:
    """
    解析地址数JSON数据（健壮JSON解析，防止长度不一致）
    
    Args:
        json_file_path: JSON文件路径
        
    Returns:
        DataFrame with datetime index and address count columns
    """
    import json
    
    try:
        with open(json_file_path, 'r') as f:
            data = json.load(f)
        
        df = None
        
        # Handle different JSON structures
        if isinstance(data, list):
            if all(isinstance(item, dict) for item in data):
                # 列表嵌套字典 - format: [{"x": timestamp, "y": value}, ...]
                if all('x' in item and 'y' in item for item in data):
                    # Direct x,y format
                    df = pd.DataFrame(data)
                else:
                    # 其他格式使用json_normalize
                    df = pd.json_normalize(data, max_level=1)
            else:
                # 简单列表
                df = pd.DataFrame({'value': data})
        elif isinstance(data, dict):
            # Handle nested structure like {"metric1": "...", "n-unique-addresses": [...]}
            array_data = None
            metric_key = None
            
            # Look for keys that contain arrays with metric data
            for key, value in data.items():
                if isinstance(value, list) and len(value) > 0:
                    # Check if it's an array of {x, y} objects
                    if all(isinstance(item, dict) and 'x' in item and 'y' in item for item in value):
                        array_data = value
                        metric_key = key
                        break
            
            if array_data is not None:
                # Extract the array data and create DataFrame
                df = pd.DataFrame(array_data)
                logger.info(f"Found nested address data under key '{metric_key}' with {len(df)} records")
            else:
                # Fallback to json_normalize for other dict structures
                df = pd.json_normalize(data, max_level=1)
        else:
            raise ValueError("Invalid JSON format")
        
        if df is None or df.empty:
            logger.warning("No valid data structure found in address JSON")
            return pd.DataFrame()
        
        # 处理时间列（支持多种时间戳格式）
        time_col = None
        for col_name in ['x', 't', 'timestamp', 'time', 'date']:
            if col_name in df.columns:
                time_col = col_name
                break
        
        if time_col is None:
            # 尝试从索引或第一列获取时间
            if len(df.columns) > 0:
                time_col = df.columns[0]
            else:
                raise ValueError("No valid timestamp column found in address data")
        
        # 转换时间戳
        ts_values = pd.to_numeric(df[time_col], errors='coerce')
        
        # 自动判断时间戳单位
        median_ts = ts_values.dropna().median()
        if median_ts > 1e12:  # 毫秒时间戳
            df['datetime'] = pd.to_datetime(ts_values, unit='ms', utc=True)
        elif median_ts > 1e9:  # 秒时间戳
            df['datetime'] = pd.to_datetime(ts_values, unit='s', utc=True)
        else:
            # 尝试直接解析
            df['datetime'] = pd.to_datetime(df[time_col], errors='coerce')
        
        # 移除无效时间戳
        df = df[df['datetime'].notna()]
        
        if len(df) == 0:
            logger.warning("No valid timestamps found in address data")
            return pd.DataFrame()
        
        # 处理数值列（寻找 'y' 列或其他数值列）
        value_col = None
        if 'y' in df.columns:
            value_col = 'y'
        else:
            # 寻找其他可能的数值列
            for col_name in ['value', 'addresses', 'unique_addresses', 'n_unique_addresses']:
                if col_name in df.columns:
                    value_col = col_name
                    break
        
        if value_col is not None:
            # 确保数值列存在且有效
            df[value_col] = pd.to_numeric(df[value_col], errors='coerce')
            df = df[df[value_col].notna()]
        
        if len(df) == 0:
            logger.warning("No valid address values found after processing")
            return pd.DataFrame()
        
        df.set_index('datetime', inplace=True)
        df.sort_index(inplace=True)
        
        # 确保数值列为float32
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].astype(np.float32)
        
        logger.info(f"Successfully parsed address data: {len(df)} records from {df.index.min()} to {df.index.max()}")
        return df
        
    except Exception as e:
        logger.warning(f"Failed to parse address data: {e}")
        return pd.DataFrame()


def align_monthly_to_minute(monthly_data: pd.DataFrame, 
                           value_col: str,
                           target_index: pd.DatetimeIndex,
                           half_life_min: int = 20*1440) -> pd.Series:
    """
    将月频数据对齐到分钟频数据
    
    Args:
        monthly_data: 月频数据DataFrame
        value_col: 数值列名
        target_index: 目标分钟级时间索引
        half_life_min: 半衰期（分钟）
    
    Returns:
        对齐后的分钟级序列
    """
    # 确保月频数据有正确的时间索引
    if not isinstance(monthly_data.index, pd.DatetimeIndex):
        raise ValueError("Monthly data must have datetime index")
    
    # 创建事件序列：只在发布时刻有值，其他时刻为NaN
    events = pd.Series(np.nan, index=target_index)
    
    for pub_time, value in monthly_data[value_col].items():
        # 找到最接近的分钟级时间点
        closest_idx = target_index.get_indexer([pub_time], method='nearest')[0]
        if 0 <= closest_idx < len(target_index):
            events.iloc[closest_idx] = value
    
    # 应用指数衰减
    return exp_decay_asof(events, half_life_min)


def align_daily_to_minute(daily_data: pd.DataFrame,
                         value_col: str, 
                         target_index: pd.DatetimeIndex,
                         half_life_min: int = 7*1440) -> pd.Series:
    """
    将日频数据对齐到分钟频数据
    
    Args:
        daily_data: 日频数据DataFrame
        value_col: 数值列名  
        target_index: 目标分钟级时间索引
        half_life_min: 半衰期（分钟）
        
    Returns:
        对齐后的分钟级序列
    """
    # 确保日频数据有正确的时间索引
    if not isinstance(daily_data.index, pd.DatetimeIndex):
        raise ValueError("Daily data must have datetime index")
    
    # 创建事件序列
    events = pd.Series(np.nan, index=target_index)
    
    for pub_time, value in daily_data[value_col].items():
        # 找到最接近的分钟级时间点
        closest_idx = target_index.get_indexer([pub_time], method='nearest')[0]
        if 0 <= closest_idx < len(target_index):
            events.iloc[closest_idx] = value
    
    # 应用指数衰减
    return exp_decay_asof(events, half_life_min)


def calculate_lag_factor(factor_series: pd.Series, lag_periods: int) -> pd.Series:
    """
    实现因子滞后功能
    
    Args:
        factor_series: 原始因子序列
        lag_periods: 滞后期数（分钟）
        
    Returns:
        滞后后的因子序列
    """
    return factor_series.shift(lag_periods)


# ==================== M2货币供给因子 ====================

def calculate_m2_yoy(m2_data: pd.Series, half_life_min: int = 20*1440) -> pd.Series:
    """
    计算M2同比增速（12个月）
    
    Args:
        m2_data: M2数据序列
        half_life_min: 半衰期（分钟）
        
    Returns:
        12个月同比对数增速
    """
    # 计算12个月同比
    m2_yoy = np.log(m2_data / m2_data.shift(12))
    
    return m2_yoy


def calculate_m2_mom_saar(m2_data: pd.Series) -> pd.Series:
    """
    计算M2月环比年化增速（SAAR）
    
    Args:
        m2_data: M2数据序列
        
    Returns:
        月环比年化增速
    """
    # 月环比年化：12 * ln(M2_t / M2_{t-1})
    m2_mom_saar = 12 * np.log(m2_data / m2_data.shift(1))
    
    return m2_mom_saar


def calculate_m2_trend_gap(m2_data: pd.Series, ema_months: int = 12) -> pd.Series:
    """
    计算M2相对趋势偏离
    
    Args:
        m2_data: M2数据序列
        ema_months: EMA窗口（月）
        
    Returns:
        相对趋势偏离
    """
    log_m2 = np.log(m2_data)
    ema_trend = log_m2.ewm(span=ema_months).mean()
    gap = log_m2 - ema_trend
    
    return gap


# ==================== 联邦基金利率因子 ====================

def calculate_ffr_level(ffr_data: pd.Series) -> pd.Series:
    """
    联邦基金利率水平
    
    Args:
        ffr_data: FFR数据序列
        
    Returns:
        利率水平
    """
    return ffr_data.copy()


def calculate_ffr_delta(ffr_data: pd.Series, months: int = 1) -> pd.Series:
    """
    联邦基金利率变化
    
    Args:
        ffr_data: FFR数据序列
        months: 变化窗口（月）
        
    Returns:
        利率变化
    """
    return ffr_data - ffr_data.shift(months)


def calculate_ffr_trend_gap(ffr_data: pd.Series, ema_months: int = 6) -> pd.Series:
    """
    联邦基金利率趋势偏离
    
    Args:
        ffr_data: FFR数据序列
        ema_months: EMA窗口（月）
        
    Returns:
        趋势偏离
    """
    ema_trend = ffr_data.ewm(span=ema_months).mean()
    gap = ffr_data - ema_trend
    
    return gap


# ==================== 黄金/美元指数因子 ====================

def safe_parse_gold_data(gold_df: pd.DataFrame) -> pd.DataFrame:
    """
    安全解析金价数据（处理字符串数值）
    
    Args:
        gold_df: 原始金价DataFrame
        
    Returns:
        清洗后的金价DataFrame
    """
    try:
        df = gold_df.copy()
        
        # 处理价格相关列
        price_columns = ['Open', 'High', 'Low', 'Close', 'Price', 'Adj Close', 'Volume']
        
        for col in price_columns:
            if col in df.columns:
                # 移除逗号和其他非数字字符
                if df[col].dtype == 'object':
                    df[col] = df[col].astype(str).str.replace(',', '').str.replace('$', '')
                
                # 转换为数值
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
                # 转为float32节省内存
                df[col] = df[col].astype(np.float32)
        
        # 处理日期列
        if 'Date' in df.columns:
            df['datetime'] = pd.to_datetime(df['Date'], errors='coerce')
            df = df[df['datetime'].notna()]
            df.set_index('datetime', inplace=True)
            df.sort_index(inplace=True)
        
        return df
        
    except Exception as e:
        logger.warning(f"Failed to parse gold data: {e}")
        return pd.DataFrame()


def calculate_price_momentum(price_data: pd.Series, window_days: int = 20) -> pd.Series:
    """
    计算价格动量（安全数值处理）
    
    Args:
        price_data: 价格数据序列
        window_days: 动量窗口（天）
        
    Returns:
        动量因子
    """
    try:
        # 确保价格数据是数值类型
        if price_data.dtype == 'object':
            # 移除逗号、美元符号等
            price_clean = price_data.astype(str).str.replace(r'[,$]', '', regex=True)
            price_numeric = pd.to_numeric(price_clean, errors='coerce')
        else:
            price_numeric = pd.to_numeric(price_data, errors='coerce')
        
        # 移除无效数据
        price_numeric = price_numeric.dropna()
        
        if len(price_numeric) == 0:
            return pd.Series(np.nan, index=price_data.index, dtype=np.float32)
        
        # 计算动量
        momentum = np.log(price_numeric / price_numeric.shift(window_days))
        
        # 重新索引到原始索引并转为float32
        momentum = momentum.reindex(price_data.index).astype(np.float32)
        
        return momentum
    except Exception as e:
        logger.warning(f"Price momentum calculation failed: {e}")
        return pd.Series(np.nan, index=price_data.index, dtype=np.float32)


def calculate_price_trend_gap(price_data: pd.Series, window_days: int = 60) -> pd.Series:
    """
    计算价格趋势偏离
    
    Args:
        price_data: 价格数据序列  
        window_days: EMA窗口（天）
        
    Returns:
        趋势偏离
    """
    try:
        # 确保价格数据是数值类型
        price_numeric = pd.to_numeric(price_data, errors='coerce').dropna()
        
        if len(price_numeric) == 0:
            return pd.Series(dtype=float, index=price_data.index)
        
        log_price = np.log(price_numeric)
        ema_trend = log_price.ewm(span=window_days).mean()
        gap = log_price - ema_trend
        
        # 重新索引到原始索引
        return gap.reindex(price_data.index)
    except Exception:
        return pd.Series(dtype=float, index=price_data.index)


def calculate_realized_volatility(price_data: pd.Series, window_days: int = 20) -> pd.Series:
    """
    计算实现波动率
    
    Args:
        price_data: 价格数据序列
        window_days: 波动率窗口（天）
        
    Returns:
        实现波动率
    """
    returns = np.log(price_data / price_data.shift(1))
    rvol = returns.rolling(window_days).std()
    
    return rvol


# ==================== 稳定币因子 ====================

def calculate_stablecoin_supply_level(supply_data: pd.Series) -> pd.Series:
    """
    计算稳定币供给水平
    
    Args:
        supply_data: 供给数据序列
        
    Returns:
        供给水平（取对数）
    """
    return np.log(supply_data.where(supply_data > 0, np.nan))


def calculate_stablecoin_growth(supply_data: pd.Series, window_days: int = 7) -> pd.Series:
    """
    计算稳定币增长率
    
    Args:
        supply_data: 供给数据序列
        window_days: 增长窗口（天）
        
    Returns:
        增长率
    """
    return np.log(supply_data / supply_data.shift(window_days))


def calculate_stablecoin_shock(supply_data: pd.Series, window_days: int = 30) -> pd.Series:
    """
    计算稳定币冲击
    
    Args:
        supply_data: 供给数据序列
        window_days: 冲击检测窗口（天）
        
    Returns:
        标准化冲击
    """
    supply_change = supply_data.diff()
    rolling_std = supply_change.rolling(window_days).std()
    shock = supply_change / rolling_std.where(rolling_std > 0, 1.0)
    
    return shock


# ==================== 地址数因子 ====================

def calculate_address_level(addr_data: pd.Series) -> pd.Series:
    """
    计算地址数水平
    
    Args:
        addr_data: 地址数据序列
        
    Returns:
        地址数水平（取对数）
    """
    return np.log(addr_data.where(addr_data > 0, np.nan))


def calculate_address_growth(addr_data: pd.Series, window_days: int = 7) -> pd.Series:
    """
    计算地址数增长率
    
    Args:
        addr_data: 地址数据序列
        window_days: 增长窗口（天）
        
    Returns:
        增长率
    """
    return np.log(addr_data / addr_data.shift(window_days))


def calculate_address_trend_gap(addr_data: pd.Series, window_days: int = 90) -> pd.Series:
    """
    计算地址数趋势偏离
    
    Args:
        addr_data: 地址数据序列
        window_days: EMA窗口（天）
        
    Returns:
        趋势偏离
    """
    log_addr = np.log(addr_data.where(addr_data > 0, np.nan))
    ema_trend = log_addr.ewm(span=window_days).mean()
    gap = log_addr - ema_trend
    
    return gap


# ==================== BTC流入流出因子 ====================

def calculate_flow_level(flow_data: pd.Series) -> pd.Series:
    """
    计算BTC流入流出水平
    
    Args:
        flow_data: 流入流出数据序列
        
    Returns:
        标准化流入流出
    """
    return flow_data.copy()


def calculate_flow_shock(flow_data: pd.Series, window_days: int = 7) -> pd.Series:
    """
    计算BTC流入流出冲击
    
    Args:
        flow_data: 流入流出数据序列
        window_days: 冲击检测窗口（天）
        
    Returns:
        标准化冲击
    """
    flow_mean = flow_data.rolling(window_days).mean()
    flow_std = flow_data.rolling(window_days).std()
    shock = (flow_data - flow_mean) / flow_std.where(flow_std > 0, 1.0)
    
    return shock


def calculate_flow_persist(flow_data: pd.Series, window_days: int = 3) -> pd.Series:
    """
    计算BTC流入流出持续性
    
    Args:
        flow_data: 流入流出数据序列
        window_days: 持续窗口（天）
        
    Returns:
        累计流入流出
    """
    return flow_data.rolling(window_days).sum()


# ==================== 跨资产组合因子 ====================

def calculate_m2_dxy_combination(m2_factor: pd.Series, dxy_factor: pd.Series, 
                                lag_periods: int = 0) -> pd.Series:
    """
    计算M2-DXY组合因子
    
    Args:
        m2_factor: M2因子序列
        dxy_factor: DXY因子序列
        lag_periods: M2滞后期（分钟）
        
    Returns:
        组合因子
    """
    if lag_periods > 0:
        m2_lagged = m2_factor.shift(lag_periods)
    else:
        m2_lagged = m2_factor
    
    # 标准化后相减
    m2_z = zscore_clip(m2_lagged)
    dxy_z = zscore_clip(dxy_factor)
    
    return m2_z - dxy_z


def calculate_dollar_carry(ffr_factor: pd.Series, dxy_factor: pd.Series) -> pd.Series:
    """
    计算美元套利因子
    
    Args:
        ffr_factor: FFR因子序列
        dxy_factor: DXY因子序列
        
    Returns:
        美元套利因子
    """
    ffr_z = zscore_clip(ffr_factor)
    dxy_z = zscore_clip(dxy_factor)
    
    return ffr_z + dxy_z


def calculate_risk_on_signal(gold_factor: pd.Series, dxy_factor: pd.Series) -> pd.Series:
    """
    计算风险偏好信号
    
    Args:
        gold_factor: 黄金因子序列（动量）
        dxy_factor: DXY因子序列（动量）
        
    Returns:
        风险偏好信号（金价弱+美元弱=风险偏好上升）
    """
    gold_z = zscore_clip(gold_factor * (-1))  # 黄金弱为正信号
    dxy_z = zscore_clip(dxy_factor * (-1))    # 美元弱为正信号
    
    return gold_z + dxy_z


# ==================== 分类信号检测辅助函数 ====================

def should_treat_as_categorical(factor_series: pd.Series, factor_name: str) -> bool:
    """
    严格判断因子是否应作为分类变量处理（防止OOM的保守策略）
    
    Args:
        factor_series: 因子序列
        factor_name: 因子名称
        
    Returns:
        bool: 是否为分类因子
    """
    # 1) 事件型白名单：确认为突破/信号型的因子前缀
    EVENT_PREFIX = (
        "BB_Breakthrough_", "KC_Breakthrough_", "ATR_Breakthrough_",
        "Choppiness_Breakthrough_Trend_", "Choppiness_Breakthrough_Sideways_", 
        "Box_Breakthrough_", "DC_Breakthrough_",
        "Sign_Change_", "Fractals_Up_", "Fractals_Down_"
    )
    
    if any(factor_name.startswith(p) for p in EVENT_PREFIX):
        # 即便在白名单中，仍需低基数约束，防止异常
        nunique = factor_series.nunique(dropna=True)
        return nunique <= 5
    
    # 2) 连续变量黑名单：明确为连续性质的因子关键词
    CONTINUOUS_KEYWORDS = (
        "TrendGap", "Mom", "Momentum", "_RVol", "Delta", "Growth", "Shock",
        "Level", "Basis", "Spread", "Dev", "Slope", "Ratio", "Vol", "Volatility",
        "M2_", "FFR_", "Gold_", "DXY_", "Stb_", "Addr_", "Flow_",
        "VWAP", "MA_", "EMA_", "SMA_", "ATR_", "RSI_", "MACD_",
        "Bollinger_", "Keltner_", "Donchian_", "_dir", "_vol"
    )
    
    if any(kw in factor_name for kw in CONTINUOUS_KEYWORDS):
        return False
    
    # 3) 严格数值阈值：只允许极少数唯一值的序列作为分类
    non_na_values = factor_series.dropna()
    if len(non_na_values) == 0:
        return False
        
    nunique = len(non_na_values.unique())
    total_count = len(non_na_values)
    unique_ratio = nunique / total_count
    
    # 非常严格的条件：
    # - 唯一值数量 ≤ 5
    # - 唯一值占比 ≤ 0.1% (避免高基数分类变量)
    if nunique <= 5 and unique_ratio <= 1e-3:
        return True
    
    return False


def is_categorical_factor(factor_series: pd.Series, factor_name: str, 
                         keywords: list, max_unique_values: int = 5,
                         force_categorical: list = None) -> bool:
    """
    保持向后兼容的分类因子判断函数（内部调用新的严格函数）
    
    Args:
        factor_series: 因子序列
        factor_name: 因子名称
        keywords: 分类关键词列表（现已内置，参数保留兼容性）
        max_unique_values: 最大唯一值数量阈值（现固定为5）
        force_categorical: 强制指定为分类的因子名称列表
        
    Returns:
        bool: 是否为分类因子
    """
    # 强制分类列表检查
    if force_categorical and factor_name in force_categorical:
        # 即便强制指定，也要检查是否超出安全阈值
        nunique = factor_series.nunique(dropna=True)
        if nunique > 50:
            logger.warning(f"Factor {factor_name} in force_categorical but has {nunique} unique values, treating as continuous for safety")
            return False
        return True
    
    # 调用新的严格判断函数
    return should_treat_as_categorical(factor_series, factor_name)


def detect_categorical_automatically(factor_dict: dict, keywords: list, 
                                   max_unique_values: int = 20,
                                   force_categorical: list = None) -> dict:
    """
    自动检测所有因子中的分类变量
    
    Args:
        factor_dict: 因子字典 {name: series}
        keywords: 分类关键词列表  
        max_unique_values: 最大唯一值数量阈值
        force_categorical: 强制指定为分类的因子名称列表
        
    Returns:
        dict: {'categorical': [...], 'continuous': [...]}
    """
    categorical_factors = []
    continuous_factors = []
    
    for factor_name, factor_series in factor_dict.items():
        if is_categorical_factor(factor_series, factor_name, keywords, 
                               max_unique_values, force_categorical):
            categorical_factors.append(factor_name)
        else:
            continuous_factors.append(factor_name)
    
    return {
        'categorical': categorical_factors,
        'continuous': continuous_factors
    }


def validate_categorical_detection(factor_series: pd.Series, factor_name: str) -> dict:
    """
    验证分类检测结果的合理性
    
    Args:
        factor_series: 因子序列
        factor_name: 因子名称
        
    Returns:
        dict: 验证结果信息
    """
    non_na_values = factor_series.dropna()
    
    if len(non_na_values) == 0:
        return {'valid': False, 'reason': 'No valid data'}
    
    unique_count = len(non_na_values.unique())
    total_count = len(non_na_values)
    value_counts = non_na_values.value_counts()
    
    info = {
        'valid': True,
        'unique_count': unique_count,
        'total_count': total_count,
        'unique_ratio': unique_count / total_count,
        'top_value_ratio': value_counts.iloc[0] / total_count,
        'entropy': -sum((count/total_count) * np.log2(count/total_count) 
                       for count in value_counts.values),
        'data_type': str(non_na_values.dtype),
        'value_range': (non_na_values.min(), non_na_values.max())
    }
    
    # 验证是否适合作为分类变量
    warnings = []
    if info['unique_count'] > 50:
        warnings.append(f"High unique count: {info['unique_count']}")
    if info['unique_ratio'] > 0.5:
        warnings.append(f"High unique ratio: {info['unique_ratio']:.3f}")
    if info['entropy'] > 4:
        warnings.append(f"High entropy: {info['entropy']:.3f}")
    
    info['warnings'] = warnings
    info['recommended_categorical'] = len(warnings) <= 1
    
    return info


# ==================== 时间序列友好的目标编码 ====================

def validate_ts_safety(factor_series: pd.Series, factor_name: str) -> dict:
    """
    验证时间序列因子安全性，检查是否存在未来数据泄露风险
    
    Args:
        factor_series: 因子序列
        factor_name: 因子名称
    
    Returns:
        dict: 验证结果 {'is_safe': bool, 'warnings': list, 'info': dict}
    """
    warnings = []
    info = {}
    
    # 1. 检查前瞻性偏差：因子值不应该在最新数据点异常突变
    recent_change = abs(factor_series.iloc[-1] - factor_series.iloc[-10:].mean())
    max_historical_change = factor_series.rolling(10).std().max()
    
    if recent_change > 3 * max_historical_change:
        warnings.append(f"Recent value change ({recent_change:.4f}) exceeds 3x historical volatility")
    
    # 2. 检查缺失值模式：不应该在历史中间大量连续缺失
    missing_blocks = []
    in_missing_block = False
    block_start = None
    
    for i, val in enumerate(factor_series.isna()):
        if val and not in_missing_block:
            in_missing_block = True
            block_start = i
        elif not val and in_missing_block:
            in_missing_block = False
            missing_blocks.append((block_start, i-1))
    
    large_missing_blocks = [(start, end) for start, end in missing_blocks if end - start > 100]
    if large_missing_blocks:
        warnings.append(f"Found {len(large_missing_blocks)} large missing blocks (>100 points)")
        info['large_missing_blocks'] = large_missing_blocks
    
    # 3. 检查因子值分布合理性
    non_na_values = factor_series.dropna()
    if len(non_na_values) > 0:
        info['value_range'] = (non_na_values.min(), non_na_values.max())
        info['std'] = non_na_values.std()
        
        # 检查是否超出合理范围（如z-score应在[-5,5]）
        if abs(non_na_values.min()) > 10 or abs(non_na_values.max()) > 10:
            warnings.append(f"Factor values outside reasonable range: [{non_na_values.min():.4f}, {non_na_values.max():.4f}]")
    
    # 4. 检查时间序列连续性
    time_gaps = factor_series.index.to_series().diff().dropna()
    irregular_gaps = time_gaps[time_gaps > time_gaps.median() * 3]
    if len(irregular_gaps) > 0:
        warnings.append(f"Found {len(irregular_gaps)} irregular time gaps")
        info['irregular_gaps'] = len(irregular_gaps)
    
    is_safe = len(warnings) == 0
    
    return {
        'is_safe': is_safe,
        'warnings': warnings,
        'info': info
    }


def memory_safe_target_encoding(categorical_series: pd.Series, 
                               target_series: pd.Series,
                               max_categories: int = 50,
                               min_category_count: int = 100,
                               chunk_size: int = 200000,
                               n_splits: int = 5, 
                               expanding_window: bool = True,
                               smoothing: float = 1.0) -> pd.Series:
    """
    内存安全的时间序列目标编码
    
    Args:
        categorical_series: 分类变量序列
        target_series: 目标变量序列
        max_categories: 最大保留类别数（topK频率截断）
        min_category_count: 单类别最小样本数
        chunk_size: 分块处理大小
        n_splits: 时间序列拆分数
        expanding_window: True=扩展窗口，False=滑动窗口
        smoothing: 贝叶斯平滑参数
        
    Returns:
        编码后的序列
    """
    import gc
    
    # 预检查：拒绝超高基数的分类变量
    nunique = categorical_series.nunique(dropna=True)
    if nunique > 1000:
        logger.warning(f"Category count too high ({nunique}), falling back to continuous treatment")
        return pd.Series(0.0, index=categorical_series.index, dtype=np.float32)
    
    # 去除缺失值
    valid_mask = categorical_series.notna() & target_series.notna()
    cat_clean = categorical_series[valid_mask]
    target_clean = target_series[valid_mask]
    
    if len(cat_clean) == 0:
        return pd.Series(0.0, index=categorical_series.index, dtype=np.float32)
    
    # TopK频率截断：只保留最常见的类别
    value_counts = cat_clean.value_counts()
    frequent_categories = value_counts.head(max_categories)
    
    # 过滤低频类别
    frequent_categories = frequent_categories[frequent_categories >= min_category_count]
    
    if len(frequent_categories) == 0:
        logger.warning("No categories meet minimum count requirement, using global mean")
        global_mean = target_clean.mean()
        return pd.Series(global_mean, index=categorical_series.index, dtype=np.float32)
    
    # 重新编码：低频类别归为 '__OTHER__'
    cat_recoded = cat_clean.copy()
    mask_other = ~cat_recoded.isin(frequent_categories.index)
    cat_recoded.loc[mask_other] = '__OTHER__'
    
    logger.info(f"Target encoding: {nunique} -> {len(frequent_categories)} categories (+ OTHER)")
    
    # 全局均值作为默认值
    global_mean = np.float32(target_clean.mean())
    
    # 如果数据量很大，使用分块处理
    if len(cat_recoded) > chunk_size:
        return _chunked_target_encoding(
            cat_recoded, target_clean, categorical_series.index,
            chunk_size, n_splits, expanding_window, global_mean, smoothing
        )
    else:
        return _direct_target_encoding(
            cat_recoded, target_clean, categorical_series.index,
            n_splits, expanding_window, global_mean, smoothing
        )


def _chunked_target_encoding(cat_recoded: pd.Series, target_clean: pd.Series, 
                           original_index: pd.Index, chunk_size: int,
                           n_splits: int, expanding_window: bool,
                           global_mean: float, smoothing: float) -> pd.Series:
    """分块目标编码处理"""
    import gc
    
    # 初始化结果
    encoded = pd.Series(global_mean, index=original_index, dtype=np.float32)
    
    n_samples = len(cat_recoded)
    n_chunks = (n_samples + chunk_size - 1) // chunk_size
    
    logger.info(f"Processing {n_samples} samples in {n_chunks} chunks")
    
    for chunk_idx in range(n_chunks):
        start_idx = chunk_idx * chunk_size
        end_idx = min((chunk_idx + 1) * chunk_size, n_samples)
        
        # 提取当前块
        chunk_cat = cat_recoded.iloc[start_idx:end_idx]
        chunk_target = target_clean.iloc[start_idx:end_idx]
        
        # 对当前块进行编码
        chunk_encoded = _direct_target_encoding(
            chunk_cat, chunk_target, chunk_cat.index,
            max(1, n_splits // 2),  # 减少分块内的折数
            expanding_window, global_mean, smoothing
        )
        
        # 更新结果
        encoded.loc[chunk_encoded.index] = chunk_encoded
        
        # 清理内存
        del chunk_cat, chunk_target, chunk_encoded
        gc.collect()
        
        if (chunk_idx + 1) % 10 == 0:
            logger.info(f"Processed {chunk_idx + 1}/{n_chunks} chunks")
    
    return encoded


def _direct_target_encoding(cat_clean: pd.Series, target_clean: pd.Series,
                          original_index: pd.Index, n_splits: int,
                          expanding_window: bool, global_mean: float,
                          smoothing: float) -> pd.Series:
    """直接目标编码处理（小数据量）"""
    # 初始化结果
    encoded = pd.Series(global_mean, index=original_index, dtype=np.float32)
    
    # 时间序列拆分
    n_samples = len(cat_clean)
    fold_size = max(1, n_samples // n_splits)
    
    for fold in range(n_splits):
        # 验证集范围
        val_start = fold * fold_size
        val_end = min((fold + 1) * fold_size, n_samples)
        if fold == n_splits - 1:
            val_end = n_samples
            
        if expanding_window:
            # 扩展窗口：训练集从开始到验证集开始
            train_end = val_start
            if train_end < 50:  # 最小训练集大小
                continue
            train_indices = list(range(train_end))
        else:
            # 滑动窗口：固定大小的训练窗口
            train_start = max(0, val_start - fold_size)
            train_end = val_start
            if train_end - train_start < 50:
                continue
            train_indices = list(range(train_start, train_end))
        
        val_indices = list(range(val_start, val_end))
        
        if len(train_indices) == 0 or len(val_indices) == 0:
            continue
            
        # 获取训练和验证数据
        train_cat = cat_clean.iloc[train_indices]
        train_target = target_clean.iloc[train_indices]
        
        # 计算训练集中每个类别的均值和计数
        if len(train_cat) == 0:
            continue
            
        category_stats = train_target.groupby(train_cat).agg(['mean', 'count'])
        
        # 对验证集进行编码
        for val_i in val_indices:
            cat_value = cat_clean.iloc[val_i]
            original_idx = cat_clean.index[val_i]
            
            if cat_value in category_stats.index:
                cat_mean = category_stats.loc[cat_value, 'mean']
                cat_count = category_stats.loc[cat_value, 'count']
                
                # 贝叶斯平滑
                smoothed_mean = (cat_count * cat_mean + smoothing * global_mean) / (cat_count + smoothing)
                encoded.loc[original_idx] = np.float32(smoothed_mean)
            else:
                encoded.loc[original_idx] = np.float32(global_mean)
    
    return encoded


def time_series_target_encoding(categorical_series: pd.Series, 
                                target_series: pd.Series,
                                n_splits: int = 5, 
                                expanding_window: bool = True,
                                min_samples_leaf: int = 50, 
                                smoothing: float = 1.0) -> pd.Series:
    """
    向后兼容的目标编码函数（内部调用内存安全版本）
    """
    return memory_safe_target_encoding(
        categorical_series, target_series,
        max_categories=50, min_category_count=min_samples_leaf,
        chunk_size=200000, n_splits=n_splits,
        expanding_window=expanding_window, smoothing=smoothing
    )


# ==================== 突破型因子计算函数 ====================

def bollinger_breakthrough(close: pd.Series, period: int, std_dev: float, 
                          breakthrough_type: str = 'both') -> pd.Series:
    """
    布林带突破型因子
    
    Args:
        close: 收盘价序列
        period: 移动平均周期
        std_dev: 标准差倍数
        breakthrough_type: 'upper', 'lower', 'both'
    
    Returns:
        突破型因子：通道内为0，通道外保持原始价格偏离值
    """
    # 计算布林带
    middle = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    
    # 计算相对偏离
    price_deviation = safe_divide(close - middle, middle, default_value=0.0)
    
    # 突破逻辑：通道内设为0，通道外保持原值
    breakthrough_factor = price_deviation.copy()
    
    if breakthrough_type == 'upper':
        # 价格在上轨以下时设为0
        breakthrough_factor = breakthrough_factor.where(close > upper, 0)
    elif breakthrough_type == 'lower':
        # 价格在下轨以上时设为0
        breakthrough_factor = breakthrough_factor.where(close < lower, 0)
    else:  # 'both'情况
        # 只有完全在通道外才保留值
        in_channel = (close >= lower) & (close <= upper)
        breakthrough_factor = breakthrough_factor.where(~in_channel, 0)
    
    return breakthrough_factor


def keltner_breakthrough(close: pd.Series, high: pd.Series, low: pd.Series,
                        period: int, atr_mult: float,
                        breakthrough_type: str = 'both') -> pd.Series:
    """
    肯特纳通道突破型因子
    
    通道内为0，通道外保持价格相对中轨的偏离值
    """
    # 计算肯特纳通道
    middle = close.ewm(span=period).mean()
    
    # 计算ATR
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.ewm(span=period).mean()
    
    upper = middle + atr_mult * atr
    lower = middle - atr_mult * atr
    
    # 计算相对偏离
    price_deviation = safe_divide(close - middle, middle, default_value=0.0)
    
    # 突破逻辑
    breakthrough_factor = price_deviation.copy()
    
    if breakthrough_type == 'upper':
        breakthrough_factor = breakthrough_factor.where(close > upper, 0)
    elif breakthrough_type == 'lower':
        breakthrough_factor = breakthrough_factor.where(close < lower, 0)
    else:  # 'both'
        in_channel = (close >= lower) & (close <= upper)
        breakthrough_factor = breakthrough_factor.where(~in_channel, 0)
    
    return breakthrough_factor


def donchian_breakthrough(close: pd.Series, high: pd.Series, low: pd.Series,
                         period: int, breakthrough_type: str = 'both') -> pd.Series:
    """
    唐奇安通道突破型因子
    
    通道内为0，通道外保持价格相对通道中位的偏离值
    """
    # 计算唐奇安通道
    upper = high.rolling(period).max()
    lower = low.rolling(period).min()
    middle = (upper + lower) / 2
    
    # 计算相对偏离
    price_deviation = safe_divide(close - middle, middle, default_value=0.0)
    
    # 突破逻辑
    breakthrough_factor = price_deviation.copy()
    
    if breakthrough_type == 'upper':
        breakthrough_factor = breakthrough_factor.where(close > upper, 0)
    elif breakthrough_type == 'lower':
        breakthrough_factor = breakthrough_factor.where(close < lower, 0)
    else:  # 'both'
        in_channel = (close >= lower) & (close <= upper)
        breakthrough_factor = breakthrough_factor.where(~in_channel, 0)
    
    return breakthrough_factor


def atr_channel_breakthrough(close: pd.Series, high: pd.Series, low: pd.Series,
                           period: int, atr_mult: float,
                           breakthrough_type: str = 'both') -> pd.Series:
    """
    ATR动态通道突破型因子
    
    以移动平均±ATR倍数构建动态通道，通道内为0，通道外保持偏离值
    """
    # 计算移动平均
    middle = close.rolling(period).mean()
    
    # 计算ATR
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(period).mean()
    
    upper = middle + atr_mult * atr
    lower = middle - atr_mult * atr
    
    # 计算相对偏离
    price_deviation = safe_divide(close - middle, middle, default_value=0.0)
    
    # 突破逻辑
    breakthrough_factor = price_deviation.copy()
    
    if breakthrough_type == 'upper':
        breakthrough_factor = breakthrough_factor.where(close > upper, 0)
    elif breakthrough_type == 'lower':
        breakthrough_factor = breakthrough_factor.where(close < lower, 0)
    else:  # 'both'
        in_channel = (close >= lower) & (close <= upper)
        breakthrough_factor = breakthrough_factor.where(~in_channel, 0)
    
    return breakthrough_factor


def choppiness_breakthrough(high: pd.Series, low: pd.Series, close: pd.Series,
                          period: int, trend_threshold: float = 38.2,
                          sideways_threshold: float = 61.8) -> Tuple[pd.Series, pd.Series]:
    """
    震荡指数突破型因子
    
    Returns:
        trend_breakthrough: 趋势突破因子（震荡区间内为0）
        sideways_breakthrough: 震荡突破因子（趋势区间内为0）
    """
    # 计算震荡指数
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_sum = true_range.rolling(period).sum()
    
    highest_high = high.rolling(period).max()
    lowest_low = low.rolling(period).min()
    
    # 避免除零错误
    range_diff = highest_high - lowest_low
    range_diff = range_diff.where(range_diff > 1e-8, 1e-8)
    
    choppiness = 100 * (np.log10(atr_sum / range_diff) / np.log10(period))
    
    # 趋势突破因子：只在趋势状态（CI < 38.2）时保留震荡指数值
    trend_breakthrough = choppiness.where(choppiness < trend_threshold, 0)
    
    # 震荡突破因子：只在震荡状态（CI > 61.8）时保留震荡指数值  
    sideways_breakthrough = choppiness.where(choppiness > sideways_threshold, 0)
    
    return trend_breakthrough, sideways_breakthrough


def box_breakthrough(close: pd.Series, high: pd.Series, low: pd.Series,
                    period: int) -> pd.Series:
    """
    箱体突破型因子
    
    箱体内为0，突破箱体时保留价格相对箱体中位的偏离值
    """
    # 计算箱体边界
    box_high = high.rolling(period).max()
    box_low = low.rolling(period).min()
    box_middle = (box_high + box_low) / 2
    
    # 计算相对偏离
    price_deviation = safe_divide(close - box_middle, box_middle, default_value=0.0)
    
    # 突破逻辑：箱体内为0，箱体外保持偏离值
    in_box = (close >= box_low) & (close <= box_high)
    breakthrough_factor = price_deviation.where(~in_box, 0)
    
    return breakthrough_factor
