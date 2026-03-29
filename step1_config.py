#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step1_config.py
配置文件：定义因子构建的所有参数和路径
"""

import os

# ==================== 路径配置 ====================
BASE_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone"
DATA_DIR = os.path.join(BASE_DIR, "Dataset")
OUTPUT_DIR = BASE_DIR

# 数据文件路径
MAIN_DATA_FILE = "BTC_USDT_1m.csv"

# 高频辅助数据（1分钟频率，与主数据同频率）
HIGH_FREQ_DATA = {
    "premium": "BTCUSDT_premium_1m.csv",
    "index": "BTCUSDT_index_1m.csv", 
    "mark": "BTCUSDT_mark_1m.csv"
}

# 低频数据（需要衰减处理对齐到分钟级）
LOW_FREQ_DATA = {
    "funding": "BTCUSDT_funding_8h.csv",                  # 8小时资金费率
    "mvrv": "btc_mvrv.csv",                               # MVRV比率（日频）
    # 宏观数据源
    "m2sl": "M2SL.csv",                                    # 美国M2货币供给（月频）
    "fedfunds": "FEDFUNDS.csv",                            # 联邦基金利率（月频）
    "gold": "Gold Futures Historical Data.csv",           # 黄金期货（日频）
    "dxy": "US Dollar Index Historical Data.csv",         # 美元指数（日频）
    "btc_flow": "btc_flow_since_2024-01-11.csv",         # BTC交易所流入流出（日频）
    "stablecoin": "stablecoin_data.json",                 # 稳定币供给数据（JSON格式）
    "addresses": "n-unique-addresses.json"                 # 链上唯一地址数（JSON格式）
}

# ==================== 时间窗口配置 ====================
# 目标预测窗口（分钟）
H_DIR = 240   # 4小时方向预测
H_VOL = 360   # 6小时波动预测

# 移动窗口参数（基于step0结果优化）
LOOKBACK_WINDOWS = {
    'short': [5, 10, 15],      # 短期
    'medium': [30, 60, 120],   # 中期
    'long': [240, 360, 720]    # 长期
}

# ==================== 因子构建配置 ====================
# 每个指标最多构建的因子数量
MAX_FACTORS_PER_INDICATOR = 3

# 标准化参数
ZSCORE_WINDOW = 1440  # 24小时滚动窗口
CLIP_RANGE = [-5, 5]  # 截尾范围

# 低频数据衰减参数
DECAY_HALF_LIFE = 120  # 2小时半衰期

# 目标编码参数（内存优化版本）
TARGET_ENCODING_FOLDS = 5  # 5折交叉验证
MIN_SAMPLES_LEAF = 100     # 最小样本数（增加以减少内存使用）
MAX_CATEGORIES = 50        # 最大保留类别数（topK截断）
CHUNK_SIZE = 200000        # 分块处理大小

# 分类信号识别参数（严格限制，防止OOM）
CATEGORICAL_DETECTION = {
    'max_unique_values': 5,   # 最大唯一值数量（严格限制，防止内存溢出）
    'keywords': [
        # 原有关键词
        'Pattern_', 'Fractals_', 'Breakout_', 'Signal', 'Event',
        'ADX_Signal', 'TRIX_Signal', 'SuperTrend_Signal', 'Aroon_Signal',
        'RSI_Signal', 'Stoch_Signal', 'Williams_Signal', 'CCI_Signal',
        'Bollinger_Breakout', 'Keltner_Breakout', 'Donchian_Breakout',
        'MFI_Signal', 'Force_Index_Signal', 'Volume_Signal',
        'Box_Signal', 'Regression_Signal', 'VWAP_Signal',
        'Basis_Signal', 'Spread_Signal',
        # 新增关键词
        'Trend', 'Direction', 'State', 'Phase', 'Regime',
        'Bull', 'Bear', 'Neutral', 'Buy', 'Sell', 'Hold',
        'Up', 'Down', 'Flat', 'High', 'Low', 'Medium',
        'Entry', 'Exit', 'Long', 'Short', 'Cross'
    ],
    'force_categorical': []  # 强制指定为分类的因子名称列表
}

# ==================== 技术指标参数配置 ====================

# 移动平均类指标参数
MA_PERIODS = {
    'SMA': [20, 50, 200],
    'EMA': [12, 26, 50], 
    'WMA': [10, 20, 50],
    'VWMA': [20, 50, 100],
    'HMA': [14, 21, 55],
    'DEMA': [14, 21, 50],
    'TEMA': [14, 21, 50],
    'KAMA': [14, 21, 50]
}

# 振荡器类指标参数
OSCILLATOR_PARAMS = {
    'RSI': [6, 14, 21],
    'StochRSI': [14, 21, 50],
    'Stochastic': [14, 21, 50],
    'Williams': [14, 21, 50],
    'CCI': [14, 20, 50],
    'CMO': [14, 21, 50],
    'ROC': [12, 21, 50],
    'TSI': [25, 50, 100],
    'Ultimate': [7, 14, 28],
    'Awesome': [5, 34, 100],
    'PSY': [12, 24, 50]
}

# 趋势类指标参数  
TREND_PARAMS = {
    'ADX': [14, 21, 50],
    'TRIX': [14, 21, 50],
    'Parabolic_SAR': [0.02, 0.05, 0.2],
    'SuperTrend': [10, 14, 21],
    'Aroon': [14, 25, 50]
}

# MACD参数 (fast, slow, signal)
MACD_PARAMS = [
    (12, 26, 9),
    (8, 21, 5), 
    (19, 39, 9)
]

# 布林带参数 (period, std)
BOLLINGER_PARAMS = [
    (20, 2.0),
    (20, 1.5),
    (50, 2.0)
]

# 肯特纳通道参数 (period, atr_mult)
KELTNER_PARAMS = [
    (20, 2.0),
    (20, 1.5),
    (50, 2.0)
]

# 唐奇安通道参数
DONCHIAN_PARAMS = [20, 50, 100]

# 一目均衡云参数 (conversion, base, span2)
ICHIMOKU_PARAMS = [
    (9, 26, 52),
    (7, 22, 44),
    (10, 30, 60)
]

# 成交量指标参数
VOLUME_PARAMS = {
    'MFI': [14, 21, 50],
    'Force_Index': [13, 21, 50],
    'Ease_of_Movement': [14, 20, 50],
    'Volume_Rate': [10, 20, 50],
    'Chaikin_Oscillator': [3, 10, 20],
    'Klinger': [34, 55, 100]
}

# 波动率指标参数
VOLATILITY_PARAMS = {
    'ATR': [14, 21, 50],
    'Mass_Index': [9, 16, 25],
    'Choppiness': [14, 21, 50],
    'Historical_Vol': [20, 50, 100]
}

# 统计类指标参数
STATISTICAL_PARAMS = {
    'Autocorr': [5, 10, 20],
    'Skewness': [20, 50, 100],
    'Kurtosis': [20, 50, 100], 
    'Hurst': [50, 100, 200],
    'Entropy': [20, 50, 100],
    'Sign_Change': [10, 20, 50],
    'Range_Ratio': [14, 21, 50]
}

# ==================== 宏观因子参数配置 ====================

# M2 货币供给因子参数
M2_PARAMS = {
    'YoY_HalfLife': [10*1440, 20*1440, 40*1440],          # 10天、20天、40天半衰期（分钟）
    'MoM_HalfLife': [10*1440, 20*1440, 40*1440],          # 月环比半衰期
    'TrendGap_EMA': [6, 12, 24],                           # 趋势EMA窗口（月）
    'TrendGap_HalfLife': [20*1440, 40*1440],               # 趋势缺口半衰期
    'Lag_Periods': [0, 4*7*1440, 10*7*1440]               # 滞后期：0、4周、10周（分钟）
}

# 联邦基金利率因子参数
FFR_PARAMS = {
    'Level_HalfLife': [10*1440, 20*1440, 40*1440],        # 利率水平半衰期
    'Delta_Windows': [1, 3],                               # 变化窗口（月）
    'Delta_HalfLife': [10*1440, 20*1440],                 # 变化半衰期  
    'TrendGap_Window': 6,                                  # 趋势窗口（月）
    'TrendGap_HalfLife': [10*1440, 20*1440]               # 趋势缺口半衰期
}

# 黄金期货因子参数
GOLD_PARAMS = {
    'Mom_Windows': [5*1440, 20*1440, 60*1440],            # 动量窗口（分钟）
    'Mom_HalfLife': [3*1440, 7*1440],                     # 动量半衰期
    'TrendGap_Windows': [20*1440, 60*1440, 120*1440],     # 趋势缺口窗口
    'TrendGap_HalfLife': [7*1440, 14*1440],               # 趋势缺口半衰期
    'RVol_Windows': [10*1440, 20*1440, 60*1440],          # 实现波动率窗口
    'RVol_HalfLife': [7*1440, 14*1440]                    # 实现波动率半衰期
}

# 美元指数因子参数
DXY_PARAMS = {
    'Mom_Windows': [5*1440, 20*1440, 60*1440],            # 动量窗口（分钟）
    'Mom_HalfLife': [3*1440, 7*1440],                     # 动量半衰期
    'TrendGap_Windows': [20*1440, 60*1440, 120*1440],     # 趋势缺口窗口
    'TrendGap_HalfLife': [7*1440, 14*1440],               # 趋势缺口半衰期
    'RVol_Windows': [10*1440, 20*1440, 60*1440],          # 实现波动率窗口
    'RVol_HalfLife': [7*1440, 14*1440]                    # 实现波动率半衰期
}

# 稳定币供给因子参数
STABLECOIN_PARAMS = {
    'SupplyLevel_HalfLife': [3*1440, 7*1440, 14*1440],    # 供给水平半衰期
    'Growth_Windows': [7*1440, 30*1440],                   # 增长窗口（分钟）
    'Growth_HalfLife': [3*1440, 7*1440],                  # 增长半衰期
    'Shock_Window': 30*1440,                               # 冲击检测窗口（分钟）
    'Shock_HalfLife': [1*1440, 3*1440, 7*1440]            # 冲击半衰期
}

# 唯一地址因子参数  
ADDRESS_PARAMS = {
    'Level_HalfLife': [7*1440, 14*1440],                  # 地址数水平半衰期
    'Growth_Windows': [7*1440, 30*1440, 90*1440],         # 增长窗口
    'Growth_HalfLife': [3*1440, 7*1440],                  # 增长半衰期
    'TrendGap_Windows': [30*1440, 90*1440, 180*1440],     # 趋势缺口窗口
    'TrendGap_HalfLife': [7*1440, 14*1440]                # 趋势缺口半衰期
}

# BTC流入流出因子参数
BTC_FLOW_PARAMS = {
    'Level_HalfLife': [1*1440, 3*1440, 7*1440],           # 当日流入流出半衰期
    'Shock_Windows': [7*1440, 30*1440],                   # 冲击检测窗口
    'Shock_HalfLife': [1*1440, 3*1440],                   # 冲击半衰期
    'Persist_Window': 3*1440,                              # 持续窗口（3天）
    'Persist_HalfLife': [3*1440, 7*1440]                  # 持续半衰期
}

# 跨资产组合因子参数
CROSS_ASSET_PARAMS = {
    'M2_DXY_Lag': 10*7*1440,                              # M2-DXY滞后期（10周）
    'DollarCarry_HalfLife': [10*1440, 20*1440],           # 美元套利半衰期
    'RiskOn_HalfLife': [7*1440, 14*1440]                  # 风险偏好半衰期
}

# ==================== 新增缺失指标参数配置 ====================

# 资金流指标参数
MONEY_FLOW_PARAMS = {
    'Money_Flow_Ratio': [14, 30, 60]
}

# 量能指标参数（相对量能、量能变化率等）
VOLUME_ADVANCED_PARAMS = {
    'RVOL': [20, 60, 120],           # 相对量能
    'VROC': [10, 30, 60],            # 量能变化率  
    'Volume_Z': [20, 60, 120],       # 量能Z-score
    'Volume_CV': [20, 60, 120]       # 量能变异系数
}

# 吃单买卖比参数
TAKER_BS_PARAMS = {
    'Taker_BS_Ratio': [15, 60, 240]  # 15分钟、1小时、4小时
}

# 均线派生指标参数
MA_DERIVED_PARAMS = {
    'Dev_MA': [20, 50, 120],         # 相对均线偏离
    'Slope_MA': [10, 30, 60]         # 均线斜率
}

# KAMA效率比和平滑常数参数
KAMA_PARAMS = {
    'Efficiency_Ratio': [10, 20, 30],    # 效率比窗口
    'Smoothing_Constant': [(2, 30)]       # (fast, slow)
}

# 形态指标参数
PATTERN_PARAMS = {
    'Box_Ratio': [20, 60, 120],           # 箱体比率
    'Fractals': [(2, 2), (3, 3), (5, 5)] # (left, right)
}

# 回归通道偏离参数
REGRESSION_PARAMS = {
    'Regression_Channel_Dev': [20, 60, 120]
}

# VWAP相关指标参数
VWAP_PARAMS = {
    'Rolling_VWAP': [20, 60, 240],       # 滚动VWAP窗口
    'Session_VWAP': ['day'],             # 会话VWAP类型
    'Relative_VWAP_Dev': [20, 60, 240]   # 相对VWAP偏离窗口
}

# 基差/价差指标参数
BASIS_PARAMS = {
    'Mark_Spot_Basis': [30, 120, 360],      # Mark-Spot基差：30分钟、2小时、6小时
    'Index_Spot_Dev': [30, 120, 360],       # Index-Spot偏离
    'Mark_Index_Spread': [30, 120, 360],    # Mark-Index价差
    'Basis_Volatility': [60, 240, 720],     # 基差波动率
    'Basis_ZScore': [60, 240, 720]          # 基差Z-Score
}

# 斐波那契回撤水平
FIBONACCI_LEVELS = [0.236, 0.382, 0.618]

# ==================== 突破型因子参数配置 ====================

# 布林带突破参数 (period, std_dev)
BOLLINGER_BREAKTHROUGH_PARAMS = [
    (20, 2.0),   # 标准布林带
    (20, 1.5),   # 紧凑布林带  
    (50, 2.0)    # 长周期布林带
]

# 肯特纳通道突破参数 (period, atr_mult)
KELTNER_BREAKTHROUGH_PARAMS = [
    (20, 2.0),   # 标准肯特纳通道
    (20, 1.5),   # 紧凑肯特纳通道
    (50, 2.0)    # 长周期肯特纳通道
]

# 唐奇安通道突破参数
DONCHIAN_BREAKTHROUGH_PARAMS = [20, 50, 100]

# ATR动态通道突破参数 (period, atr_mult)
ATR_CHANNEL_BREAKTHROUGH_PARAMS = [
    (14, 1.0),   # 1倍ATR通道
    (14, 2.0),   # 2倍ATR通道
    (21, 1.5)    # 中期1.5倍ATR通道
]

# 震荡指数突破阈值
CHOPPINESS_BREAKTHROUGH_PARAMS = {
    'periods': [14, 21, 50],
    'trend_threshold': 38.2,      # 低于此值认为趋势
    'sideways_threshold': 61.8    # 高于此值认为震荡
}

# 箱体比率突破参数
BOX_BREAKTHROUGH_PARAMS = [20, 60, 120]

# ==================== 输出配置 ====================
OUTPUT_FILES = {
    'factors': 'step1_factors.csv',
    'factor_info': 'step1_factor_info.csv',
    'correlation_matrix': 'step1_factor_corr.csv'
}

# 日志配置
LOG_LEVEL = 'INFO'
LOG_FILE = 'step1_factor_construction.log'

# ==================== 因子分组配置 ====================
FACTOR_GROUPS = {
    'trend': ['SMA', 'EMA', 'WMA', 'MACD', 'ADX', 'TRIX', 'Parabolic_SAR',
              'Ichimoku', 'SuperTrend', 'Dev_MA', 'Slope_MA'],
    'momentum': ['RSI', 'Stochastic', 'StochRSI', 'Williams', 'CCI', 'ROC',
                 'TSI', 'Ultimate', 'Awesome', 'CMO', 'PSY', 'Efficiency_Ratio'],
    'volatility': ['Bollinger', 'ATR', 'Keltner', 'Donchian', 'Mass_Index',
                   'Choppiness', 'Historical_Vol', 'Box_Ratio',
                   'BB_Breakthrough', 'KC_Breakthrough', 'DC_Breakthrough', 
                   'ATR_Breakthrough', 'Choppiness_Breakthrough', 'Box_Breakthrough'],
    'volume': ['OBV', 'MFI', 'Force_Index', 'Chaikin', 'Ease_of_Movement',
               'Volume_Rate', 'Klinger', 'NVI', 'PVI', 'Money_Flow_Ratio',
               'RVOL', 'VROC', 'Volume_Z', 'Volume_CV', 'Taker_BS_Ratio'],
    'statistical': ['Autocorr', 'Skewness', 'Kurtosis', 'Hurst', 'Entropy',
                    'Sign_Change', 'Range_Ratio', 'Regression_Channel_Dev'],
    'price_action': ['Fractals', 'Breakout', 'Heikin_Ashi',
                     'Candlestick_Patterns', 'Rolling_VWAP', 'Session_VWAP',
                     'Relative_VWAP_Dev'],
    'basis': ['Mark_Spot_Basis', 'Index_Spot_Dev', 'Mark_Index_Spread',
              'Basis_Volatility', 'Basis_ZScore'],
    'macro': ['Funding_Rate', 'MVRV', 'Premium'],
    'macro_external': ['M2_YoY', 'M2_MoM_SAAR', 'M2_TrendGap', 
                      'FFR_Level', 'FFR_Delta', 'FFR_TrendGap',
                      'Gold_Mom', 'Gold_TrendGap', 'Gold_RVol',
                      'DXY_Mom', 'DXY_TrendGap', 'DXY_RVol'],
    'onchain': ['Stb_SupplyLevel', 'Stb_Growth', 'Stb_Shock',
               'Addr_Level', 'Addr_Growth', 'Addr_TrendGap',
               'Flow_Level', 'Flow_Shock', 'Flow_Persist'],
    'cross_asset': ['M2_DXY_Lag10w', 'DollarCarry', 'RX_RiskOn',
                   'StbDemandUSD', 'NetDemand', 'FlowUSD']
}

# ==================== 验证配置 ====================
# 数据完整性检查
MIN_DATA_POINTS = 10000  # 最少数据点数
MAX_MISSING_RATIO = 0.1  # 最大缺失比例

# 因子质量检查
MIN_FACTOR_STD = 1e-6    # 最小标准差
MAX_FACTOR_CORR = 0.95   # 最大相关性阈值
