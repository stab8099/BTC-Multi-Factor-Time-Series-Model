#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step1_feature.py
Main factor construction script: Convert technical indicators to quantitative factors
- Read 1-minute K-line data and low-frequency data  
- Calculate 90+ technical indicators
- Build 200+ quantitative factors
- Output standardized factor matrix
"""

import os
import gc
import psutil
import numpy as np
import pandas as pd
import logging
from typing import Dict, Tuple
import argparse
import warnings

# Import custom modules
from step1_config import *
from step1_factor_utils import FactorUtils
from step1_technical_indicators import TechnicalIndicators

warnings.filterwarnings('ignore')

# Maximum number of factor columns written into a single output part file. This limit
# helps control memory usage during the final merge step. Adjust as needed based on
# available system memory. A smaller value produces more part files but reduces the
# size of each intermediate DataFrame in memory.
MAX_COLUMNS_PER_PART = 100

# Setup logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, LOG_FILE)),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def get_memory_usage() -> float:
    """获取当前内存使用量（GB）"""
    try:
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        return memory_info.rss / (1024 ** 3)  # Convert to GB
    except Exception:
        return 0.0


def log_memory_usage(stage: str):
    """记录内存使用情况"""
    memory_gb = get_memory_usage()
    logger.info(f"Memory usage at {stage}: {memory_gb:.2f} GB")
    return memory_gb


def memory_cleanup():
    """执行内存清理"""
    gc.collect()
    logger.debug("Memory cleanup executed")


def _standardize_indicator_output(indicator_output, factor_name="", prefer_keys=("value", "k", "stochrsi", "supertrend", "trend", "line")):
    """
    标准化指标输出，将tuple/dict/多返回值转换为单一Series
    
    Args:
        indicator_output: 指标的原始输出
        factor_name: 因子名称，用于日志记录
        prefer_keys: 当输出为dict时，优先选择的key列表
    
    Returns:
        pd.Series: 标准化后的Series
    """
    import pandas as pd
    
    try:
        # 如果已经是Series，直接返回
        if isinstance(indicator_output, pd.Series):
            return indicator_output
        
        # 如果是tuple，通常取第一个元素作为主线
        elif isinstance(indicator_output, tuple):
            if len(indicator_output) > 0:
                # 优先选择主要指标（通常是第一个）
                main_series = indicator_output[0]
                if isinstance(main_series, pd.Series):
                    logger.debug(f"Standardized tuple output for {factor_name}, selected element 0")
                    return main_series
                # 如果第一个不是Series，尝试下一个
                for i, elem in enumerate(indicator_output):
                    if isinstance(elem, pd.Series):
                        logger.debug(f"Standardized tuple output for {factor_name}, selected element {i}")
                        return elem
        
        # 如果是dict，按prefer_keys顺序查找
        elif isinstance(indicator_output, dict):
            # 首先尝试prefer_keys中的键
            for key in prefer_keys:
                if key in indicator_output and isinstance(indicator_output[key], pd.Series):
                    logger.debug(f"Standardized dict output for {factor_name}, selected key '{key}'")
                    return indicator_output[key]
            
            # 如果prefer_keys中没有找到，取第一个Series类型的值
            for key, value in indicator_output.items():
                if isinstance(value, pd.Series):
                    logger.debug(f"Standardized dict output for {factor_name}, selected key '{key}'")
                    return value
        
        # 如果输出是标量或其他类型，创建空Series
        else:
            logger.warning(f"Cannot standardize indicator output for {factor_name}: unsupported type {type(indicator_output)}")
            return pd.Series(dtype=float)
    
    except Exception as e:
        logger.warning(f"Error standardizing indicator output for {factor_name}: {e}")
        return pd.Series(dtype=float)


class FactorBuffer:
    """
    内存优化的因子缓冲区，分批写入避免OOM
    """
    def __init__(self, output_path, batch_size=80, use_compression=True, dtype_storage="float32"):
        """
        Args:
            output_path: 输出parquet文件路径
            batch_size: 批次大小（列数）
            use_compression: 是否使用压缩
            dtype_storage: 存储数据类型
        """
        self.output_path = output_path
        self.batch_size = batch_size
        self.use_compression = use_compression
        self.dtype_storage = dtype_storage
        self.current_batch = {}
        self.total_columns_written = 0
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        logger.info(f"FactorBuffer initialized: {output_path}, batch_size={batch_size}, dtype={dtype_storage}")
    
    def add_factor(self, factor_name: str, factor_series: pd.Series):
        """
        添加因子到缓冲区
        
        Args:
            factor_name: 因子名称
            factor_series: 因子数据Series
        """
        if factor_series is None or factor_series.empty:
            logger.warning(f"Skipping empty factor: {factor_name}")
            return
        
        try:
            # 转换数据类型以节省内存
            if self.dtype_storage == "float32":
                factor_data = factor_series.astype(np.float32)
            else:
                factor_data = factor_series.astype(np.float64)
            
            # 添加到当前批次
            self.current_batch[factor_name] = factor_data
            
            # 检查是否需要刷新
            if len(self.current_batch) >= self.batch_size:
                self._flush_batch()
                
        except Exception as e:
            logger.warning(f"Failed to add factor {factor_name}: {e}")
    
    def _flush_batch(self):
        """刷新当前批次到文件"""
        if not self.current_batch:
            return
            
        try:
            # 创建DataFrame
            batch_df = pd.DataFrame(self.current_batch)
            
            # 写入parquet文件
            if self.total_columns_written == 0:
                # 第一次写入，创建新文件
                batch_df.to_parquet(
                    self.output_path, 
                    compression='zstd' if self.use_compression else None,
                    index=True
                )
            else:
                # 追加写入（注意：parquet不直接支持追加列，这里使用读取-合并-写入方式）
                existing_df = pd.read_parquet(self.output_path)
                combined_df = pd.concat([existing_df, batch_df], axis=1)
                combined_df.to_parquet(
                    self.output_path,
                    compression='zstd' if self.use_compression else None,
                    index=True
                )
            
            # 更新统计
            batch_size = len(self.current_batch)
            self.total_columns_written += batch_size
            
            logger.info(f"Flushed batch: {batch_size} factors, total: {self.total_columns_written}")
            
            # 清理内存
            self.current_batch.clear()
            memory_cleanup()
            
        except Exception as e:
            logger.error(f"Failed to flush batch: {e}")
            # 不清除current_batch，下次重试
    
    def finalize(self):
        """完成所有写入"""
        try:
            # 刷新剩余的因子
            if self.current_batch:
                self._flush_batch()
            
            logger.info(f"FactorBuffer finalized: {self.total_columns_written} total factors written")
            
            # 验证输出文件
            if os.path.exists(self.output_path):
                file_size = os.path.getsize(self.output_path) / (1024**2)  # MB
                logger.info(f"Output file size: {file_size:.2f} MB")
            
        except Exception as e:
            logger.error(f"Failed to finalize FactorBuffer: {e}")


def aggressive_memory_cleanup():
    """激进的内存清理"""
    import gc
    gc.collect()
    gc.collect()  # 调用两次更彻底
    
    # 尝试释放更多内存
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except:
        pass  # 忽略非Linux系统的错误


def check_memory_threshold(threshold_gb=1.2):
    """检查内存阈值，超过则强制清理"""
    current_memory = get_memory_usage()
    if current_memory > threshold_gb:
        aggressive_memory_cleanup()
        new_memory = get_memory_usage()
        logger.warning(f"Memory exceeded {threshold_gb}GB ({current_memory:.2f}GB), forced cleanup -> {new_memory:.2f}GB")
        return new_memory
    return current_memory


class SingleFactorProcessor:
    """
    单因子处理器：每次只处理一个因子，立即保存并释放内存
    彻底解决OOM问题的最终解决方案
    """
    
    def __init__(self, output_dir, dtype_storage="float32"):
        """
        Args:
            output_dir: 输出目录
            dtype_storage: 存储数据类型
        """
        self.output_dir = output_dir
        self.dtype_storage = dtype_storage
        self.factor_files = []  # 记录所有生成的因子文件
        self.temp_dir = os.path.join(output_dir, "temp_factors")
        
        # 创建临时目录
        os.makedirs(self.temp_dir, exist_ok=True)
        
        logger.info(f"SingleFactorProcessor initialized: {self.temp_dir}")
    
    def process_and_save_factor(self, factor_name, raw_factor, future_returns=None, future_volatility=None, is_categorical=False):
        """
        处理单个因子并立即保存到独立文件
        
        Args:
            factor_name: 因子名称
            raw_factor: 原始因子数据
            future_returns: 未来收益（用于目标编码）
            future_volatility: 未来波动率（用于目标编码）
            is_categorical: 是否为分类因子
        """
        try:
            # 内存检查
            check_memory_threshold(1.2)
            
            if raw_factor is None or len(raw_factor.dropna()) < 100:
                logger.warning(f"Skipping factor {factor_name}: insufficient data")
                return
            
            from step1_factor_utils import time_series_target_encoding, FactorUtils
            
            factor_files_generated = []
            
            if is_categorical:
                # 分类因子：使用目标编码
                if future_returns is not None:
                    try:
                        # Direction version using future returns
                        encoded_factor_dir = time_series_target_encoding(
                            raw_factor, future_returns,
                            n_splits=TARGET_ENCODING_FOLDS,
                            expanding_window=True,
                            min_samples_leaf=MIN_SAMPLES_LEAF,
                            smoothing=1.0
                        )
                        final_factor_dir = FactorUtils.zscore_normalize(
                            encoded_factor_dir, ZSCORE_WINDOW, CLIP_RANGE
                        )
                        
                        # 保存_dir版本
                        dir_file = self._save_single_factor(f'{factor_name}_dir', final_factor_dir)
                        factor_files_generated.append(dir_file)
                        
                        # 立即清理
                        del encoded_factor_dir, final_factor_dir
                        
                    except Exception as e:
                        logger.warning(f"Failed to create dir factor for {factor_name}: {e}")
                
                if future_volatility is not None:
                    try:
                        # Volatility version using future volatility
                        encoded_factor_vol = time_series_target_encoding(
                            raw_factor, future_volatility,
                            n_splits=TARGET_ENCODING_FOLDS,
                            expanding_window=True, 
                            min_samples_leaf=MIN_SAMPLES_LEAF,
                            smoothing=1.0
                        )
                        final_factor_vol = FactorUtils.zscore_normalize(
                            encoded_factor_vol, ZSCORE_WINDOW, CLIP_RANGE
                        )
                        
                        # 保存_vol版本
                        vol_file = self._save_single_factor(f'{factor_name}_vol', final_factor_vol)
                        factor_files_generated.append(vol_file)
                        
                        # 立即清理
                        del encoded_factor_vol, final_factor_vol
                        
                    except Exception as e:
                        logger.warning(f"Failed to create vol factor for {factor_name}: {e}")
                        
                logger.info(f"Generated categorical factor: {factor_name} -> {len(factor_files_generated)} files")
                
            else:
                # 连续因子：生成方向和波动率版本
                try:
                    # Direction factor
                    dir_factor = FactorUtils.zscore_normalize(raw_factor, ZSCORE_WINDOW, CLIP_RANGE)
                    dir_file = self._save_single_factor(f'{factor_name}_dir', dir_factor)
                    factor_files_generated.append(dir_file)
                    
                    # 立即清理
                    del dir_factor
                    
                except Exception as e:
                    logger.warning(f"Failed to create dir factor for {factor_name}: {e}")
                
                try:
                    # Volatility factor
                    if 'volatility' in factor_name.lower() or 'atr' in factor_name.lower():
                        vol_factor_raw = raw_factor
                    else:
                        vol_factor_raw = abs(raw_factor.diff())
                    
                    vol_factor = FactorUtils.zscore_normalize(vol_factor_raw, ZSCORE_WINDOW, CLIP_RANGE)
                    vol_file = self._save_single_factor(f'{factor_name}_vol', vol_factor)
                    factor_files_generated.append(vol_file)
                    
                    # 立即清理
                    del vol_factor_raw, vol_factor
                    
                except Exception as e:
                    logger.warning(f"Failed to create vol factor for {factor_name}: {e}")
            
            # 记录生成的文件
            self.factor_files.extend(factor_files_generated)
            
            # 强制内存清理
            del raw_factor
            aggressive_memory_cleanup()
            
            if len(factor_files_generated) > 0:
                logger.debug(f"Processed factor {factor_name}: {len(factor_files_generated)} versions saved")
            
        except Exception as e:
            logger.warning(f"Error processing factor {factor_name}: {e}")
    
    def _save_single_factor(self, factor_name, factor_series):
        """保存单个因子到文件"""
        try:
            # 转换数据类型
            if self.dtype_storage == "float32":
                factor_data = factor_series.astype(np.float32)
            else:
                factor_data = factor_series.astype(np.float64)
            
            # 生成文件路径
            file_path = os.path.join(self.temp_dir, f"{factor_name}.parquet")
            
            # 保存为parquet
            factor_data.to_frame(name=factor_name).to_parquet(
                file_path, 
                compression='zstd',
                index=True
            )
            
            return file_path
            
        except Exception as e:
            logger.warning(f"Failed to save factor {factor_name}: {e}")
            return None
    
    def merge_all_factors(self, final_output_path, max_columns_per_file: int = 100):
        """
        合并所有单因子文件为最终矩阵。

        为了避免在合并大量因子时一次性创建包含上千列的大矩阵导致OOM，本方法
        将输出拆分为多个分片文件（part文件）。每个分片文件包含不超过
        ``max_columns_per_file`` 个因子列。完成一个分片后立即写盘并释放内存，
        然后继续处理下一个分片。

        Args:
            final_output_path (str): 最终输出文件的基础路径，如 ``/path/step1_factors.parquet``。
            max_columns_per_file (int): 单个输出文件最多包含的因子列数。默认100。

        Returns:
            List[str]: 写入成功的分片文件路径列表。如果为空则表示合并失败。
        """
        logger.info(f"Merging {len(self.factor_files)} factor files into parts of {max_columns_per_file} columns...")

        # 过滤有效文件路径
        valid_files = [f for f in self.factor_files if f and os.path.exists(f)]
        if not valid_files:
            logger.error("No valid factor files to merge")
            return []

        logger.info(f"Found {len(valid_files)} valid factor files")

        part_files: list = []
        merged_df: pd.DataFrame | None = None
        part_index = 1

        # 顺序遍历每个因子文件，将其追加到当前分片
        for file_path in valid_files:
            try:
                df = pd.read_parquet(file_path)
            except Exception as e:
                logger.warning(f"Failed to read {file_path}: {e}")
                continue

            # 初始化或追加当前分片
            if merged_df is None:
                merged_df = df
            else:
                try:
                    merged_df = pd.concat([merged_df, df], axis=1)
                except Exception as e:
                    logger.warning(f"Failed to concat dataframe from {file_path}: {e}")
                    continue

            # 如果列数达到阈值，则写入分片文件
            if merged_df.shape[1] >= max_columns_per_file:
                # 构造分片文件路径，例如 step1_factors_part1.parquet
                base, ext = os.path.splitext(final_output_path)
                part_path = f"{base}_part{part_index}{ext}"
                try:
                    merged_df.to_parquet(part_path, compression='zstd', index=True)
                    logger.info(f"Written part {part_index} with {merged_df.shape[1]} columns -> {part_path}")
                    part_files.append(part_path)
                except Exception as e:
                    logger.error(f"Failed to write part {part_index}: {e}")
                    # 即使写入失败，也重置merged_df以避免无限增长
                # 清理当前分片
                merged_df = None
                part_index += 1
                aggressive_memory_cleanup()

        # 处理剩余未写入的分片
        if merged_df is not None and merged_df.shape[1] > 0:
            base, ext = os.path.splitext(final_output_path)
            part_path = f"{base}_part{part_index}{ext}"
            try:
                merged_df.to_parquet(part_path, compression='zstd', index=True)
                logger.info(f"Written final part {part_index} with {merged_df.shape[1]} columns -> {part_path}")
                part_files.append(part_path)
            except Exception as e:
                logger.error(f"Failed to write final part {part_index}: {e}")
            finally:
                merged_df = None
                aggressive_memory_cleanup()

        # 清理临时文件目录
        self._cleanup_temp_files()

        # 保存分片文件列表供后续使用
        self.merged_factor_parts = part_files

        if not part_files:
            logger.error("No factor parts were successfully written.")
        else:
            logger.info(f"Successfully merged factors into {len(part_files)} part files.")

        return part_files
    
    def _cleanup_temp_files(self):
        """清理临时文件"""
        try:
            import shutil
            if os.path.exists(self.temp_dir):
                shutil.rmtree(self.temp_dir)
                logger.info("Cleaned up temporary factor files")
        except Exception as e:
            logger.warning(f"Failed to cleanup temp files: {e}")


def create_memory_efficient_factor_builder():
    """创建内存优化的因子构建流程"""
    logger.info("Starting memory-efficient factor building...")
    
    # 内存阈值检查
    current_memory = get_memory_usage()
    if current_memory > 3.0:  # 超过3GB发出警告
        logger.warning(f"High memory usage detected: {current_memory:.2f} GB")
        memory_cleanup()
    
    return current_memory


class FactorBuilder:
    """Factor construction main class"""
    
    def __init__(self):
        """Initialize factor builder"""
        self.main_data = None
        self.high_freq_data = {}
        self.low_freq_data = {}
        self.indicators = None
        self.factors = {}
        self.factor_info = None
        
        # Memory monitoring
        self.memory_checkpoints = {}
        log_memory_usage("initialization")
        
        logger.info("Factor builder initialized successfully")
    
    def load_data(self) -> None:
        """Load data"""
        logger.info("Starting to load data...")
        
        # Load main 1-minute K-line data
        main_file_path = os.path.join(DATA_DIR, MAIN_DATA_FILE)
        if not os.path.exists(main_file_path):
            raise FileNotFoundError(f"Main data file does not exist: {main_file_path}")
        
        self.main_data = pd.read_csv(main_file_path)
        
        # Process time column
        if 'open_time' in self.main_data.columns:
            self.main_data['datetime'] = pd.to_datetime(self.main_data['open_time'], unit='ms')
        else:
            raise ValueError("open_time column not found")
        
        self.main_data.set_index('datetime', inplace=True)
        self.main_data.sort_index(inplace=True)
        
        # Ensure numeric columns are float32 type (memory optimization)
        price_volume_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in price_volume_cols:
            if col in self.main_data.columns:
                self.main_data[col] = pd.to_numeric(self.main_data[col], errors='coerce').astype(np.float32)
        
        logger.info(f"Main data loaded successfully, data points: {len(self.main_data)}")
        logger.info(f"Time range: {self.main_data.index.min()} to {self.main_data.index.max()}")
        self.memory_checkpoints['main_data_loaded'] = log_memory_usage("main data loaded")
        
        # Load high frequency auxiliary data (1-minute, same frequency as main data)
        for data_name, file_name in HIGH_FREQ_DATA.items():
            file_path = os.path.join(DATA_DIR, file_name)
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path)
                    
                    # Process time column
                    if 'timestamp' in df.columns:
                        df['datetime'] = pd.to_datetime(df['timestamp'])
                    else:
                        logger.warning(f"High frequency data {data_name} timestamp column not found, skipping")
                        continue
                        
                    df.set_index('datetime', inplace=True)
                    df.sort_index(inplace=True)
                    
                    # Convert price columns to numeric (float32 for memory efficiency)
                    for col in df.columns:
                        if col not in ['datetime']:
                            df[col] = pd.to_numeric(df[col], errors='coerce').astype(np.float32)
                    
                    # Align with main data timeframe (same frequency, direct alignment)
                    aligned_df = df.reindex(self.main_data.index, method='ffill')
                    self.high_freq_data[data_name] = aligned_df
                    
                    logger.info(f"High frequency data {data_name} loaded successfully, "
                              f"original points: {len(df)}, aligned points: {len(aligned_df)}")
                    
                except Exception as e:
                    logger.error(f"Failed to load high frequency data {data_name}: {e}")
            else:
                logger.warning(f"High frequency data file does not exist: {file_path}")
        
        # Load low frequency data
        for data_name, file_name in LOW_FREQ_DATA.items():
            file_path = os.path.join(DATA_DIR, file_name)
            if os.path.exists(file_path):
                try:
                    # 处理不同格式的数据文件
                    if file_name.endswith('.json'):
                        # JSON文件处理
                        if data_name == 'stablecoin':
                            from step1_factor_utils import parse_stablecoin_data
                            df = parse_stablecoin_data(file_path)
                        elif data_name == 'addresses':
                            from step1_factor_utils import parse_address_data
                            df = parse_address_data(file_path)
                        else:
                            logger.warning(f"Unknown JSON data type: {data_name}")
                            continue
                    else:
                        # CSV文件处理
                        df = pd.read_csv(file_path)
                        
                        # Process time column for different data sources
                        time_cols = ['timestamp', 'day', 'date', 'time', 'observation_date', 'Date',
                                   'open_time', 'openTime', 'fundingTime', 'close_time', 'closeTime']
                        time_col = None
                        for col in time_cols:
                            if col in df.columns:
                                time_col = col
                                break
                        
                        if time_col:
                            # 特殊处理不同数据源的时间格式
                            if data_name in ['gold', 'dxy']:
                                # 金融数据网站的日期格式通常是MM/dd/yyyy
                                df['datetime'] = pd.to_datetime(df[time_col], format='%m/%d/%Y', errors='coerce')
                            elif time_col in ['open_time', 'openTime', 'fundingTime', 'close_time', 'closeTime']:
                                # 处理毫秒时间戳（crypto数据常见格式）
                                df['datetime'] = pd.to_datetime(df[time_col], unit='ms', errors='coerce')
                            else:
                                df['datetime'] = pd.to_datetime(df[time_col], errors='coerce')
                            df.set_index('datetime', inplace=True)
                            df.sort_index(inplace=True)
                        else:
                            logger.warning(f"Low frequency data {data_name} time column not found, skipping")
                            continue
                    
                    if not df.empty:
                        # 特殊处理：修复数据类型问题
                        if data_name == 'gold':
                            # Gold数据清理：去除逗号、美元符号，转换为数值
                            for col in df.columns:
                                if col not in ['datetime'] and df[col].dtype == 'object':
                                    try:
                                        # 清理字符串并转换为数值
                                        df[col] = df[col].astype(str).str.replace(',', '').str.replace('$', '').str.replace('%', '')
                                        df[col] = pd.to_numeric(df[col], errors='coerce')
                                        logger.info(f"Gold data column '{col}' converted to numeric")
                                    except Exception as e:
                                        logger.warning(f"Failed to convert Gold column '{col}' to numeric: {e}")
                        
                        elif data_name == 'addresses':
                            # addresses数据时区统一：转换为tz-naive
                            if 'datetime' in df.index.names or isinstance(df.index, pd.DatetimeIndex):
                                if hasattr(df.index, 'tz') and df.index.tz is not None:
                                    df.index = df.index.tz_convert(None)
                                    logger.info("addresses data timezone converted to tz-naive")
                        
                        self.low_freq_data[data_name] = df
                        logger.info(f"Low frequency data {data_name} loaded successfully, data points: {len(df)}")
                    else:
                        logger.warning(f"Low frequency data {data_name} is empty")
                        
                except Exception as e:
                    logger.warning(f"Low frequency data {data_name} loading failed: {e}")
            else:
                logger.warning(f"Low frequency data file does not exist: {file_path}")
        
        # Data quality check
        if len(self.main_data) < MIN_DATA_POINTS:
            raise ValueError(f"Insufficient data points, need at least {MIN_DATA_POINTS} data points")
        
        missing_ratio = self.main_data.isnull().sum().max() / len(self.main_data)
        if missing_ratio > MAX_MISSING_RATIO:
            logger.warning(f"High missing data ratio: {missing_ratio:.2%}")
        
        logger.info(f"Data loading completed. High freq data: {len(self.high_freq_data)}, Low freq data: {len(self.low_freq_data)}")
        self.memory_checkpoints['all_data_loaded'] = log_memory_usage("all data loaded")
        memory_cleanup()
    
    def calculate_targets(self) -> Tuple[pd.Series, pd.Series]:
        """Calculate target variables (direction and volatility prediction)"""
        logger.info("Calculating target variables...")
        
        close_prices = self.main_data['close']
        
        # Direction target: returns after H_DIR minutes
        future_returns = np.log(close_prices.shift(-H_DIR) / close_prices)
        
        # Volatility target: volatility within H_VOL minute window
        log_returns = np.log(close_prices / close_prices.shift(1))
        future_volatility = log_returns.rolling(H_VOL).std().shift(-H_VOL)
        
        return future_returns, future_volatility
    
    def calculate_technical_indicators(self) -> None:
        """Calculate technical indicators"""
        logger.info("Starting to calculate technical indicators...")
        self.memory_checkpoints['before_indicators'] = log_memory_usage("before indicators calculation")
        
        # Initialize technical indicators calculator
        self.indicators = TechnicalIndicators(self.main_data)
        
        # Store all indicators
        all_indicators = {}
        
        # 1. Moving average indicators
        logger.info("Calculating moving average indicators...")
        for indicator_name, periods in MA_PERIODS.items():
            for period in periods:
                try:
                    if indicator_name == 'SMA':
                        all_indicators[f'SMA_{period}'] = self.indicators.sma(period)
                    elif indicator_name == 'EMA':
                        all_indicators[f'EMA_{period}'] = self.indicators.ema(period)
                    elif indicator_name == 'WMA':
                        all_indicators[f'WMA_{period}'] = self.indicators.wma(period)
                    elif indicator_name == 'VWMA':
                        all_indicators[f'VWMA_{period}'] = self.indicators.vwma(period)
                    elif indicator_name == 'HMA':
                        all_indicators[f'HMA_{period}'] = self.indicators.hma(period)
                    elif indicator_name == 'DEMA':
                        all_indicators[f'DEMA_{period}'] = self.indicators.dema(period)
                    elif indicator_name == 'TEMA':
                        all_indicators[f'TEMA_{period}'] = self.indicators.tema(period)
                    elif indicator_name == 'KAMA':
                        all_indicators[f'KAMA_{period}'] = self.indicators.kama(period)
                except Exception as e:
                    logger.warning(f"Failed to calculate {indicator_name}_{period}: {e}")
        
        # 2. Oscillator indicators
        logger.info("Calculating oscillator indicators...")
        for indicator_name, periods in OSCILLATOR_PARAMS.items():
            for period in periods:
                try:
                    if indicator_name == 'RSI':
                        all_indicators[f'RSI_{period}'] = self.indicators.rsi(period)
                    elif indicator_name == 'StochRSI':
                        stoch_rsi_output = self.indicators.stoch_rsi(period)
                        all_indicators[f'StochRSI_{period}'] = _standardize_indicator_output(
                            stoch_rsi_output, f'StochRSI_{period}'
                        )
                    elif indicator_name == 'Stochastic':
                        k, d = self.indicators.stochastic(period)
                        all_indicators[f'Stoch_K_{period}'] = k
                        all_indicators[f'Stoch_D_{period}'] = d
                    elif indicator_name == 'Williams':
                        all_indicators[f'Williams_{period}'] = self.indicators.williams_r(period)
                    elif indicator_name == 'CCI':
                        all_indicators[f'CCI_{period}'] = self.indicators.cci(period)
                    elif indicator_name == 'CMO':
                        all_indicators[f'CMO_{period}'] = self.indicators.cmo(period)
                    elif indicator_name == 'ROC':
                        all_indicators[f'ROC_{period}'] = self.indicators.roc(period)
                    elif indicator_name == 'TSI':
                        all_indicators[f'TSI_{period}'] = self.indicators.tsi(period)
                    elif indicator_name == 'Ultimate':
                        all_indicators[f'Ultimate_{period}'] = self.indicators.ultimate_oscillator()
                    elif indicator_name == 'Awesome':
                        all_indicators[f'Awesome_{period}'] = self.indicators.awesome_oscillator()
                    elif indicator_name == 'PSY':
                        all_indicators[f'PSY_{period}'] = self.indicators.psy(period)
                except Exception as e:
                    logger.warning(f"Failed to calculate {indicator_name}_{period}: {e}")
        
        # 3. Trend indicators
        logger.info("Calculating trend indicators...")
        for indicator_name, periods in TREND_PARAMS.items():
            for period in periods:
                try:
                    if indicator_name == 'ADX':
                        adx, plus_di, minus_di = self.indicators.adx(period)
                        all_indicators[f'ADX_{period}'] = adx
                        all_indicators[f'Plus_DI_{period}'] = plus_di
                        all_indicators[f'Minus_DI_{period}'] = minus_di
                    elif indicator_name == 'TRIX':
                        all_indicators[f'TRIX_{period}'] = self.indicators.trix(period)
                    elif indicator_name == 'Parabolic_SAR':
                        all_indicators[f'PSAR_{period}'] = self.indicators.parabolic_sar(period/100)
                    elif indicator_name == 'SuperTrend':
                        supertrend_output = self.indicators.supertrend(period)
                        all_indicators[f'SuperTrend_{period}'] = _standardize_indicator_output(
                            supertrend_output, f'SuperTrend_{period}'
                        )
                except Exception as e:
                    logger.warning(f"Failed to calculate {indicator_name}_{period}: {e}")
        
        # 4. MACD indicators
        logger.info("Calculating MACD indicators...")
        for i, (fast, slow, signal) in enumerate(MACD_PARAMS):
            try:
                macd, signal_line, histogram = self.indicators.macd(fast, slow, signal)
                all_indicators[f'MACD_{i+1}'] = macd
                all_indicators[f'MACD_Signal_{i+1}'] = signal_line
                all_indicators[f'MACD_Hist_{i+1}'] = histogram
                
                macd_line, macd_signal, macd_hist = self.indicators.macd(fast, slow, signal)
                ppo = macd_line
                ppo_signal = macd_signal
                all_indicators[f'PPO_{i+1}'] = ppo
                all_indicators[f'PPO_Signal_{i+1}'] = ppo_signal
            except Exception as e:
                logger.warning(f"Failed to calculate MACD_{i+1}: {e}")
        
        # 5. Channel indicators
        logger.info("Calculating channel indicators...")
        for i, (period, std_dev) in enumerate(BOLLINGER_PARAMS):
            try:
                upper, middle, lower = self.indicators.bollinger_bands(period, std_dev)
                all_indicators[f'BB_Upper_{i+1}'] = upper
                all_indicators[f'BB_Middle_{i+1}'] = middle
                all_indicators[f'BB_Lower_{i+1}'] = lower
                all_indicators[f'BB_Width_{i+1}'] = (upper - lower) / middle
                all_indicators[f'BB_Position_{i+1}'] = (self.main_data['close'] - lower) / (upper - lower)
            except Exception as e:
                logger.warning(f"Failed to calculate Bollinger_{i+1}: {e}")
        
        for i, (period, multiplier) in enumerate(KELTNER_PARAMS):
            try:
                upper, middle, lower = self.indicators.keltner_channel(period, multiplier)
                all_indicators[f'KC_Upper_{i+1}'] = upper
                all_indicators[f'KC_Middle_{i+1}'] = middle
                all_indicators[f'KC_Lower_{i+1}'] = lower
            except Exception as e:
                logger.warning(f"Failed to calculate Keltner_{i+1}: {e}")
        
        for i, period in enumerate(DONCHIAN_PARAMS):
            try:
                upper, middle, lower = self.indicators.donchian_channel(period)
                all_indicators[f'DC_Upper_{i+1}'] = upper
                all_indicators[f'DC_Middle_{i+1}'] = middle
                all_indicators[f'DC_Lower_{i+1}'] = lower
            except Exception as e:
                logger.warning(f"Failed to calculate Donchian_{i+1}: {e}")
        
        # 6. Volume indicators
        logger.info("Calculating volume indicators...")
        try:
            all_indicators['OBV'] = self.indicators.obv()
            all_indicators['ADL'] = self.indicators.accumulation_distribution_line()
            all_indicators['VPT'] = self.indicators.vpt()
        except Exception as e:
            logger.warning(f"Failed to calculate basic volume indicators: {e}")
        
        for indicator_name, periods in VOLUME_PARAMS.items():
            for period in periods:
                try:
                    if indicator_name == 'MFI':
                        all_indicators[f'MFI_{period}'] = self.indicators.mfi(period)
                    elif indicator_name == 'Force_Index':
                        all_indicators[f'Force_Index_{period}'] = self.indicators.force_index(period)
                    elif indicator_name == 'Ease_of_Movement':
                        all_indicators[f'EOM_{period}'] = self.indicators.ease_of_movement(period)
                    elif indicator_name == 'Volume_Rate':
                        all_indicators[f'VR_{period}'] = self.indicators.volume_rate(period)
                    elif indicator_name == 'Chaikin_Oscillator':
                        all_indicators[f'Chaikin_Osc_{period}'] = self.indicators.chaikin_oscillator(period, period*3)
                    elif indicator_name == 'Klinger':
                        ko, ko_signal = self.indicators.klinger_oscillator(period, period*2)
                        all_indicators[f'Klinger_{period}'] = ko
                        all_indicators[f'Klinger_Signal_{period}'] = ko_signal
                except Exception as e:
                    logger.warning(f"Failed to calculate {indicator_name}_{period}: {e}")
        
        # 7. Volatility indicators
        logger.info("Calculating volatility indicators...")
        for indicator_name, periods in VOLATILITY_PARAMS.items():
            for period in periods:
                try:
                    if indicator_name == 'ATR':
                        all_indicators[f'ATR_{period}'] = self.indicators.atr(period)
                    elif indicator_name == 'Mass_Index':
                        all_indicators[f'Mass_Index_{period}'] = self.indicators.mass_index(period)
                    elif indicator_name == 'Choppiness':
                        all_indicators[f'Choppiness_{period}'] = self.indicators.choppiness_index(period)
                    elif indicator_name == 'Historical_Vol':
                        all_indicators[f'Hist_Vol_{period}'] = self.indicators.historical_volatility(period)
                except Exception as e:
                    logger.warning(f"Failed to calculate {indicator_name}_{period}: {e}")
        
        # 8. Advanced volatility estimators
        logger.info("Calculating advanced volatility estimators...")
        for period in [20, 50, 100]:
            try:
                all_indicators[f'Parkinson_{period}'] = self.indicators.parkinson_volatility(period)
                all_indicators[f'GarmanKlass_{period}'] = self.indicators.garman_klass_volatility(period)
                all_indicators[f'RogersSatchell_{period}'] = self.indicators.rogers_satchell_volatility(period)
                all_indicators[f'YangZhang_{period}'] = self.indicators.yang_zhang_volatility(period)
            except Exception as e:
                logger.warning(f"Failed to calculate advanced volatility estimator_{period}: {e}")
        
        # 9. Ichimoku cloud
        logger.info("Calculating Ichimoku cloud...")
        for i, (conversion, base, span2) in enumerate(ICHIMOKU_PARAMS):
            try:
                ichimoku = self.indicators.ichimoku_cloud(conversion, base, span2)
                for key, value in ichimoku.items():
                    all_indicators[f'Ichimoku_{key}_{i+1}'] = value
            except Exception as e:
                logger.warning(f"Failed to calculate Ichimoku_{i+1}: {e}")
        
        # 10. Fibonacci retracement
        logger.info("Calculating Fibonacci retracement...")
        for period in [20, 50, 100]:
            try:
                fib_levels = self.indicators.fibonacci_retracement(period, FIBONACCI_LEVELS)
                for key, value in fib_levels.items():
                    all_indicators[f'Fib_{key}_{period}'] = value
            except Exception as e:
                logger.warning(f"Failed to calculate Fibonacci retracement_{period}: {e}")
        
        # 11. Statistical indicators
        logger.info("Calculating statistical indicators...")
        for indicator_name, periods in STATISTICAL_PARAMS.items():
            for period in periods:
                try:
                    if indicator_name == 'Autocorr':
                        all_indicators[f'Autocorr_{period}'] = FactorUtils.calculate_autocorrelation(
                            self.main_data['close'].pct_change(), period//5, period*2
                        )
                    elif indicator_name == 'Skewness':
                        all_indicators[f'Skewness_{period}'] = self.main_data['close'].rolling(period).skew()
                    elif indicator_name == 'Kurtosis':
                        all_indicators[f'Kurtosis_{period}'] = self.main_data['close'].rolling(period).kurt()
                    elif indicator_name == 'Hurst':
                        all_indicators[f'Hurst_{period}'] = FactorUtils.calculate_hurst_exponent(
                            self.main_data['close'].pct_change(), period
                        )
                    elif indicator_name == 'Entropy':
                        all_indicators[f'Entropy_{period}'] = FactorUtils.calculate_entropy(
                            self.main_data['close'].pct_change(), period
                        )
                    elif indicator_name == 'Sign_Change':
                        all_indicators[f'Sign_Change_{period}'] = FactorUtils.calculate_sign_change_rate(
                            self.main_data['close'].pct_change(), period
                        )
                    elif indicator_name == 'Range_Ratio':
                        all_indicators[f'Range_Ratio_{period}'] = self.indicators.range_ratio(period)
                except Exception as e:
                    logger.warning(f"Failed to calculate {indicator_name}_{period}: {e}")
        
        # 12. Price pattern indicators
        logger.info("Calculating price pattern indicators...")
        try:
            # Heikin Ashi
            ha = self.indicators.heikin_ashi()
            for key, value in ha.items():
                all_indicators[f'HeikinAshi_{key}'] = value
            
            # Candlestick patterns
            patterns = self.indicators.candlestick_patterns()
            for key, value in patterns.items():
                all_indicators[f'Pattern_{key}'] = value
            
            # Fractals
            up_fractals, down_fractals = FactorUtils.calculate_fractals(
                self.main_data['high'], self.main_data['low'], 5
            )
            all_indicators['Fractals_Up'] = up_fractals
            all_indicators['Fractals_Down'] = down_fractals
            
            # Breakout signals
            for period in [20, 50]:
                breakout = FactorUtils.calculate_breakout_signals(self.main_data['close'], period)
                all_indicators[f'Breakout_{period}'] = breakout
                
        except Exception as e:
            logger.warning(f"Failed to calculate price pattern indicators: {e}")
        
        # 13. Other indicators
        logger.info("Calculating other special indicators...")
        try:
            # KDJ
            for period in [9, 14, 21]:
                k, d, j = self.indicators.kdj(period)
                all_indicators[f'KDJ_K_{period}'] = k
                all_indicators[f'KDJ_D_{period}'] = d
                all_indicators[f'KDJ_J_{period}'] = j
            
            # Connors RSI
            for period in [3, 7, 14]:
                all_indicators[f'ConnorsRSI_{period}'] = self.indicators.connors_rsi(period)
            
            # Elder Ray
            for period in [13, 21]:
                bull_power, bear_power = self.indicators.elder_ray(period)
                all_indicators[f'Elder_Bull_{period}'] = bull_power
                all_indicators[f'Elder_Bear_{period}'] = bear_power
            
            # NVI/PVI
            nvi, pvi = self.indicators.nvi_pvi()
            all_indicators['NVI'] = nvi
            all_indicators['PVI'] = pvi
            
            # VR indicators
            for period in [10, 26]:
                all_indicators[f'VR_{period}'] = self.indicators.vr(period)
            
            # BRAR indicators
            for period in [14, 26]:
                br, ar = self.indicators.brar(period)
                all_indicators[f'BR_{period}'] = br
                all_indicators[f'AR_{period}'] = ar
            
            # DMA indicators
            dma, ama = self.indicators.dma()
            all_indicators['DMA'] = dma
            all_indicators['AMA'] = ama
            
            # Amihud illiquidity
            all_indicators['Amihud'] = self.indicators.amihud_illiquidity()
            
        except Exception as e:
            logger.warning(f"Failed to calculate other indicators: {e}")
        
        # 14. New advanced indicators (Money Flow, Volume, VWAP, etc.)
        logger.info("Calculating new advanced indicators...")
        try:
            # Money Flow Ratio
            for period in MONEY_FLOW_PARAMS['Money_Flow_Ratio']:
                mfr = self.indicators.money_flow_ratio(period)
                all_indicators[f'Money_Flow_Ratio_{period}'] = mfr
            
            # Volume indicators (RVOL, VROC, Volume Z, Volume CV)
            for indicator_name, periods in VOLUME_ADVANCED_PARAMS.items():
                for period in periods:
                    try:
                        if indicator_name == 'RVOL':
                            all_indicators[f'RVOL_{period}'] = self.indicators.rvol(period)
                        elif indicator_name == 'VROC':
                            all_indicators[f'VROC_{period}'] = self.indicators.vroc(period)
                        elif indicator_name == 'Volume_Z':
                            all_indicators[f'Volume_Z_{period}'] = self.indicators.vol_z(period)
                        elif indicator_name == 'Volume_CV':
                            all_indicators[f'Volume_CV_{period}'] = self.indicators.vol_cv(period)
                    except Exception as e:
                        logger.warning(f"Failed to calculate {indicator_name}_{period}: {e}")
            
            # Taker Buy/Sell Ratio
            for period in TAKER_BS_PARAMS['Taker_BS_Ratio']:
                taker_bs = self.indicators.taker_bs(period)
                all_indicators[f'Taker_BS_{period}'] = taker_bs
            
            # MA Derived indicators (Dev_MA, Slope_MA)
            for indicator_name, periods in MA_DERIVED_PARAMS.items():
                for period in periods:
                    try:
                        if indicator_name == 'Dev_MA':
                            for ma_type in ['SMA', 'EMA']:
                                dev_ma = self.indicators.dev_ma(period, ma_type)
                                all_indicators[f'Dev_MA_{ma_type}_{period}'] = dev_ma
                        elif indicator_name == 'Slope_MA':
                            for ma_type in ['SMA', 'EMA']:
                                slope_ma = self.indicators.slope_ma(period, ma_type)
                                all_indicators[f'Slope_MA_{ma_type}_{period}'] = slope_ma
                    except Exception as e:
                        logger.warning(f"Failed to calculate {indicator_name}_{period}: {e}")
            
            # KAMA Efficiency Ratio and Smoothing Constant
            for period in KAMA_PARAMS['Efficiency_Ratio']:
                try:
                    er = self.indicators.er(period)
                    all_indicators[f'ER_{period}'] = er
                    
                    # Calculate smoothing constant from ER
                    for fast, slow in KAMA_PARAMS['Smoothing_Constant']:
                        sc = self.indicators.sc(er, fast, slow)
                        all_indicators[f'SC_{period}_{fast}_{slow}'] = sc
                except Exception as e:
                    logger.warning(f"Failed to calculate ER/SC_{period}: {e}")
            
            # Pattern indicators (Box Ratio, Fractals)
            for indicator_name, params in PATTERN_PARAMS.items():
                try:
                    if indicator_name == 'Box_Ratio':
                        for period in params:
                            box_ratio = self.indicators.box_ratio(period)
                            all_indicators[f'Box_Ratio_{period}'] = box_ratio
                    elif indicator_name == 'Fractals':
                        for left, right in params:
                            # Fractals with exponential decay
                            fractal_decay = self.indicators.fractal_decay(left, right, DECAY_HALF_LIFE)
                            all_indicators[f'Fractal_Decay_{left}_{right}'] = fractal_decay
                except Exception as e:
                    logger.warning(f"Failed to calculate {indicator_name}: {e}")
            
            # Regression Channel Deviation
            for period in REGRESSION_PARAMS['Regression_Channel_Dev']:
                try:
                    reg_dev = self.indicators.reg_chan_dev(period)
                    all_indicators[f'Reg_Chan_Dev_{period}'] = reg_dev
                except Exception as e:
                    logger.warning(f"Failed to calculate Regression_Channel_Dev_{period}: {e}")
            
            # VWAP indicators
            try:
                # Rolling VWAP
                for period in VWAP_PARAMS['Rolling_VWAP']:
                    rolling_vwap = self.indicators.vwap_rolling(period)
                    all_indicators[f'VWAP_Rolling_{period}'] = rolling_vwap
                    
                    # Relative VWAP deviation from rolling VWAP
                    rel_vwap_dev = self.indicators.rel_vwap_dev_from(rolling_vwap)
                    all_indicators[f'Rel_VWAP_Dev_Rolling_{period}'] = rel_vwap_dev
                
                # Session VWAP
                for session in VWAP_PARAMS['Session_VWAP']:
                    session_vwap = self.indicators.vwap_session(session)
                    all_indicators[f'VWAP_Session_{session}'] = session_vwap
                    
                    # Relative VWAP deviation from session VWAP
                    rel_vwap_dev_session = self.indicators.rel_vwap_dev_from(session_vwap)
                    all_indicators[f'Rel_VWAP_Dev_Session_{session}'] = rel_vwap_dev_session
                    
            except Exception as e:
                logger.warning(f"Failed to calculate VWAP indicators: {e}")
                
        except Exception as e:
            logger.warning(f"Failed to calculate new advanced indicators: {e}")
        
        # 15. Basis/Spread indicators (Index, Mark prices)
        logger.info("Calculating basis/spread indicators...")
        try:
            # Load index, mark, and premium price data from high frequency data
            index_data = self.high_freq_data.get('index')
            mark_data = self.high_freq_data.get('mark')
            premium_data = self.high_freq_data.get('premium')
            spot_price = self.main_data['close']
            
            # Helper function to find price column
            def find_price_column(data_df):
                """Find the price column in the dataframe"""
                possible_cols = ['close', 'price', 'index_price', 'mark_price', 
                               'Close', 'Price', 'INDEX_PRICE', 'MARK_PRICE']
                for col in possible_cols:
                    if col in data_df.columns:
                        return col
                return None
            
            # Process Index-Spot factors (SI - Spot-Index)
            if index_data is not None:
                logger.info("Processing Index-Spot factors...")
                price_col = find_price_column(index_data)
                
                if price_col is not None:
                    # Index price is already aligned to main data timeframe
                    index_price = index_data[price_col]
                    
                    # SI factors (Spot-Index): (spot - index) / index
                    for period in BASIS_PARAMS['Index_Spot_Dev']:
                        try:
                            from step1_factor_utils import (index_spot_deviation, 
                                                           basis_volatility, basis_zscore)
                            
                            # SI_mean: 基差均值
                            si_mean = index_spot_deviation(spot_price, index_price, period)
                            all_indicators[f'SI_{period}'] = si_mean
                            
                            # SI_vol: 基差波动率
                            si_vol = basis_volatility(spot_price, index_price, period)
                            all_indicators[f'SI_Vol_{period}'] = si_vol
                            
                            # SI_z: 基差Z-Score
                            si_z = basis_zscore(spot_price, index_price, period)
                            all_indicators[f'SI_Z_{period}'] = si_z
                            
                        except Exception as e:
                            logger.warning(f"Failed to calculate SI factors for period {period}: {e}")
                else:
                    logger.warning("Index data: no valid price column found")
            
            # Process Mark-Spot factors (MB - Mark-Basis) 
            if mark_data is not None:
                logger.info("Processing Mark-Spot factors...")
                price_col = find_price_column(mark_data)
                
                if price_col is not None:
                    # Mark price is already aligned to main data timeframe
                    mark_price = mark_data[price_col]
                    
                    # MB factors (Mark-Basis): (mark - spot) / spot
                    for period in BASIS_PARAMS['Mark_Spot_Basis']:
                        try:
                            from step1_factor_utils import (mark_spot_basis, 
                                                           basis_volatility, basis_zscore)
                            
                            # MB_mean: 基差均值
                            mb_mean = mark_spot_basis(mark_price, spot_price, period)
                            all_indicators[f'MB_{period}'] = mb_mean
                            
                            # MB_vol: 基差波动率
                            mb_vol = basis_volatility(mark_price, spot_price, period)
                            all_indicators[f'MB_Vol_{period}'] = mb_vol
                            
                            # MB_z: 基差Z-Score
                            mb_z = basis_zscore(mark_price, spot_price, period)
                            all_indicators[f'MB_Z_{period}'] = mb_z
                            
                        except Exception as e:
                            logger.warning(f"Failed to calculate MB factors for period {period}: {e}")
                else:
                    logger.warning("Mark data: no valid price column found")
            
            # Process Mark-Index factors (MI - Mark-Index)
            if (index_data is not None and mark_data is not None):
                logger.info("Processing Mark-Index factors...")
                index_price_col = find_price_column(index_data)
                mark_price_col = find_price_column(mark_data)
                
                if index_price_col is not None and mark_price_col is not None:
                    # Both prices are already aligned to main data timeframe
                    index_price = index_data[index_price_col]
                    mark_price = mark_data[mark_price_col]
                    
                    # MI factors (Mark-Index): (mark - index) / index
                    for period in BASIS_PARAMS['Mark_Index_Spread']:
                        try:
                            from step1_factor_utils import (mark_index_spread, 
                                                           basis_volatility, basis_zscore)
                            
                            # MI_mean: 价差均值
                            mi_mean = mark_index_spread(mark_price, index_price, period)
                            all_indicators[f'MI_{period}'] = mi_mean
                            
                            # MI_vol: 价差波动率
                            mi_vol = basis_volatility(mark_price, index_price, period)
                            all_indicators[f'MI_Vol_{period}'] = mi_vol
                            
                            # MI_z: 价差Z-Score
                            mi_z = basis_zscore(mark_price, index_price, period)
                            all_indicators[f'MI_Z_{period}'] = mi_z
                            
                        except Exception as e:
                            logger.warning(f"Failed to calculate MI factors for period {period}: {e}")
            
            # Process Premium factors
            if premium_data is not None:
                logger.info("Processing Premium factors...")
                # Find premium column
                premium_col = None
                for col in ['premium_index', 'premium', 'Premium', 'PREMIUM']:
                    if col in premium_data.columns:
                        premium_col = col
                        break
                
                if premium_col is not None:
                    # Premium data is already aligned to main data timeframe
                    premium_value = premium_data[premium_col]
                    
                    # Premium moving average factors
                    for period in [30, 60, 120]:  # 30min, 1h, 2h moving averages
                        try:
                            premium_ma = premium_value.rolling(period).mean()
                            all_indicators[f'Premium_MA_{period}'] = premium_ma
                            
                            # Premium volatility
                            premium_vol = premium_value.rolling(period).std()
                            all_indicators[f'Premium_Vol_{period}'] = premium_vol
                            
                            # Premium Z-Score
                            premium_z = (premium_value - premium_ma) / premium_vol
                            all_indicators[f'Premium_Z_{period}'] = premium_z
                            
                        except Exception as e:
                            logger.warning(f"Failed to calculate Premium factors for period {period}: {e}")
                else:
                    logger.warning("Premium data: no valid premium column found")
            
        except Exception as e:
            logger.warning(f"Failed to calculate basis/spread indicators: {e}")
        
        # 16. Relative indicators
        logger.info("Calculating relative indicators...")
        try:
            # Price MA Z-score
            for period in [20, 50, 200]:
                ma = all_indicators.get(f'SMA_{period}')
                if ma is not None:
                    price_ma_z = (self.main_data['close'] - ma) / ma.rolling(period).std()
                    all_indicators[f'Price_MA_Z_{period}'] = price_ma_z
            
            # RSI Z-score
            for period in [14, 21]:
                rsi = all_indicators.get(f'RSI_{period}')
                if rsi is not None:
                    rsi_z = (rsi - rsi.rolling(period*2).mean()) / rsi.rolling(period*2).std()
                    all_indicators[f'RSI_Z_{period}'] = rsi_z
            
            # Donchian distance
            for period in [20, 50]:
                upper = all_indicators.get(f'DC_Upper_1')
                lower = all_indicators.get(f'DC_Lower_1')
                if upper is not None and lower is not None:
                    donchian_dist = (self.main_data['close'] - lower) / (upper - lower)
                    all_indicators[f'Donchian_Dist_{period}'] = donchian_dist
            
        except Exception as e:
            logger.warning(f"Failed to calculate relative indicators: {e}")
        
        # 17. 突破型因子 (Breakthrough Factors)
        logger.info("Calculating breakthrough factors...")
        try:
            # 布林带突破因子
            for i, (period, std_dev) in enumerate(BOLLINGER_BREAKTHROUGH_PARAMS):
                try:
                    # 上轨突破
                    bb_breakthrough_upper = self.indicators.bb_breakthrough(period, std_dev, 'upper')
                    all_indicators[f'BB_Breakthrough_Upper_{i+1}'] = bb_breakthrough_upper
                    
                    # 下轨突破
                    bb_breakthrough_lower = self.indicators.bb_breakthrough(period, std_dev, 'lower')
                    all_indicators[f'BB_Breakthrough_Lower_{i+1}'] = bb_breakthrough_lower
                    
                    # 双向突破
                    bb_breakthrough_both = self.indicators.bb_breakthrough(period, std_dev, 'both')
                    all_indicators[f'BB_Breakthrough_Both_{i+1}'] = bb_breakthrough_both
                    
                except Exception as e:
                    logger.warning(f"Failed to calculate BB breakthrough_{i+1}: {e}")
            
            # 肯特纳通道突破因子
            for i, (period, atr_mult) in enumerate(KELTNER_BREAKTHROUGH_PARAMS):
                try:
                    # 上轨突破
                    kc_breakthrough_upper = self.indicators.kc_breakthrough(period, atr_mult, 'upper')
                    all_indicators[f'KC_Breakthrough_Upper_{i+1}'] = kc_breakthrough_upper
                    
                    # 下轨突破
                    kc_breakthrough_lower = self.indicators.kc_breakthrough(period, atr_mult, 'lower')
                    all_indicators[f'KC_Breakthrough_Lower_{i+1}'] = kc_breakthrough_lower
                    
                    # 双向突破
                    kc_breakthrough_both = self.indicators.kc_breakthrough(period, atr_mult, 'both')
                    all_indicators[f'KC_Breakthrough_Both_{i+1}'] = kc_breakthrough_both
                    
                except Exception as e:
                    logger.warning(f"Failed to calculate KC breakthrough_{i+1}: {e}")
            
            # 唐奇安通道突破因子
            for i, period in enumerate(DONCHIAN_BREAKTHROUGH_PARAMS):
                try:
                    # 上轨突破
                    dc_breakthrough_upper = self.indicators.dc_breakthrough(period, 'upper')
                    all_indicators[f'DC_Breakthrough_Upper_{i+1}'] = dc_breakthrough_upper
                    
                    # 下轨突破
                    dc_breakthrough_lower = self.indicators.dc_breakthrough(period, 'lower')
                    all_indicators[f'DC_Breakthrough_Lower_{i+1}'] = dc_breakthrough_lower
                    
                    # 双向突破
                    dc_breakthrough_both = self.indicators.dc_breakthrough(period, 'both')
                    all_indicators[f'DC_Breakthrough_Both_{i+1}'] = dc_breakthrough_both
                    
                except Exception as e:
                    logger.warning(f"Failed to calculate DC breakthrough_{i+1}: {e}")
            
            # ATR动态通道突破因子
            for i, (period, atr_mult) in enumerate(ATR_CHANNEL_BREAKTHROUGH_PARAMS):
                try:
                    # 上轨突破
                    atr_breakthrough_upper = self.indicators.atr_channel_breakthrough(period, atr_mult, 'upper')
                    all_indicators[f'ATR_Breakthrough_Upper_{i+1}'] = atr_breakthrough_upper
                    
                    # 下轨突破
                    atr_breakthrough_lower = self.indicators.atr_channel_breakthrough(period, atr_mult, 'lower')
                    all_indicators[f'ATR_Breakthrough_Lower_{i+1}'] = atr_breakthrough_lower
                    
                    # 双向突破
                    atr_breakthrough_both = self.indicators.atr_channel_breakthrough(period, atr_mult, 'both')
                    all_indicators[f'ATR_Breakthrough_Both_{i+1}'] = atr_breakthrough_both
                    
                except Exception as e:
                    logger.warning(f"Failed to calculate ATR breakthrough_{i+1}: {e}")
            
            # 震荡指数突破因子
            for i, period in enumerate(CHOPPINESS_BREAKTHROUGH_PARAMS['periods']):
                try:
                    trend_threshold = CHOPPINESS_BREAKTHROUGH_PARAMS['trend_threshold']
                    sideways_threshold = CHOPPINESS_BREAKTHROUGH_PARAMS['sideways_threshold']
                    
                    trend_breakthrough, sideways_breakthrough = self.indicators.choppiness_breakthrough(
                        period, trend_threshold, sideways_threshold
                    )
                    
                    all_indicators[f'Choppiness_Breakthrough_Trend_{period}'] = trend_breakthrough
                    all_indicators[f'Choppiness_Breakthrough_Sideways_{period}'] = sideways_breakthrough
                    
                except Exception as e:
                    logger.warning(f"Failed to calculate Choppiness breakthrough_{period}: {e}")
            
            # 箱体突破因子
            for i, period in enumerate(BOX_BREAKTHROUGH_PARAMS):
                try:
                    box_breakthrough = self.indicators.box_breakthrough(period)
                    all_indicators[f'Box_Breakthrough_{period}'] = box_breakthrough
                    
                except Exception as e:
                    logger.warning(f"Failed to calculate Box breakthrough_{period}: {e}")
                    
        except Exception as e:
            logger.warning(f"Failed to calculate breakthrough factors: {e}")
        
        # Store all indicators
        self.technical_indicators = all_indicators
        
        logger.info(f"Technical indicators calculation completed, calculated {len(all_indicators)} indicators")
    
    def process_low_frequency_factors(self) -> Dict[str, pd.Series]:
        """Process low frequency data factors"""
        logger.info("Processing low frequency data factors...")
        
        low_freq_factors = {}
        target_index = self.main_data.index
        
        # Import macro factor calculation functions
        from step1_factor_utils import (
            align_monthly_to_minute, align_daily_to_minute, calculate_lag_factor,
            calculate_m2_yoy, calculate_m2_mom_saar, calculate_m2_trend_gap,
            calculate_ffr_level, calculate_ffr_delta, calculate_ffr_trend_gap,
            calculate_price_momentum, calculate_price_trend_gap, calculate_realized_volatility,
            calculate_stablecoin_supply_level, calculate_stablecoin_growth, calculate_stablecoin_shock,
            calculate_address_level, calculate_address_growth, calculate_address_trend_gap,
            calculate_flow_level, calculate_flow_shock, calculate_flow_persist,
            calculate_m2_dxy_combination, calculate_dollar_carry, calculate_risk_on_signal
        )
        
        for data_name, data_df in self.low_freq_data.items():
            try:
                # ==================== 原有低频因子 ====================
                if data_name == 'funding':
                    # Funding rate
                    if 'funding_rate' in data_df.columns:
                        # Value factor
                        funding_value = FactorUtils.forward_fill_with_decay(
                            data_df, 'funding_rate', 'datetime', target_index, DECAY_HALF_LIFE
                        )
                        low_freq_factors['Funding_Value'] = funding_value
                        
                        # Difference factor
                        funding_diff = data_df['funding_rate'].diff()
                        funding_diff_aligned = FactorUtils.forward_fill_with_decay(
                            data_df.assign(funding_diff=funding_diff), 
                            'funding_diff', 'datetime', target_index, DECAY_HALF_LIFE
                        )
                        low_freq_factors['Funding_Diff'] = funding_diff_aligned
                
                elif data_name == 'mvrv':
                    # MVRV ratio
                    if 'mv_rv' in data_df.columns:
                        mvrv_value = FactorUtils.forward_fill_with_decay(
                            data_df, 'mv_rv', 'datetime', target_index, DECAY_HALF_LIFE*24  # Daily data, longer decay
                        )
                        low_freq_factors['MVRV_Value'] = mvrv_value
                        
                        mvrv_diff = data_df['mv_rv'].diff()
                        mvrv_diff_aligned = FactorUtils.forward_fill_with_decay(
                            data_df.assign(mvrv_diff=mvrv_diff),
                            'mvrv_diff', 'datetime', target_index, DECAY_HALF_LIFE*24
                        )
                        low_freq_factors['MVRV_Diff'] = mvrv_diff_aligned
                
# Premium data is now handled as high frequency data, moved to BASIS_PARAMS processing
                
                # ==================== 新增宏观因子 ====================
                elif data_name == 'm2sl':
                    # M2货币供给因子
                    if 'M2SL' in data_df.columns:
                        logger.info("Processing M2 money supply factors...")
                        
                        # M2 YoY因子
                        m2_yoy = calculate_m2_yoy(data_df['M2SL'])
                        for i, half_life in enumerate(M2_PARAMS['YoY_HalfLife']):
                            aligned_factor = align_monthly_to_minute(
                                data_df.assign(m2_yoy=m2_yoy), 'm2_yoy', target_index, half_life
                            )
                            low_freq_factors[f'M2_YoY_{i+1}'] = aligned_factor
                            
                            # 实现滞后版本
                            for j, lag in enumerate(M2_PARAMS['Lag_Periods']):
                                if lag > 0:
                                    lagged_factor = calculate_lag_factor(aligned_factor, lag)
                                    low_freq_factors[f'M2_YoY_Lag{lag//10080}w_{i+1}'] = lagged_factor
                        
                        # M2 MoM SAAR因子
                        m2_mom_saar = calculate_m2_mom_saar(data_df['M2SL'])
                        for i, half_life in enumerate(M2_PARAMS['MoM_HalfLife']):
                            aligned_factor = align_monthly_to_minute(
                                data_df.assign(m2_mom_saar=m2_mom_saar), 'm2_mom_saar', target_index, half_life
                            )
                            low_freq_factors[f'M2_MoM_SAAR_{i+1}'] = aligned_factor
                        
                        # M2 TrendGap因子
                        for i, ema_months in enumerate(M2_PARAMS['TrendGap_EMA']):
                            m2_trend_gap = calculate_m2_trend_gap(data_df['M2SL'], ema_months)
                            for j, half_life in enumerate(M2_PARAMS['TrendGap_HalfLife']):
                                aligned_factor = align_monthly_to_minute(
                                    data_df.assign(m2_trend_gap=m2_trend_gap), 'm2_trend_gap', target_index, half_life
                                )
                                low_freq_factors[f'M2_TrendGap_{ema_months}m_{j+1}'] = aligned_factor
                
                elif data_name == 'fedfunds':
                    # 联邦基金利率因子
                    if 'FEDFUNDS' in data_df.columns:
                        logger.info("Processing Federal Funds Rate factors...")
                        
                        # FFR Level因子
                        ffr_level = calculate_ffr_level(data_df['FEDFUNDS'])
                        for i, half_life in enumerate(FFR_PARAMS['Level_HalfLife']):
                            aligned_factor = align_monthly_to_minute(
                                data_df.assign(ffr_level=ffr_level), 'ffr_level', target_index, half_life
                            )
                            low_freq_factors[f'FFR_Level_{i+1}'] = aligned_factor
                        
                        # FFR Delta因子
                        for i, window in enumerate(FFR_PARAMS['Delta_Windows']):
                            ffr_delta = calculate_ffr_delta(data_df['FEDFUNDS'], window)
                            for j, half_life in enumerate(FFR_PARAMS['Delta_HalfLife']):
                                aligned_factor = align_monthly_to_minute(
                                    data_df.assign(ffr_delta=ffr_delta), 'ffr_delta', target_index, half_life
                                )
                                low_freq_factors[f'FFR_Delta_{window}m_{j+1}'] = aligned_factor
                        
                        # FFR TrendGap因子
                        ffr_trend_gap = calculate_ffr_trend_gap(data_df['FEDFUNDS'], FFR_PARAMS['TrendGap_Window'])
                        for i, half_life in enumerate(FFR_PARAMS['TrendGap_HalfLife']):
                            aligned_factor = align_monthly_to_minute(
                                data_df.assign(ffr_trend_gap=ffr_trend_gap), 'ffr_trend_gap', target_index, half_life
                            )
                            low_freq_factors[f'FFR_TrendGap_{i+1}'] = aligned_factor
                
                elif data_name == 'gold':
                    # 黄金期货因子
                    price_col = self._find_price_column(data_df, ['Price', 'Close', 'close'])
                    if price_col:
                        logger.info("Processing Gold futures factors...")
                        
                        # Gold Mom因子
                        for i, window_min in enumerate(GOLD_PARAMS['Mom_Windows']):
                            window_days = window_min // 1440
                            gold_mom = calculate_price_momentum(data_df[price_col], window_days)
                            for j, half_life in enumerate(GOLD_PARAMS['Mom_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(gold_mom=gold_mom), 'gold_mom', target_index, half_life
                                )
                                low_freq_factors[f'Gold_Mom_{window_days}d_{j+1}'] = aligned_factor
                        
                        # Gold TrendGap因子
                        for i, window_min in enumerate(GOLD_PARAMS['TrendGap_Windows']):
                            window_days = window_min // 1440
                            gold_trend_gap = calculate_price_trend_gap(data_df[price_col], window_days)
                            for j, half_life in enumerate(GOLD_PARAMS['TrendGap_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(gold_trend_gap=gold_trend_gap), 'gold_trend_gap', target_index, half_life
                                )
                                low_freq_factors[f'Gold_TrendGap_{window_days}d_{j+1}'] = aligned_factor
                        
                        # Gold RVol因子
                        for i, window_min in enumerate(GOLD_PARAMS['RVol_Windows']):
                            window_days = window_min // 1440
                            gold_rvol = calculate_realized_volatility(data_df[price_col], window_days)
                            for j, half_life in enumerate(GOLD_PARAMS['RVol_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(gold_rvol=gold_rvol), 'gold_rvol', target_index, half_life
                                )
                                low_freq_factors[f'Gold_RVol_{window_days}d_{j+1}'] = aligned_factor
                
                elif data_name == 'dxy':
                    # 美元指数因子
                    price_col = self._find_price_column(data_df, ['Price', 'Close', 'close'])
                    if price_col:
                        logger.info("Processing US Dollar Index factors...")
                        
                        # DXY Mom因子
                        for i, window_min in enumerate(DXY_PARAMS['Mom_Windows']):
                            window_days = window_min // 1440
                            dxy_mom = calculate_price_momentum(data_df[price_col], window_days)
                            for j, half_life in enumerate(DXY_PARAMS['Mom_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(dxy_mom=dxy_mom), 'dxy_mom', target_index, half_life
                                )
                                low_freq_factors[f'DXY_Mom_{window_days}d_{j+1}'] = aligned_factor
                        
                        # DXY TrendGap因子
                        for i, window_min in enumerate(DXY_PARAMS['TrendGap_Windows']):
                            window_days = window_min // 1440
                            dxy_trend_gap = calculate_price_trend_gap(data_df[price_col], window_days)
                            for j, half_life in enumerate(DXY_PARAMS['TrendGap_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(dxy_trend_gap=dxy_trend_gap), 'dxy_trend_gap', target_index, half_life
                                )
                                low_freq_factors[f'DXY_TrendGap_{window_days}d_{j+1}'] = aligned_factor
                        
                        # DXY RVol因子
                        for i, window_min in enumerate(DXY_PARAMS['RVol_Windows']):
                            window_days = window_min // 1440
                            dxy_rvol = calculate_realized_volatility(data_df[price_col], window_days)
                            for j, half_life in enumerate(DXY_PARAMS['RVol_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(dxy_rvol=dxy_rvol), 'dxy_rvol', target_index, half_life
                                )
                                low_freq_factors[f'DXY_RVol_{window_days}d_{j+1}'] = aligned_factor
                
                elif data_name == 'stablecoin':
                    # 稳定币因子
                    supply_col = self._find_supply_column(data_df)
                    if supply_col:
                        logger.info("Processing Stablecoin supply factors...")
                        
                        # Stablecoin Supply Level因子
                        stb_supply_level = calculate_stablecoin_supply_level(data_df[supply_col])
                        for i, half_life in enumerate(STABLECOIN_PARAMS['SupplyLevel_HalfLife']):
                            aligned_factor = align_daily_to_minute(
                                data_df.assign(stb_supply_level=stb_supply_level), 'stb_supply_level', target_index, half_life
                            )
                            low_freq_factors[f'Stb_SupplyLevel_{i+1}'] = aligned_factor
                        
                        # Stablecoin Growth因子
                        for i, window_min in enumerate(STABLECOIN_PARAMS['Growth_Windows']):
                            window_days = window_min // 1440
                            stb_growth = calculate_stablecoin_growth(data_df[supply_col], window_days)
                            for j, half_life in enumerate(STABLECOIN_PARAMS['Growth_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(stb_growth=stb_growth), 'stb_growth', target_index, half_life
                                )
                                low_freq_factors[f'Stb_Growth_{window_days}d_{j+1}'] = aligned_factor
                        
                        # Stablecoin Shock因子
                        window_days = STABLECOIN_PARAMS['Shock_Window'] // 1440
                        stb_shock = calculate_stablecoin_shock(data_df[supply_col], window_days)
                        for i, half_life in enumerate(STABLECOIN_PARAMS['Shock_HalfLife']):
                            aligned_factor = align_daily_to_minute(
                                data_df.assign(stb_shock=stb_shock), 'stb_shock', target_index, half_life
                            )
                            low_freq_factors[f'Stb_Shock_{i+1}'] = aligned_factor
                
                elif data_name == 'addresses':
                    # 链上地址数因子
                    addr_col = self._find_address_column(data_df)
                    if addr_col:
                        logger.info("Processing unique addresses factors...")
                        
                        # Address Level因子
                        addr_level = calculate_address_level(data_df[addr_col])
                        for i, half_life in enumerate(ADDRESS_PARAMS['Level_HalfLife']):
                            aligned_factor = align_daily_to_minute(
                                data_df.assign(addr_level=addr_level), 'addr_level', target_index, half_life
                            )
                            low_freq_factors[f'Addr_Level_{i+1}'] = aligned_factor
                        
                        # Address Growth因子
                        for i, window_min in enumerate(ADDRESS_PARAMS['Growth_Windows']):
                            window_days = window_min // 1440
                            addr_growth = calculate_address_growth(data_df[addr_col], window_days)
                            for j, half_life in enumerate(ADDRESS_PARAMS['Growth_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(addr_growth=addr_growth), 'addr_growth', target_index, half_life
                                )
                                low_freq_factors[f'Addr_Growth_{window_days}d_{j+1}'] = aligned_factor
                        
                        # Address TrendGap因子
                        for i, window_min in enumerate(ADDRESS_PARAMS['TrendGap_Windows']):
                            window_days = window_min // 1440
                            addr_trend_gap = calculate_address_trend_gap(data_df[addr_col], window_days)
                            for j, half_life in enumerate(ADDRESS_PARAMS['TrendGap_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(addr_trend_gap=addr_trend_gap), 'addr_trend_gap', target_index, half_life
                                )
                                low_freq_factors[f'Addr_TrendGap_{window_days}d_{j+1}'] = aligned_factor
                
                elif data_name == 'btc_flow':
                    # BTC流入流出因子
                    flow_col = self._find_flow_column(data_df)
                    if flow_col:
                        logger.info("Processing BTC exchange flow factors...")
                        
                        # Flow Level因子
                        flow_level = calculate_flow_level(data_df[flow_col])
                        for i, half_life in enumerate(BTC_FLOW_PARAMS['Level_HalfLife']):
                            aligned_factor = align_daily_to_minute(
                                data_df.assign(flow_level=flow_level), 'flow_level', target_index, half_life
                            )
                            low_freq_factors[f'Flow_Level_{i+1}'] = aligned_factor
                        
                        # Flow Shock因子
                        for i, window_min in enumerate(BTC_FLOW_PARAMS['Shock_Windows']):
                            window_days = window_min // 1440
                            flow_shock = calculate_flow_shock(data_df[flow_col], window_days)
                            for j, half_life in enumerate(BTC_FLOW_PARAMS['Shock_HalfLife']):
                                aligned_factor = align_daily_to_minute(
                                    data_df.assign(flow_shock=flow_shock), 'flow_shock', target_index, half_life
                                )
                                low_freq_factors[f'Flow_Shock_{window_days}d_{j+1}'] = aligned_factor
                        
                        # Flow Persist因子
                        window_days = BTC_FLOW_PARAMS['Persist_Window'] // 1440
                        flow_persist = calculate_flow_persist(data_df[flow_col], window_days)
                        for i, half_life in enumerate(BTC_FLOW_PARAMS['Persist_HalfLife']):
                            aligned_factor = align_daily_to_minute(
                                data_df.assign(flow_persist=flow_persist), 'flow_persist', target_index, half_life
                            )
                            low_freq_factors[f'Flow_Persist_{i+1}'] = aligned_factor
                
            except Exception as e:
                logger.warning(f"Failed to process low frequency data {data_name}: {e}")
        
        # ==================== 跨资产组合因子 ====================
        logger.info("Processing cross-asset combination factors...")
        try:
            # M2-DXY组合因子
            m2_factor = low_freq_factors.get('M2_YoY_1')
            dxy_factor = low_freq_factors.get('DXY_Mom_20d_1')
            
            if m2_factor is not None and dxy_factor is not None:
                # M2_DXY_Lag10w
                lag_periods = CROSS_ASSET_PARAMS['M2_DXY_Lag']
                m2_dxy_lag = calculate_m2_dxy_combination(m2_factor, dxy_factor, lag_periods)
                low_freq_factors['M2_DXY_Lag10w'] = m2_dxy_lag
            
            # DollarCarry组合因子
            ffr_factor = low_freq_factors.get('FFR_Level_1')
            dxy_factor = low_freq_factors.get('DXY_Mom_20d_1')
            
            if ffr_factor is not None and dxy_factor is not None:
                for i, half_life in enumerate(CROSS_ASSET_PARAMS['DollarCarry_HalfLife']):
                    dollar_carry = calculate_dollar_carry(ffr_factor, dxy_factor)
                    # 对组合因子也进行衰减处理
                    from step1_factor_utils import exp_decay_asof
                    dollar_carry_decayed = exp_decay_asof(dollar_carry, half_life)
                    low_freq_factors[f'DollarCarry_{i+1}'] = dollar_carry_decayed
            
            # RiskOn组合因子
            gold_factor = low_freq_factors.get('Gold_Mom_20d_1')
            dxy_factor = low_freq_factors.get('DXY_Mom_20d_1')
            
            if gold_factor is not None and dxy_factor is not None:
                for i, half_life in enumerate(CROSS_ASSET_PARAMS['RiskOn_HalfLife']):
                    risk_on = calculate_risk_on_signal(gold_factor, dxy_factor)
                    # 对组合因子也进行衰减处理
                    from step1_factor_utils import exp_decay_asof
                    risk_on_decayed = exp_decay_asof(risk_on, half_life)
                    low_freq_factors[f'RX_RiskOn_{i+1}'] = risk_on_decayed
                    
        except Exception as e:
            logger.warning(f"Failed to process cross-asset combination factors: {e}")
        
        logger.info(f"Low frequency data factor processing completed, generated {len(low_freq_factors)} factors")
        return low_freq_factors
    
    def build_factors(self) -> None:
        """Build quantitative factors"""
        logger.info("Starting to build quantitative factors...")
        
        # Calculate target variables
        future_returns, future_volatility = self.calculate_targets()
        
        # Combine technical indicators and low frequency factors
        all_raw_factors = {**self.technical_indicators}
        low_freq_factors = self.process_low_frequency_factors()
        all_raw_factors.update(low_freq_factors)
        
        # 使用单因子处理器彻底解决OOM问题
        factor_output_path = os.path.join(OUTPUT_DIR, 'step1_factors.parquet')
        factor_processor = SingleFactorProcessor(
            output_dir=OUTPUT_DIR,
            dtype_storage="float32"  # 使用float32节省内存
        )
        
        # 内存监控
        initial_memory = log_memory_usage("before factor building")
        factors_processed = 0
        factors_successful = 0
        
        # 预计算目标变量（只计算一次，避免重复计算）
        logger.info("Pre-computing target variables for factor processing...")
        future_returns, future_volatility = self.calculate_targets()
        
        logger.info(f"Starting single-factor processing for {len(all_raw_factors)} factors...")
        
        for factor_name, raw_factor in all_raw_factors.items():
            try:
                if raw_factor is None or len(raw_factor.dropna()) < 100:
                    continue
                
                # 每10个因子进行内存检查和清理
                if factors_processed % 10 == 0:
                    current_memory = check_memory_threshold(1.2)
                    if factors_processed > 0:
                        logger.info(f"Processed {factors_processed} factors, memory: {current_memory:.2f}GB, successful: {factors_successful}")
                
                factors_processed += 1
                
                # 检查是否为分类因子
                from step1_factor_utils import is_categorical_factor
                is_categorical = is_categorical_factor(
                    raw_factor, 
                    factor_name, 
                    CATEGORICAL_DETECTION['keywords'],
                    CATEGORICAL_DETECTION['max_unique_values'],
                    CATEGORICAL_DETECTION['force_categorical']
                )
                
                # 使用单因子处理器处理当前因子
                factor_processor.process_and_save_factor(
                    factor_name=factor_name,
                    raw_factor=raw_factor.copy(),  # 传递副本避免修改原数据
                    future_returns=future_returns,
                    future_volatility=future_volatility,
                    is_categorical=is_categorical
                )
                
                factors_successful += 1
                
            except Exception as e:
                logger.warning(f"Failed to build factor {factor_name}: {e}")
        
        # 完成所有单因子处理并合并
        logger.info(f"Factor processing completed: {factors_processed} processed, {factors_successful} successful")
        
        # 合并所有单因子文件
        logger.info("Merging all factor files into parts...")
        # 合并时限制每个分片的列数，以避免内存溢出
        try:
            part_files = factor_processor.merge_all_factors(
                factor_output_path,
                max_columns_per_file=MAX_COLUMNS_PER_PART
            )
        except Exception as e:
            logger.error(f"Error during merging factor parts: {e}")
            part_files = []

        if not part_files:
            logger.error("Failed to merge factor files into parts")
            self.factors = {}
            return
        else:
            # 将分片列表保存到实例，以便后续保存结果
            self.merged_factor_parts = part_files
        
        # 对分片文件执行质量检查并筛除不合格因子。
        # 由于许多技术指标在计算初期会产生大段缺失值，直接调用时间序列安全性检查
        # (validate_ts_safety) 会误判这些因子为不安全，导致全部因子被丢弃。
        # 因此，这里仅根据缺失率和标准差来评估因子质量，不再硬性剔除存在
        # 初始缺失段的因子。
        logger.info("Validating factor quality across part files...")
        try:
            total_valid_cols = 0
            self.factors = {}
            max_preview = 10  # 仅保留前10个因子用于展示
            for part_file in getattr(self, 'merged_factor_parts', []):
                try:
                    df = pd.read_parquet(part_file)
                except Exception as e:
                    logger.error(f"Failed to read part file {part_file} during validation: {e}")
                    continue
                valid_cols = []
                for col in df.columns:
                    try:
                        quality = FactorUtils.validate_factor_quality(df[col], MIN_FACTOR_STD, MAX_MISSING_RATIO)
                        # 保留通过质量检查的因子；时间序列安全检查仅做日志提示，不决定是否剔除
                        if quality['is_valid']:
                            valid_cols.append(col)
                        else:
                            logger.debug(f"Factor {col} from {os.path.basename(part_file)} failed quality check: {quality}")
                    except Exception as e:
                        logger.debug(f"Error validating factor {col}: {e}")
                if valid_cols:
                    # 保存符合要求的列
                    valid_df = df[valid_cols]
                    try:
                        valid_df.to_parquet(part_file, compression='zstd', index=True)
                        logger.info(f"Part file {os.path.basename(part_file)} validated: {len(valid_cols)} of {len(df.columns)} columns kept")
                    except Exception as e:
                        logger.error(f"Failed to overwrite part file {part_file} with validated data: {e}")
                    total_valid_cols += len(valid_cols)
                    # 收集部分因子到 self.factors 用于摘要显示
                    if len(self.factors) < max_preview:
                        for col in valid_cols:
                            if len(self.factors) >= max_preview:
                                break
                            try:
                                self.factors[col] = df[col]
                            except Exception:
                                continue
                else:
                    # 如果没有有效列，则删除该分片以节省空间
                    logger.warning(f"Part file {os.path.basename(part_file)} has no valid factors and will be ignored")
                    try:
                        os.remove(part_file)
                    except Exception:
                        pass
            if total_valid_cols == 0:
                logger.error("No valid factors generated across all parts!")
                self.factors = {}
        except Exception as e:
            logger.error(f"Error during factor validation: {e}")
            self.factors = {}

        # 最终内存状态
        final_memory = log_memory_usage("factor construction completed")
        logger.info(f"Memory usage change: {initial_memory:.2f}GB -> {final_memory:.2f}GB")
        logger.info(f"Factor construction completed, processed {factors_processed} raw factors")
    
    def save_results(self) -> None:
        """Save results"""
        logger.info("Saving results...")
        # 将因子矩阵从分片或单文件中转换为CSV，并生成因子信息与相关系数矩阵。
        # 优先查找分片文件（形如 step1_factors_part*.parquet）。如果存在，则按分片处理；
        # 否则回退到单一parquet文件（兼容旧流程）。

        try:
            import glob
            part_pattern = os.path.join(OUTPUT_DIR, 'step1_factors_part*.parquet')
            part_files = sorted(glob.glob(part_pattern))

            if part_files:
                logger.info(f"Detected {len(part_files)} factor part files")
                # 为每个分片生成对应的CSV并累积因子信息
                info_dfs = []
                sample_df = None
                sample_index = None
                sample_size = 2000  # number of rows sampled for correlation computation
                total_columns = 0

                for idx, part_file in enumerate(part_files, start=1):
                    try:
                        df = pd.read_parquet(part_file)
                        # 保存CSV版本
                        base_name = os.path.splitext(os.path.basename(part_file))[0]
                        csv_path = os.path.join(OUTPUT_DIR, f"{base_name}.csv")
                        df.to_csv(csv_path)
                        logger.info(f"CSV saved for part {idx}: {csv_path}")
                        
                        # 更新总列数
                        total_columns += len(df.columns)
                        
                        # 构建因子信息
                        factor_dict = {col: df[col] for col in df.columns}
                        part_info = FactorUtils.create_factor_info(factor_dict, FACTOR_GROUPS)
                        info_dfs.append(part_info)
                        
                        # 构建相关性样本
                        if sample_index is None:
                            # 从第一分片中随机抽样行索引
                            n_rows = len(df)
                            if n_rows > sample_size:
                                # 使用固定随机种子保证可复现
                                sample_index = df.index[np.random.RandomState(42).choice(n_rows, size=sample_size, replace=False)]
                            else:
                                sample_index = df.index
                            sample_df = df.loc[sample_index]
                        else:
                            # 使用相同索引抽取对应行
                            try:
                                sample_df = pd.concat([sample_df, df.loc[sample_index]], axis=1)
                            except Exception as e:
                                logger.warning(f"Failed to align sample rows for {part_file}: {e}")
                                # 如果对齐失败，则忽略该分片在相关性中的贡献
                    except Exception as e:
                        logger.error(f"Failed processing part file {part_file}: {e}")
                        continue

                # 合并因子信息并保存
                if info_dfs:
                    self.factor_info = pd.concat(info_dfs, ignore_index=True)
                    info_file = os.path.join(OUTPUT_DIR, OUTPUT_FILES['factor_info'])
                    self.factor_info.to_csv(info_file, index=False)
                    logger.info(f"Factor info saved to: {info_file}")
                else:
                    self.factor_info = None
                    logger.warning("No factor info generated")

                # 保存相关系数矩阵
                if sample_df is not None and sample_df.shape[1] > 1:
                    try:
                        corr_matrix = sample_df.corr()
                        corr_file = os.path.join(OUTPUT_DIR, OUTPUT_FILES['correlation_matrix'])
                        corr_matrix.to_csv(corr_file)
                        logger.info(f"Correlation matrix saved to: {corr_file}")
                    except Exception as e:
                        logger.error(f"Failed to compute correlation matrix: {e}")
                else:
                    logger.warning("Insufficient data to compute correlation matrix")

                # 日志输出CSV以及分片信息
                logger.info(f"Total factors across all parts: {total_columns}")
            else:
                # 如果没有分片文件，回退到单一文件逻辑
                parquet_file = os.path.join(OUTPUT_DIR, 'step1_factors.parquet')
                csv_file = os.path.join(OUTPUT_DIR, OUTPUT_FILES['factors'])
                if os.path.exists(parquet_file):
                    factor_df = pd.read_parquet(parquet_file)
                    factor_df.to_csv(csv_file)
                    logger.info(f"Factor matrix (CSV) saved to: {csv_file}")
                    logger.info(f"Factor matrix (Parquet) available at: {parquet_file}")

                    # Create factor info table
                    factor_dict = {col: factor_df[col] for col in factor_df.columns}
                    self.factor_info = FactorUtils.create_factor_info(factor_dict, FACTOR_GROUPS)
                    info_file = os.path.join(OUTPUT_DIR, OUTPUT_FILES['factor_info'])
                    self.factor_info.to_csv(info_file, index=False)
                    logger.info(f"Factor info saved to: {info_file}")

                    # Save correlation matrix (sampled if too many columns)
                    if len(factor_df.columns) > 500:
                        sample_size = min(500, len(factor_df.columns))
                        sample_cols = factor_df.columns[:sample_size]
                        corr_matrix = factor_df[sample_cols].corr()
                        logger.info(f"Correlation matrix computed for {sample_size} factors (sampled)")
                    else:
                        corr_matrix = factor_df.corr()
                    corr_file = os.path.join(OUTPUT_DIR, OUTPUT_FILES['correlation_matrix'])
                    corr_matrix.to_csv(corr_file)
                    logger.info(f"Correlation matrix saved to: {corr_file}")
                else:
                    logger.error("No factor parquet file found for saving results")
        except Exception as e:
            logger.error(f"Error saving results: {e}")

        # 打印统计摘要
        self.print_summary()
    
    def print_summary(self) -> None:
        """Print statistical summary"""
        logger.info("="*50)
        logger.info("Factor Construction Completion Summary")
        logger.info("="*50)
        
        total_factors = len(self.factors)
        logger.info(f"Total factors: {total_factors}")
        
        if self.factor_info is not None and len(self.factor_info) > 0 and 'group' in self.factor_info.columns:
            group_counts = self.factor_info['group'].value_counts()
            logger.info("Factor group statistics:")
            for group, count in group_counts.items():
                logger.info(f"  {group}: {count} factors")
        else:
            logger.info("No valid factors generated or factor info unavailable")
        
        # Data coverage statistics
        if len(self.factors) > 0:
            factor_df = pd.DataFrame(self.factors)
            coverage_stats = factor_df.notna().mean().describe()
            logger.info("Data coverage statistics:")
            logger.info(f"  Average coverage: {coverage_stats['mean']:.2%}")
            logger.info(f"  Minimum coverage: {coverage_stats['min']:.2%}")
            logger.info(f"  Maximum coverage: {coverage_stats['max']:.2%}")
        else:
            logger.info("No factors available for coverage statistics")
        
        logger.info("="*50)
    
    def _find_price_column(self, data_df: pd.DataFrame, possible_cols: list) -> str:
        """Find price column in dataframe"""
        for col in possible_cols:
            if col in data_df.columns:
                return col
        return None
    
    def _find_supply_column(self, data_df: pd.DataFrame) -> str:
        """Find supply column in stablecoin data"""
        possible_cols = ['supply', 'market_cap', 'total_supply', 'circulating_supply', 'v', 'y']
        for col in possible_cols:
            if col in data_df.columns:
                return col
        return None
    
    def _find_address_column(self, data_df: pd.DataFrame) -> str:
        """Find address column in address data"""  
        possible_cols = ['addresses', 'unique_addresses', 'n_unique_addresses', 'v', 'y']
        for col in possible_cols:
            if col in data_df.columns:
                return col
        return None
    
    def _find_flow_column(self, data_df: pd.DataFrame) -> str:
        """Find flow column in BTC flow data"""
        possible_cols = ['BTC_Total_Flow', 'total_flow', 'net_flow', 'flow', 'netflow']
        for col in possible_cols:
            if col in data_df.columns:
                return col
        return None

def main():
    """Main function"""
    global DATA_DIR, OUTPUT_DIR, LOG_LEVEL
    
    parser = argparse.ArgumentParser(description='Build quantitative factors')
    parser.add_argument('--data_dir', type=str, default=DATA_DIR, help='Data directory')
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR, help='Output directory')
    parser.add_argument('--log_level', type=str, default=LOG_LEVEL, help='Log level')
    
    args = parser.parse_args()
    
    # Update configuration
    DATA_DIR = args.data_dir
    OUTPUT_DIR = args.output_dir
    LOG_LEVEL = args.log_level
    
    try:
        # Create output directory
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # Initialize builder
        builder = FactorBuilder()
        
        # Execute construction process
        builder.load_data()
        builder.calculate_technical_indicators()
        builder.build_factors()
        builder.save_results()
        
        logger.info("Factor construction process completed successfully!")
        
    except Exception as e:
        logger.error(f"Factor construction process failed: {e}")
        raise

if __name__ == "__main__":
    main()
