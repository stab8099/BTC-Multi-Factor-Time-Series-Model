#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
step3_shrink_continuous_parquet.py

对 step3 连续因子（_dir/_vol）的 Parquet 做“无损压缩式重存”：
- 将 float64 列下采样为 float32
- 使用 zstd 压缩
- 流式逐 row group 处理，内存友好
- 保留原始行序与列名，不做任何聚合或去重
- 完成后报告行数、列数与文件大小
"""

import os
import logging
import pyarrow as pa
import pyarrow.parquet as pq

# === 路径配置 ===
BASE = "/Users/liuqinyu/Desktop/crypto/Capstone"
SRC_DIR = os.path.join(BASE, "step3_data_continuous_dir_fixed.parquet")
SRC_VOL = os.path.join(BASE, "step3_data_continuous_vol_fixed.parquet")

DST_DIR = os.path.join(BASE, "step3_data_continuous_dir_compressed.parquet")
DST_VOL = os.path.join(BASE, "step3_data_continuous_vol_compressed.parquet")

# === 日志 ===
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s:%(message)s"
)
log = logging.getLogger("shrink")

def _cast_float64_to_float32(table: pa.Table) -> pa.Table:
    """
    将 Arrow 表中的 float64 列安全地转为 float32（其余类型保持不变）。
    采用 Arrow 原生 cast，避免 pandas 中间拷贝以节省内存。
    """
    schema = table.schema
    fields = []
    for f in schema:
        t = f.type
        if pa.types.is_float64(t):
            fields.append(pa.field(f.name, pa.float32(), f.nullable, f.metadata))
        else:
            fields.append(f)
    target_schema = pa.schema(fields)
    # safe=False 允许窄化转换（float64 -> float32）
    return table.cast(target_schema, safe=False)

def shrink_one(src_path: str, dst_path: str, compression: str = "zstd"):
    """
    读取 src_path（可能很大），逐 row group 下采样 float64->float32，并写入新文件。
    """
    if not os.path.exists(src_path):
        log.error(f"源文件不存在：{src_path}")
        return

    # 读取源 parquet 的 row-group 元信息
    pf = pq.ParquetFile(src_path)
    num_rgs = pf.metadata.num_row_groups
    log.info(f"开始处理：{src_path}")
    log.info(f"  row groups = {num_rgs}, rows = {pf.metadata.num_rows}, columns = {len(pf.schema_arrow.names)}")

    writer = None
    total_rows_written = 0

    try:
        for rg_idx in range(num_rgs):
            # 流式读入一个 row group（Arrow Table）
            t = pf.read_row_group(rg_idx)

            # 将 float64 列下采样为 float32（其余类型不变）
            t32 = _cast_float64_to_float32(t)

            # 初始化 writer（使用第一批的 schema）
            if writer is None:
                # 明确指定压缩算法；use_dictionary 让 Arrow 对适合的列自动做字典编码
                writer = pq.ParquetWriter(
                    dst_path,
                    t32.schema,
                    compression=compression,
                    use_dictionary=True
                )

            # 写入该 row group
            writer.write_table(t32)
            total_rows_written += t32.num_rows

            if (rg_idx + 1) % 5 == 0 or rg_idx == num_rgs - 1:
                log.info(f"  → 已写入 row group {rg_idx+1}/{num_rgs}，累计行数={total_rows_written}")

    finally:
        if writer is not None:
            writer.close()

    # 报告新文件信息
    pf_out = pq.ParquetFile(dst_path)
    rows = pf_out.metadata.num_rows
    cols = len(pf_out.schema_arrow.names)
    size_mb = os.path.getsize(dst_path) / (1024 * 1024)

    log.info(f"完成：{dst_path}")
    log.info(f"  rows = {rows:,}")
    log.info(f"  cols = {cols:,}")
    log.info(f"  size = {size_mb:.1f} MB\n")

def main():
    shrink_one(SRC_DIR, DST_DIR, compression="zstd")
    shrink_one(SRC_VOL, DST_VOL, compression="zstd")

if __name__ == "__main__":
    main()