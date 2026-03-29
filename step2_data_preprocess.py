#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step2_data_preprocess.py (progress, single-fetch, reader-safe)
将 step1_data_{dir,vol}.parquet 裁剪为从 2020-03-15 起的数据，
并分别保存为 step2_data_{dir,vol}.parquet，实时进度/吞吐/ETA。

要点：
- 谓词按列类型选择：TIMESTAMP 直接比较 / ISO 字符串字面量比较 / 否则回退 try_cast
- DuckDB 多线程 + 对象缓存 + 临时目录
- 先 count(*) 得到过滤后总行数；随后**仅一次** fetch，读取 RecordBatchReader/RecordBatch
- 避免在同一查询上多次 fetch 导致 “There is no query result”
"""

import os
import re
import time
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

# ---- 基础路径与文件名 ----
ROOT = "/Users/liuqinyu/Desktop/crypto/Capstone"
IN_DIR = "step1_data_dir.parquet"
IN_VOL = "step1_data_vol.parquet"
OUT_DIR = "step2_data_dir.parquet"
OUT_VOL = "step2_data_vol.parquet"

# 统一起始时间（含当天）
START_TS = "2020-03-15 00:00:00"
DATETIME_COL = "datetime"

# 并行线程数（None=按CPU核数自动）
DUCKDB_THREADS = None

# 指定 DuckDB 临时目录（用于外部排序/IO 回退）
TEMP_DIR = ROOT

# 进度刷新频率（秒）
PROGRESS_REFRESH_SEC = 0.5
# -----------------------


def q(identifier: str) -> str:
    """SQL 标识符转义（双引号包裹，内部双引号转义）"""
    return '"' + identifier.replace('"', '""') + '"'


def parquet_schema(path: str) -> pa.Schema:
    return pq.ParquetFile(path).schema_arrow


def detect_predicate_mode(parquet_path: str, dt_col: str) -> str:
    """
    检测用哪种过滤谓词更利于行组下推：
    返回 'ts'（时间戳比较）/ 'str'（ISO 字符串比较）/ 'cast'（回退 try_cast）
    """
    pf = pq.ParquetFile(parquet_path)
    schema = pf.schema_arrow
    names = [f.name for f in schema]
    if dt_col not in names:
        raise RuntimeError(f"{parquet_path} 中找不到列 {dt_col}")

    field = schema.field(dt_col)
    t = field.type

    if pa.types.is_timestamp(t) or pa.types.is_date(t):
        return "ts"

    if pa.types.is_string(t) and pf.metadata is not None:
        col_index = names.index(dt_col)
        iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}:\d{2}(\.\d{1,6})?)?$")
        for rg in range(pf.metadata.num_row_groups):
            ci = pf.metadata.row_group(rg).column(col_index)
            stats = ci.statistics
            if stats and stats.has_min_max and isinstance(stats.min, (bytes, str)):
                v = stats.min.decode() if isinstance(stats.min, bytes) else stats.min
                if v and iso_re.match(v):
                    return "str"
    return "cast"


def build_predicate(parquet_path: str, dt_col: str, start_ts: str) -> str:
    mode = detect_predicate_mode(parquet_path, dt_col)
    col = q(dt_col)
    if mode == "ts":
        return f"{col} >= TIMESTAMP '{start_ts}'"
    elif mode == "str":
        return f"{col} >= '{start_ts}'"
    else:
        return f"try_cast({col} AS TIMESTAMP) >= TIMESTAMP '{start_ts}'"


def setup_duckdb(con: duckdb.DuckDBPyConnection):
    """设置 DuckDB 并行 & 缓存 & 临时目录（兼容旧版）。"""
    try:
        n = int(DUCKDB_THREADS) if DUCKDB_THREADS is not None else (os.cpu_count() or 4)
        con.execute(f"PRAGMA threads={max(1, n)}")
    except Exception:
        pass
    try:
        con.execute("PRAGMA enable_object_cache=true")
    except Exception:
        pass
    try:
        if TEMP_DIR and os.path.isdir(TEMP_DIR):
            con.execute(f"PRAGMA temp_directory='{TEMP_DIR}'")
    except Exception:
        pass


def human(n):
    """友好显示规模。"""
    if n is None:
        return "unknown"
    if n < 1_000:
        return f"{n}"
    if n < 1_000_000:
        return f"{n/1_000:.1f}k"
    if n < 1_000_000_000:
        return f"{n/1_000_000:.1f}M"
    return f"{n/1_000_000_000:.1f}B"


def write_batches_with_progress(writer: pq.ParquetWriter,
                                batches_iter,
                                processed: int,
                                total_rows: int,
                                t_start: float,
                                last_print_ref: list):
    """
    将 batches_iter 中的 RecordBatch 逐个写出，并更新进度。
    last_print_ref: [last_print_time]（可变引用）。
    返回更新后的 processed。
    """
    for b in batches_iter:
        if not isinstance(b, pa.RecordBatch):
            # 容错：转 Table 再拆回 batch
            tbl = pa.Table.from_batches([b])
            for bb in tbl.to_batches():
                writer.write_table(pa.Table.from_batches([bb]))
                processed += bb.num_rows
        else:
            writer.write_table(pa.Table.from_batches([b]))
            processed += b.num_rows

        now = time.perf_counter()
        if now - last_print_ref[0] >= PROGRESS_REFRESH_SEC:
            pct = processed / total_rows * 100.0 if total_rows else 100.0
            elapsed = now - t_start
            rps = processed / max(elapsed, 1e-6)
            remain = (total_rows - processed) / max(rps, 1e-6) if total_rows else 0.0
            bar_len = 24
            filled = int(bar_len * pct / 100.0)
            bar = "█" * filled + "·" * (bar_len - filled)
            print(f"\r[WRITE] |{bar}| {pct:5.1f}%  "
                  f"{human(processed)}/{human(total_rows)} rows  "
                  f"{rps:,.0f} rows/s  ETA {remain:5.1f}s", end="", flush=True)
            last_print_ref[0] = now
    return processed


def clip_with_progress(con: duckdb.DuckDBPyConnection, in_path: str, out_path: str,
                       dt_col: str, start_ts: str):
    """
    统计过滤后总行数 → 单次 fetch 获取 Arrow reader/batch → 流式写 Parquet → 实时进度。
    """
    predicate = build_predicate(in_path, dt_col, start_ts)
    tbl_sql = f"FROM read_parquet('{in_path}') WHERE {predicate}"

    # 1) 统计过滤后总行数（用于进度）
    t0 = time.perf_counter()
    total_rows = con.execute(f"SELECT count(*) {tbl_sql}").fetchone()[0]
    t_cnt = time.perf_counter() - t0
    print(f"[COUNT] {os.path.basename(in_path)} 过滤后行数：{human(total_rows)}（{t_cnt:.1f}s）")

    # 2) 如果 0 行，写空表
    if total_rows == 0:
        con.execute(f"SELECT * {tbl_sql} LIMIT 0")
        empty_tab = con.fetch_arrow_table()
        pq.write_table(empty_tab, out_path, compression="zstd")
        print(f"[OK] 无满足数据，已写空 Parquet：{out_path}")
        return

    # 3) 执行查询，**仅一次**获取 Arrow 结果
    con.execute(f"SELECT * {tbl_sql}")
    item = con.fetch_record_batch()  # 可能是 RecordBatchReader 或 RecordBatch（或 None）

    # 4) 初始化 writer（用同一查询再开一个连接拿 schema 的方法去掉，直接从 item 推断）
    # 若 item 是 reader，可先 read1 个 batch 拿 schema，再把它也写回去
    writer = None
    processed = 0
    t_start = time.perf_counter()
    last_print_ref = [t_start]

    def ensure_writer_from_batch(batch):
        nonlocal writer
        if writer is None:
            tbl = pa.Table.from_batches([batch])
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        return pa.Table.from_batches([batch])

    if isinstance(item, pa.RecordBatchReader):
        # 先尝试读一个 batch 建立 writer
        try:
            first_batch = item.read_next_batch()
        except StopIteration:
            first_batch = None
        if first_batch is not None and first_batch.num_rows > 0:
            tbl = ensure_writer_from_batch(first_batch)
            writer.write_table(tbl)
            processed += first_batch.num_rows
        # 继续写剩余批次
        processed = write_batches_with_progress(writer, item, processed, total_rows, t_start, last_print_ref)

    elif isinstance(item, pa.RecordBatch):
        tbl = ensure_writer_from_batch(item)
        writer.write_table(tbl)
        processed += item.num_rows
        # 没有 reader，单批就结束

    else:
        # 回退：直接整表拉（不常见）
        tbl = con.fetch_arrow_table()
        if tbl.num_rows > 0:
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
            for bb in tbl.to_batches():
                writer.write_table(pa.Table.from_batches([bb]))
                processed += bb.num_rows
                now = time.perf_counter()
                if now - last_print_ref[0] >= PROGRESS_REFRESH_SEC:
                    pct = processed / total_rows * 100.0
                    elapsed = now - t_start
                    rps = processed / max(elapsed, 1e-6)
                    remain = (total_rows - processed) / max(rps, 1e-6)
                    bar_len = 24
                    filled = int(bar_len * pct / 100.0)
                    bar = "█" * filled + "·" * (bar_len - filled)
                    print(f"\r[WRITE] |{bar}| {pct:5.1f}%  "
                          f"{human(processed)}/{human(total_rows)} rows  "
                          f"{rps:,.0f} rows/s  ETA {remain:5.1f}s", end="", flush=True)
                    last_print_ref[0] = now

    # 5) 收尾
    if writer is not None:
        writer.close()
    print()  # 进度换行
    total_elapsed = time.perf_counter() - t_start
    try:
        sz_gb = os.path.getsize(out_path) / (1024**3)
        print(f"[OK] 写出 {out_path}  大小 ~{sz_gb:.2f} GB  用时 {total_elapsed:.1f}s")
    except Exception:
        print(f"[OK] 写出 {out_path}  用时 {total_elapsed:.1f}s")


def main():
    in_dir_path = os.path.join(ROOT, IN_DIR)
    in_vol_path = os.path.join(ROOT, IN_VOL)
    out_dir_path = os.path.join(ROOT, OUT_DIR)
    out_vol_path = os.path.join(ROOT, OUT_VOL)

    assert os.path.isfile(in_dir_path), f"缺少输入文件：{in_dir_path}"
    assert os.path.isfile(in_vol_path), f"缺少输入文件：{in_vol_path}"

    con = duckdb.connect()
    setup_duckdb(con)

    print("==== 裁剪 DIR 文件到统一起始时间（含 2020-03-15） ====")
    clip_with_progress(con, in_dir_path, out_dir_path, DATETIME_COL, START_TS)

    print("\n==== 裁剪 VOL 文件到统一起始时间（含 2020-03-15） ====")
    clip_with_progress(con, in_vol_path, out_vol_path, DATETIME_COL, START_TS)

    con.close()

    print("\n全部完成：")
    print(f"- {out_dir_path}")
    print(f"- {out_vol_path}")
    print("说明：进度基于过滤后行数，吞吐/ETA 为近似估计；若行组下推有效，整体速度接近 I/O 上限。")


if __name__ == "__main__":
    main()
