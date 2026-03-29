#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step3_factor_classify.py
将 step2_data_{dir,vol}.parquet 的因子按“分类型/连续型”拆分成四个 Parquet：
- step3_data_categorical_dir.parquet
- step3_data_continuous_dir.parquet
- step3_data_categorical_vol.parquet
- step3_data_continuous_vol.parquet

判定：approx_count_distinct(col) <= CAT_MAX_LEVELS → 分类型，否则连续型。
默认 CAT_MAX_LEVELS=64（考虑 step1 对分类因子 OOF 后类别可能膨胀）。

增强点：
- 支持命令行：python step3_factor_classify.py [ROOT] [CAT_MAX_LEVELS]
  ROOT 默认为脚本所在目录；CAT_MAX_LEVELS 默认为 64
- DuckDB 流式读取、一次全表扫描批量统计近似 distinct，进度日志友好，不会爆内存
"""

import os
import sys
import time
from typing import List, Dict, Tuple

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

# ============ 默认配置（可被 CLI 覆盖） ============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = SCRIPT_DIR  # 默认：脚本所在目录
IN_DIR = "step2_data_dir.parquet"
IN_VOL = "step2_data_vol.parquet"

OUT_CAT_DIR = "step3_data_categorical_dir.parquet"
OUT_CON_DIR = "step3_data_continuous_dir.parquet"
OUT_CAT_VOL = "step3_data_categorical_vol.parquet"
OUT_CON_VOL = "step3_data_continuous_vol.parquet"

DATETIME_COL = "datetime"

# 类别上限（≤该值判为分类型）；可用 CLI 第二个参数覆盖
CAT_MAX_LEVELS = 64

# 统计时每批处理的列数（仅影响 SQL 里表达式数）
BATCH_COLS = 64

# DuckDB 并发与缓存（按机器调）
DUCKDB_THREADS = None  # None=自动
TEMP_DIR = ROOT
# ==============================================


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def human_int(n: int) -> str:
    return f"{n:,}"


def human(n):
    if n < 1_000:
        return f"{n}"
    if n < 1_000_000:
        return f"{n/1_000:.1f}k"
    if n < 1_000_000_000:
        return f"{n/1_000_000:.1f}M"
    return f"{n/1_000_000_000:.1f}B"


def setup_duckdb(con: duckdb.DuckDBPyConnection):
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


def parquet_columns(path: str) -> List[str]:
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    cols = [f.name for f in schema]
    if DATETIME_COL not in cols:
        raise RuntimeError(f"{path} 缺少 {DATETIME_COL} 列")
    return [c for c in cols if c != DATETIME_COL]


def approx_distinct_supported(con: duckdb.DuckDBPyConnection) -> bool:
    try:
        con.execute("SELECT approx_count_distinct(1)").fetchone()
        return True
    except Exception:
        return False


def compute_cardinality_map(con: duckdb.DuckDBPyConnection,
                            parquet_path: str,
                            factor_cols: List[str]) -> Dict[str, Tuple[int, int]]:
    """
    返回 {col: (approx_cardinality, nnz)} map。
    - 优先 approx_count_distinct（仅一次扫描）
    - 若不支持则退化为抽样 distinct（上限 2e6 行），以避免 exact distinct 的高成本
    """
    cardmap: Dict[str, Tuple[int, int]] = {}
    if not factor_cols:
        return cardmap

    use_approx = approx_distinct_supported(con)
    total = len(factor_cols)
    print(f"[INFO] 使用 {'approx_count_distinct' if use_approx else 'sample distinct'} 进行基数评估")

    for i in range(0, total, BATCH_COLS):
        batch = factor_cols[i:i + BATCH_COLS]
        if use_approx:
            exprs = []
            for j, c in enumerate(batch):
                alias_card = f"c{j}_card"
                alias_nnz  = f"c{j}_nnz"
                qc = qident(c)
                exprs.append(f"approx_count_distinct({qc}) FILTER (WHERE {qc} IS NOT NULL) AS {alias_card}")
                exprs.append(f"count({qc}) AS {alias_nnz}")
            sql = f"SELECT {', '.join(exprs)} FROM read_parquet('{parquet_path}')"
            tbl = con.execute(sql).fetch_arrow_table()
            row = tbl.to_pydict()
            for j, c in enumerate(batch):
                card = int(row[f"c{j}_card"][0])
                nnz  = int(row[f"c{j}_nnz"][0])
                cardmap[c] = (card, nnz)
        else:
            cnt = con.execute("SELECT count(*) FROM read_parquet(?)", [parquet_path]).fetchone()[0]
            sample_n = min(int(cnt), 2_000_000)
            for j, c in enumerate(batch):
                qc = qident(c)
                nnz = con.execute(f"SELECT count({qc}) FROM read_parquet('{parquet_path}')").fetchone()[0]
                card = con.execute(
                    f"SELECT count(distinct {qc}) FROM read_parquet('{parquet_path}') "
                    f"WHERE {qc} IS NOT NULL LIMIT {sample_n}"
                ).fetchone()[0]
                cardmap[c] = (int(card), int(nnz))

        print(f"[STATS] {os.path.basename(parquet_path)} 列统计进度：{min(i+len(batch), total)}/{total}", flush=True)

    return cardmap


def split_columns_by_cardinality(cardmap: Dict[str, Tuple[int, int]],
                                 cat_max_levels: int) -> Tuple[List[str], List[str]]:
    cats, conts = [], []
    for c, (card, _nnz) in cardmap.items():
        (cats if card <= cat_max_levels else conts).append(c)
    return cats, conts


def copy_columns_with_progress(con: duckdb.DuckDBPyConnection,
                               in_path: str,
                               cols: List[str],
                               out_path: str):
    """
    以流式方式复制指定列到 out_path（zstd），并显示进度。
    列表会自动在前部加上 datetime 列；若 cols 为空，仍写出仅含 datetime 的表结构。
    """
    sel_cols = [qident(DATETIME_COL)] + [qident(c) for c in cols]
    select_sql = f"SELECT {', '.join(sel_cols)} FROM read_parquet('{in_path}')"

    total_rows = con.execute(f"SELECT count(*) FROM read_parquet('{in_path}')").fetchone()[0]
    print(f"[COUNT] {os.path.basename(in_path)} 复制列数：{1+len(cols)}  总行数：{human(total_rows)}")

    con.execute(select_sql)
    item = con.fetch_record_batch()

    writer = None
    processed = 0
    t0 = time.perf_counter()
    last_print = t0

    def ensure_writer_from_batch(batch: pa.RecordBatch):
        nonlocal writer
        if writer is None:
            tbl = pa.Table.from_batches([batch])
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        return pa.Table.from_batches([batch])

    def progress_tick():
        nonlocal last_print, processed
        now = time.perf_counter()
        if now - last_print >= 0.5:
            pct = processed / total_rows * 100.0 if total_rows else 100.0
            elapsed = now - t0
            rps = processed / max(elapsed, 1e-6)
            remain = (total_rows - processed) / max(rps, 1e-6) if total_rows else 0.0
            bar_len = 24
            filled = int(bar_len * pct / 100.0)
            bar = "█" * filled + "·" * (bar_len - filled)
            print(f"\r[WRITE] |{bar}| {pct:5.1f}%  {human(processed)}/{human(total_rows)} rows  "
                  f"{rps:,.0f} rows/s  ETA {remain:5.1f}s", end="", flush=True)
            last_print = now

    if isinstance(item, pa.RecordBatchReader):
        try:
            first = item.read_next_batch()
        except StopIteration:
            first = None
        if first is not None and first.num_rows > 0:
            tbl = ensure_writer_from_batch(first)
            writer.write_table(tbl)
            processed += first.num_rows
            progress_tick()
        for b in item:
            tbl = pa.Table.from_batches([b]) if not isinstance(b, pa.RecordBatch) else pa.Table.from_batches([b])
            writer.write_table(tbl)
            processed += b.num_rows
            progress_tick()
    elif isinstance(item, pa.RecordBatch):
        tbl = ensure_writer_from_batch(item)
        writer.write_table(tbl)
        processed += item.num_rows
        progress_tick()
    else:
        tbl = con.fetch_arrow_table()
        if tbl.num_rows > 0:
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
            for bb in tbl.to_batches():
                writer.write_table(pa.Table.from_batches([bb]))
                processed += bb.num_rows
                progress_tick()

    if writer is not None:
        writer.close()
    print()
    sz_gb = os.path.getsize(out_path) / (1024**3)
    print(f"[OK] 写出 {out_path}  大小 ~{sz_gb:.2f} GB")


def classify_and_write_for_file(con: duckdb.DuckDBPyConnection,
                                in_path: str,
                                out_cat_path: str,
                                out_con_path: str,
                                cat_max_levels: int):
    print(f"\n==== 处理 {os.path.basename(in_path)} → 分类 + 拆分写出 ====")
    assert os.path.isfile(in_path), f"缺少输入：{in_path}"
    factor_cols = parquet_columns(in_path)
    print(f"[INFO] 因子列数：{len(factor_cols)}  阈值：≤{cat_max_levels}")

    t0 = time.perf_counter()
    cardmap = compute_cardinality_map(con, in_path, factor_cols)
    t1 = time.perf_counter()
    print(f"[INFO] 基数统计完成（{t1 - t0:.1f}s）")

    cats, conts = split_columns_by_cardinality(cardmap, cat_max_levels)
    print(f"[SPLIT] 分类型：{len(cats)}  连续型：{len(conts)}")

    copy_columns_with_progress(con, in_path, cats, out_cat_path)
    copy_columns_with_progress(con, in_path, conts, out_con_path)


def main():
    # ---- CLI 覆盖 ----
    global ROOT, CAT_MAX_LEVELS, TEMP_DIR
    if len(sys.argv) >= 2 and sys.argv[1].strip():
        ROOT = sys.argv[1]
    if len(sys.argv) >= 3 and sys.argv[2].strip():
        try:
            CAT_MAX_LEVELS = int(sys.argv[2])
        except Exception:
            pass
    TEMP_DIR = ROOT  # 临时目录默认跟 ROOT 保持一致

    print("======== step3_factor_classify ========")
    print(f"[INFO] ROOT = {ROOT}")
    print(f"[INFO] CAT_MAX_LEVELS = {CAT_MAX_LEVELS}")

    in_dir_path = os.path.join(ROOT, IN_DIR)
    in_vol_path = os.path.join(ROOT, IN_VOL)
    out_cat_dir = os.path.join(ROOT, OUT_CAT_DIR)
    out_con_dir = os.path.join(ROOT, OUT_CON_DIR)
    out_cat_vol = os.path.join(ROOT, OUT_CAT_VOL)
    out_con_vol = os.path.join(ROOT, OUT_CON_VOL)

    for p in [in_dir_path, in_vol_path]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"缺少输入文件：{p}")

    con = duckdb.connect()
    setup_duckdb(con)

    classify_and_write_for_file(con, in_dir_path, out_cat_dir, out_con_dir, CAT_MAX_LEVELS)
    classify_and_write_for_file(con, in_vol_path, out_cat_vol, out_con_vol, CAT_MAX_LEVELS)

    con.close()

    print("\n全部完成：")
    print(f"- {out_cat_dir}")
    print(f"- {out_con_dir}")
    print(f"- {out_cat_vol}")
    print(f"- {out_con_vol}")


if __name__ == "__main__":
    main()