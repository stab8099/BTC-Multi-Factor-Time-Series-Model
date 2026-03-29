#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step1_data_preprocess.py
高效横向拼接（两阶段）：
A) 预转换：将 10 个 CSV（仅保留 datetime + _dir/_vol 列）一次性转为 Parquet（按 datetime 排序，zstd 压缩）
B) 横向拼接：在 Parquet 上按 datetime 做窗口化多表 JOIN，分别写出：
   - step1_data_dir.parquet（所有 _dir 列 + 单个 datetime）
   - step1_data_vol.parquet（所有 _vol 列 + 单个 datetime）
带实时进度、内存限制、外部溢写。
"""

import os
import sys
import csv
import time
from datetime import datetime, timedelta
from typing import List, Dict, Tuple

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

# ------------------- 配置 -------------------
ROOT_DIR_DEFAULT = "/Users/liuqinyu/Desktop/crypto/Capstone"
INPUT_TEMPLATE   = "step1_factors_part{idx}.csv"    # 1..10

# 预转换输出目录（临时/缓存）
STAGE_DIR        = "stage_pq"                       # 会在 ROOT 下创建
STAGE_RG_ROWS    = 1_000_000                        # Row Group 目标行数（按行，不是字节）

# 最终输出
OUT_DIR_PARQUET  = "step1_data_dir.parquet"
OUT_VOL_PARQUET  = "step1_data_vol.parquet"
DT_COL           = "datetime"

# 时间窗口（分钟频率建议 30 天；内存富裕可调大为 60/90 天以减少窗口次数）
WINDOW_DAYS      = 30

# Parquet 压缩
PARQUET_COMPRESSION = "zstd"

# DuckDB 资源调优
DUCKDB_THREADS   = 6          # 合理线程（过大提升不明显，反增峰值内存）
MEMORY_LIMIT_GB  = 6          # 内存上限（按你机器调）
TEMP_DIR         = ROOT_DIR_DEFAULT
# -------------------------------------------


def log(msg: str):
    print(msg, flush=True)


def list_existing_parts(root: str) -> List[str]:
    parts = []
    for i in range(1, 10 + 1):
        p = os.path.join(root, INPUT_TEMPLATE.format(idx=i))
        if os.path.isfile(p):
            parts.append(p)
        else:
            log(f"[WARN] 缺失：{p}（跳过）")
    return parts


def read_header(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        header = next(r, None)
    return header or []


def classify_columns(cols: List[str]) -> Tuple[List[str], List[str]]:
    dir_cols, vol_cols = [], []
    for c in cols:
        if c == DT_COL:
            continue
        if c.endswith("_dir"):
            dir_cols.append(c)
        elif c.endswith("_vol"):
            vol_cols.append(c)
    return dir_cols, vol_cols


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def setup_duckdb(con: duckdb.DuckDBPyConnection):
    try:
        con.execute(f"PRAGMA threads={int(DUCKDB_THREADS)}")
    except Exception:
        pass
    try:
        con.execute(f"PRAGMA memory_limit='{int(MEMORY_LIMIT_GB)}GB'")
    except Exception:
        pass
    try:
        con.execute("PRAGMA preserve_insertion_order=false")
    except Exception:
        pass
    try:
        con.execute("PRAGMA enable_object_cache=true")
    except Exception:
        pass
    try:
        if TEMP_DIR and os.path.isdir(TEMP_DIR):
            # 路径加引号，防止空格
            con.execute(f"PRAGMA temp_directory='{TEMP_DIR}'")
    except Exception:
        pass


def copy_parquet_with_rg(con: duckdb.DuckDBPyConnection, select_sql: str, out_path: str, compression: str, row_group_rows: int):
    """
    执行 COPY 到 Parquet，优先使用 ROW_GROUP_SIZE 行数参数；
    如版本不支持该选项，则回退到不带 ROW_GROUP_SIZE 的 COPY。
    """
    # 新式：空格分隔参数；ROW_GROUP_SIZE 按“行数”
    sql_with_rg = f"""
        COPY (
            {select_sql}
        )
        TO '{out_path}'
        (FORMAT PARQUET, COMPRESSION '{compression}', ROW_GROUP_SIZE {row_group_rows});
    """
    try:
        return con.execute(sql_with_rg)
    except duckdb.Error:
        # 回退
        sql_fallback = f"""
            COPY (
                {select_sql}
            )
            TO '{out_path}'
            (FORMAT PARQUET, COMPRESSION '{compression}');
        """
        return con.execute(sql_fallback)


def stage_build(con: duckdb.DuckDBPyConnection, root: str, parts: List[str]) -> Tuple[str, Dict[str, Dict[str, List[str]]]]:
    """
    A 阶段：把每个 CSV → Parquet（仅 datetime + _dir/_vol；排序；大行组）。
    返回：stage 目录绝对路径，和列元信息(meta)。
    """
    stage_dir = os.path.join(root, STAGE_DIR)
    os.makedirs(stage_dir, exist_ok=True)

    meta: Dict[str, Dict[str, List[str]]] = {}

    for idx, path in enumerate(parts, start=1):
        header = read_header(path)
        if DT_COL not in header:
            raise RuntimeError(f"{os.path.basename(path)} 缺少 {DT_COL} 列")

        dir_cols, vol_cols = classify_columns(header)
        select_cols = ", ".join(
            [f"try_cast({qident(DT_COL)} AS TIMESTAMP) AS {qident(DT_COL)}"]
            + [qident(c) for c in (dir_cols + vol_cols)]
        )

        out_pq = os.path.join(stage_dir, f"part{idx}.parquet")

        log(f"[STAGE] CSV→Parquet: part{idx}  dir:{len(dir_cols)} vol:{len(vol_cols)}")
        t0 = time.perf_counter()
        # 只解析一次 CSV，并在 SELECT 中 ORDER BY datetime，让输出按时间有序
        select_sql = f"SELECT {select_cols} FROM read_csv_auto('{path}') ORDER BY {qident(DT_COL)}"
        copy_parquet_with_rg(con, select_sql, out_pq, PARQUET_COMPRESSION, STAGE_RG_ROWS)
        t = time.perf_counter() - t0
        try:
            sz = os.path.getsize(out_pq) / (1024**3)
            log(f"[OK] 生成 {out_pq}  ~{sz:.2f} GB  用时 {t:.1f}s")
        except Exception:
            log(f"[OK] 生成 {out_pq}  用时 {t:.1f}s")

        meta[f"p{idx}"] = {"path": out_pq, "dir": dir_cols, "vol": vol_cols}

    return stage_dir, meta


def build_views_from_stage(con: duckdb.DuckDBPyConnection, meta: Dict[str, Dict[str, List[str]]]) -> str:
    """
    给每个 stage Parquet 建 VIEW：w1...w10（列已是 datetime+目标因子；datetime=TIMESTAMP；已排序）
    返回基表视图名（第一个）
    """
    base_view = None
    for key, info in meta.items():
        idx = int(key[1:])
        view = f"w{idx}"
        con.execute(f"CREATE OR REPLACE VIEW {view} AS SELECT * FROM read_parquet('{info['path']}')")
        if base_view is None:
            base_view = view
    return base_view


def build_join_from(base_view: str, views: List[str]) -> str:
    sql = f"FROM {base_view}\n"
    for v in views:
        if v == base_view:
            continue
        sql += f"LEFT JOIN {v} USING({qident(DT_COL)})\n"
    return sql


def dedup_select_list(meta: Dict[str, Dict[str, List[str]]], views: List[str], target: str) -> List[str]:
    """
    构造 SELECT 列清单（仅一个 datetime；重名列加 __p{idx}）
    """
    select_cols = [qident(DT_COL)]
    seen = {DT_COL}

    for v in views:
        idx = int(v[1:])
        info = meta[f"p{idx}"]
        for c in info[target]:
            out_name = c if c not in seen else f"{c}__p{idx}"
            select_cols.append(f"{v}.{qident(c)} AS {qident(out_name)}")
            seen.add(out_name)
    return select_cols


def min_max_dt(con: duckdb.DuckDBPyConnection, views: List[str]) -> Tuple[datetime, datetime]:
    union_sql = " UNION ALL ".join([f"SELECT {qident(DT_COL)} AS dt FROM {v}" for v in views])
    row = con.execute(f"SELECT min(dt), max(dt) FROM ({union_sql})").fetchone()
    return row[0], row[1]


def count_rows_base(con: duckdb.DuckDBPyConnection, base_view: str, dt_begin: datetime, dt_end: datetime) -> int:
    row = con.execute(f"""
        SELECT count(*) FROM {base_view}
        WHERE {qident(DT_COL)} >= ? AND {qident(DT_COL)} < ?""",
        [dt_begin, dt_end]).fetchone()
    return int(row[0])


def ensure_writer(con: duckdb.DuckDBPyConnection, join_from_sql: str, select_cols: List[str], out_path: str):
    # 用 LIMIT 0 拿 schema
    select_sql = "SELECT " + ",\n       ".join(select_cols) + "\n" + join_from_sql + "\nWHERE 1=0"
    tbl = con.execute(select_sql).fetch_arrow_table()
    return pq.ParquetWriter(out_path, tbl.schema, compression=PARQUET_COMPRESSION)


def write_window(con: duckdb.DuckDBPyConnection,
                 join_from_sql: str,
                 select_cols: List[str],
                 writer: pq.ParquetWriter,
                 window_begin: datetime,
                 window_end: datetime,
                 total_rows: int,
                 progress_state: dict):
    where_sql = f"WHERE {qident(DT_COL)} >= ? AND {qident(DT_COL)} < ?"
    select_sql = "SELECT " + ",\n       ".join(select_cols) + "\n" + join_from_sql + where_sql
    con.execute(select_sql, [window_begin, window_end])
    item = con.fetch_record_batch()

    def write_batches(batches):
        for b in batches:
            if isinstance(b, pa.RecordBatch):
                writer.write_table(pa.Table.from_batches([b]))
                progress_state["processed"] += b.num_rows
            else:
                tbl = pa.Table.from_batches([b])
                for bb in tbl.to_batches():
                    writer.write_table(pa.Table.from_batches([bb]))
                    progress_state["processed"] += bb.num_rows

            now = time.perf_counter()
            if now - progress_state["last_print"] >= 0.5:
                pct = (progress_state["processed"] / max(total_rows, 1)) * 100.0
                elapsed = now - progress_state["t0"]
                rps = progress_state["processed"] / max(elapsed, 1e-6)
                remain = (total_rows - progress_state["processed"]) / max(rps, 1e-6) if total_rows else 0.0
                bar_len, filled = 24, int(24 * pct / 100.0)
                bar = "█" * filled + "·" * (bar_len - filled)
                print(f"\r[WRITE] |{bar}| {pct:5.1f}%  "
                      f"{progress_state['processed']:,}/{total_rows:,} rows  "
                      f"{rps:,.0f} rows/s  ETA {remain:5.1f}s", end="", flush=True)
                progress_state["last_print"] = now

    if isinstance(item, pa.RecordBatchReader):
        try:
            first = item.read_next_batch()
        except StopIteration:
            first = None
        if first is not None and first.num_rows > 0:
            write_batches([first])
        write_batches(item)
    elif isinstance(item, pa.RecordBatch):
        write_batches([item])
    else:
        tbl = con.fetch_arrow_table()
        for bb in tbl.to_batches():
            writer.write_table(pa.Table.from_batches([bb]))
            progress_state["processed"] += bb.num_rows


def process_target(con: duckdb.DuckDBPyConnection,
                   title: str,
                   meta: Dict[str, Dict[str, List[str]]],
                   views: List[str],
                   base_view: str,
                   out_path: str,
                   target: str,
                   dt_begin: datetime,
                   dt_end: datetime):
    select_cols = dedup_select_list(meta, views, target=target)
    join_from_sql = build_join_from(base_view, views)
    total_rows = count_rows_base(con, base_view, dt_begin, dt_end)
    log(f"[COUNT] {title}: 过滤后总行数 ≈ {total_rows:,}")

    writer = ensure_writer(con, join_from_sql, select_cols, out_path)

    progress = {"processed": 0, "t0": time.perf_counter(), "last_print": time.perf_counter()}

    win = timedelta(days=WINDOW_DAYS)
    cur = dt_begin
    while cur < dt_end:
        nxt = min(cur + win, dt_end)
        write_window(con, join_from_sql, select_cols, writer, cur, nxt, total_rows, progress)
        cur = nxt

    writer.close()
    print()
    try:
        sz_gb = os.path.getsize(out_path) / (1024**3)
        log(f"[OK] 写出 {title}: {out_path}  ~{sz_gb:.2f} GB")
    except Exception:
        log(f"[OK] 写出 {title}: {out_path}")


def main(root_dir: str):
    log("======== step1_data_preprocess (2-stage fast horizontal join) ========")
    log(f"[INFO] 根目录：{root_dir}")

    parts = list_existing_parts(root_dir)
    if not parts:
        log("[ERROR] 未找到任何 part 文件。"); sys.exit(1)

    con = duckdb.connect()
    setup_duckdb(con)

    # ---- A) 预转换 CSV → Parquet（一次） ----
    stage_dir, meta = stage_build(con, root_dir, parts)

    # ---- B) 基于 Parquet 进行横向拼接（窗口化）----
    base_view = build_views_from_stage(con, meta)
    views = [f"w{i}" for i in range(1, len(meta) + 1)]

    dt_min, dt_max = min_max_dt(con, views)
    if dt_min is None or dt_max is None:
        raise RuntimeError("无法识别全局时间范围")

    log(f"[INFO] 全局时间范围：{dt_min}  ~  {dt_max}")

    out_dir_path = os.path.join(root_dir, OUT_DIR_PARQUET)
    out_vol_path = os.path.join(root_dir, OUT_VOL_PARQUET)

    log("[INFO] 开始写出方向因子（_dir） ...")
    process_target(con, "方向因子", meta, views, base_view, out_dir_path, "dir", dt_min, dt_max)

    log("[INFO] 开始写出波动因子（_vol） ...")
    process_target(con, "波动因子", meta, views, base_view, out_vol_path, "vol", dt_min, dt_max)

    con.close()
    log("======== 完成 ========")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else ROOT_DIR_DEFAULT
    main(root)
