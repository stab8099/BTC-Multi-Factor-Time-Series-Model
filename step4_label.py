#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step4_label.py  （多 horizon 版，方向 + 波动）

从 1m K 线 CSV 生成 step4_label.parquet 的方向/波动标签，考虑“t+1 执行”：
  direction:  y_dir_hH_sS = ln C_{t+S+H} - ln C_{t+S}
  volatility: y_vol_hH_sS = sqrt(sum_{i=1..H} r^2_{t+S+i}), r_k = ln C_k - ln C_{k-1}

本版默认：
  - 数据源：/Users/liuqinyu/Desktop/crypto/Capstone/Dataset/BTC_USDT_1m.csv
  - 输出：  /Users/liuqinyu/Desktop/crypto/Capstone/step4_label.parquet
  - t+1 执行：skip_dir=1, skip_vol=1
  - H_dir = [5, 15, 30, 60, 120, 240, 480, 720, 1440]   分钟
  - H_vol = [10, 30, 60, 120, 240, 360, 720, 1440]      分钟

要点：
  - 先在 CTE W 中计算所有窗口列，再在外层 WHERE 过滤 NULL（DuckDB 不允许 WHERE 含窗口函数）
  - COPY (... SELECT ...) TO PARQUET：不把整表拉回 Python，内存友好
"""

import os
import argparse
import duckdb

DEFAULT_ROOT = "/Users/liuqinyu/Desktop/crypto/Capstone"
DEFAULT_SRC  = "/Users/liuqinyu/Desktop/crypto/Capstone/Dataset/BTC_USDT_1m.csv"
DEFAULT_OUT  = "step4_label.parquet"

# 常见列名候选（按优先级）
TIME_CANDIDATES  = ["datetime", "timestamp", "open_time", "time", "date", "Start", "start_time"]
PRICE_CANDIDATES = ["close", "Close", "mid", "price", "Price", "c"]


def detect_columns(con: duckdb.DuckDBPyConnection, read_stmt: str):
    """自动检测时间列与价格列；返回 (time_col, price_col)。"""
    cols = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {read_stmt}").fetchall()]
    lower = {c.lower(): c for c in cols}

    # time
    tcol = None
    for cand in TIME_CANDIDATES:
        if cand.lower() in lower:
            tcol = lower[cand.lower()]
            break
    if tcol is None:
        for c in cols:
            if "time" in c.lower() or "date" in c.lower():
                tcol = c
                break
    if tcol is None:
        raise RuntimeError("无法自动识别时间列，请用 --time-col 指定。")

    # price
    pcol = None
    for cand in PRICE_CANDIDATES:
        if cand.lower() in lower:
            pcol = lower[cand.lower()]
            break
    if pcol is None:
        for c in cols:
            lc = c.lower()
            if "close" in lc or "price" in lc or lc in ("c",):
                pcol = c
                break
    if pcol is None:
        raise RuntimeError("无法自动识别价格列，请用 --price-col 指定。")

    return tcol, pcol


def build_dt_expr(tcol: str) -> str:
    """
    把任意时间列转为 DuckDB TIMESTAMP：
    - epoch 毫秒/秒自动判断
    - 字符串则 try_cast
    """
    t = tcol.replace('"', '')
    return (
        "CASE "
        f"WHEN try_cast({t} AS DOUBLE) IS NOT NULL AND try_cast({t} AS DOUBLE) > 100000000000 THEN to_timestamp(try_cast({t} AS DOUBLE)/1000.0) "
        f"WHEN try_cast({t} AS DOUBLE) IS NOT NULL AND try_cast({t} AS DOUBLE) > 1000000000 THEN to_timestamp(try_cast({t} AS DOUBLE)) "
        f"ELSE try_cast({t} AS TIMESTAMP) "
        "END"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT, help="项目根目录")
    ap.add_argument("--src", default=DEFAULT_SRC, help="CSV 路径（默认 BTC_USDT_1m.csv）")
    ap.add_argument("--out", default=DEFAULT_OUT, help="输出文件名（相对 root）")

    # 强制指定列名（可选）
    ap.add_argument("--time-col", default=None, help="时间列名（可选）")
    ap.add_argument("--price-col", default=None, help="价格列名（可选）")

    # —— 关键：t+1 执行 —— 分别为 dir/vol 设置 skip 与 H
    ap.add_argument("--skip-dir", type=int, default=1, help="方向标签的 skip（默认 1 → t+1 执行）")
    ap.add_argument(
        "--h-dir",
        dest="h_dir",
        type=int,
        nargs="+",
        default=[5, 15, 30, 60, 120, 240, 480, 720, 1440],
        help="方向标签 H（单位：分钟，默认 5 15 30 60 120 240 480 720 1440，可多值）",
    )
    ap.add_argument("--skip-vol", type=int, default=1, help="波动标签的 skip（默认 1 → t+1 执行）")
    ap.add_argument(
        "--h-vol",
        dest="h_vol",
        type=int,
        nargs="+",
        default=[10, 30, 60, 120, 240, 360, 720, 1440],
        help="波动标签 H（单位：分钟，默认 10 30 60 120 240 360 720 1440，可多值）",
    )

    ap.add_argument(
        "--keep-null",
        action="store_true",
        help="不丢弃含有任一标签为 NULL 的行（默认丢弃）",
    )
    ap.add_argument("--threads", type=int, default=None, help="DuckDB 线程数（默认自动）")
    args = ap.parse_args()

    root = args.root
    src = args.src if os.path.isabs(args.src) else os.path.join(root, args.src)
    outp = args.out if os.path.isabs(args.out) else os.path.join(root, args.out)
    os.makedirs(os.path.dirname(outp), exist_ok=True)

    assert os.path.isfile(src), f"找不到输入 CSV：{src}"
    assert all(h > 0 for h in args.h_dir), "h_dir 中的 H 必须 > 0"
    assert all(h > 0 for h in args.h_vol), "h_vol 中的 H 必须 > 0"
    assert args.skip_dir >= 0 and args.skip_vol >= 0, "skip 必须 >= 0"

    con = duckdb.connect()
    try:
        if args.threads is not None:
            con.execute(f"PRAGMA threads={max(1, args.threads)}")
        con.execute("PRAGMA enable_object_cache=true")
        if os.path.isdir(root):
            con.execute(f"PRAGMA temp_directory='{root}'")
    except Exception:
        pass

    read_stmt = f"read_csv_auto('{src}')"

    # 自动/手动列识别
    if args.time_col and args.price_col:
        tcol, pcol = args.time_col, args.price_col
    else:
        tcol, pcol = detect_columns(con, read_stmt)

    print("======== step4_build_labels (t+1 execution, multi-H) ========")
    print(f"[INFO] SRC={src}")
    print(f"[INFO] time_col={tcol}  price_col={pcol}")
    print(f"[INFO] DIR: skip={args.skip_dir}  H={args.h_dir}")
    print(f"[INFO] VOL: skip={args.skip_vol}  H={args.h_vol}")

    dt_expr = build_dt_expr(tcol)
    pexpr = f"({pcol})::DOUBLE"

    # 公共中间：dt, px, lnp, r1
    base_sql = f"""
    WITH S AS (
      SELECT
        {dt_expr} AS dt,
        {pexpr}   AS px
      FROM {read_stmt}
      WHERE {tcol} IS NOT NULL AND {pcol} IS NOT NULL
    ),
    L AS (
      SELECT
        dt,
        px,
        ln(px) AS lnp,
        -- 1 分钟对数收益（后续用于波动标签）
        ln(px) - lag(ln(px)) OVER (ORDER BY dt) AS r1
      FROM S
      WHERE px > 0
    )
    """

    # 方向列（多 H，统一用 skip_dir）
    dir_skip = int(args.skip_dir)
    dir_cols, dir_names = [], []
    for H in args.h_dir:
        H = int(H)
        name = f"y_dir_h{H}_s{dir_skip}"
        expr = (
            f"LEAD(lnp, {dir_skip + H}) OVER (ORDER BY dt)"
            f" - LEAD(lnp, {dir_skip}) OVER (ORDER BY dt) AS {name}"
        )
        dir_cols.append(expr)
        dir_names.append(name)

    # 波动列（多 H，统一用 skip_vol）
    vol_skip = int(args.skip_vol)
    vol_cols, vol_names = [], []
    for H in args.h_vol:
        H = int(H)
        name = f"y_vol_h{H}_s{vol_skip}"
        expr = (
            f"sqrt(SUM(r1*r1) OVER (ORDER BY dt "
            f"ROWS BETWEEN {vol_skip + 1} FOLLOWING AND {vol_skip + H} FOLLOWING)) AS {name}"
        )
        vol_cols.append(expr)
        vol_names.append(name)

    select_cols = ",\n        ".join(dir_cols + vol_cols)

    # 过滤条件：外层 WHERE（避免 WHERE 中含窗口函数）
    if args.keep_null:
        outer_where = ""
    else:
        not_null_terms = [f"{c} IS NOT NULL" for c in (dir_names + vol_names)]
        outer_where = "WHERE " + " AND ".join(not_null_terms)

    # 计数 SQL：先构造 W，然后 count(*)
    cnt_sql = (
        base_sql
        + ", W AS (\n"
        + "  SELECT\n"
        + "    dt AS datetime,\n"
        + f"    {select_cols}\n"
        + "  FROM L\n"
        + ")\n"
        + "SELECT COUNT(*) FROM W\n"
        + (f"{outer_where}\n" if outer_where else "")
    )

    # 最终导出 SQL：同样先构造 W，再外层过滤并排序
    final_sql = (
        base_sql
        + ", W AS (\n"
        + "  SELECT\n"
        + "    dt AS datetime,\n"
        + f"    {select_cols}\n"
        + "  FROM L\n"
        + ")\n"
        + "SELECT * FROM W\n"
        + (f"{outer_where}\n" if outer_where else "")
        + "ORDER BY datetime"
    )

    # 预估输出行数（可失败）
    try:
        nrows = con.execute(cnt_sql).fetchone()[0]
        print(f"[INFO] 预计输出行数：{nrows:,}")
    except Exception as e:
        print(f"[WARN] 行数预估失败：{e}")

    # COPY → Parquet（不经 Python 内存）
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    copy_sql = f"COPY ({final_sql}) TO '{outp}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    print(f"[INFO] 开始写出 → {outp}")
    con.execute(copy_sql)
    print(f"[OK] 已写出：{outp}")

    # 读取刚生成的 Parquet，报告行数和列数
    try:
        row_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{outp}')").fetchone()[0]
        cols_info = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{outp}')").fetchall()
        col_cnt = len(cols_info)
        print(f"[INFO] 结果文件维度：{row_cnt:,} 行 × {col_cnt} 列")
    except Exception as e:
        print(f"[WARN] 无法读取输出文件统计维度：{e}")

    con.close()


if __name__ == "__main__":
    main()