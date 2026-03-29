#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step3_data_fix.py  — 低内存版（流式扫描 + 分批写出）
从连续型因子数据中剔除所有“分类型因子”（通过列名模式识别），
生成修复后的数据文件（方向/波动各一份）。

输入：
  - step3_data_continuous_dir.parquet
  - step3_data_continuous_vol.parquet

输出：
  - step3_data_continuous_dir_fixed.parquet
  - step3_data_continuous_vol_fixed.parquet

要点：
  * 不再用 pandas 读整表，改用 pyarrow.dataset.Scanner.to_batches() 流式迭代
  * 仅按列投影（projection），零行运算，内存占用≈单个 batch
  * 实时进度：按已处理行数/总行数显示进度条、吞吐与 ETA
  * 分类型因子通过列名正则匹配（已覆盖你总结的八大类 Breakthrough/Fractals/Sign_Change 等）
"""

import os
import re
import time
from typing import List, Set, Dict

import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds


# =============== 基本路径 ===============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = SCRIPT_DIR

IN_DIR_FILE = "step3_data_continuous_dir.parquet"
IN_VOL_FILE = "step3_data_continuous_vol.parquet"

OUT_DIR_FILE = "step3_data_continuous_dir_fixed.parquet"
OUT_VOL_FILE = "step3_data_continuous_vol_fixed.parquet"

DATETIME_COL = "datetime"

# Dataset 扫描批大小（可适当调大/调小以权衡速度与内存）
BATCH_SIZE = 256_000

# 进度刷新频率（秒）
PROGRESS_REFRESH_SEC = 0.4
# ======================================


def log(msg: str):
    print(msg, flush=True)


def get_parquet_columns(path: str) -> List[str]:
    pf = pq.ParquetFile(path)
    return [f.name for f in pf.schema_arrow]


def compile_category_patterns() -> List[re.Pattern]:
    """
    分类型因子列名的正则模式（覆盖 8 大类；不再读取外部说明文件）。
    注：文件已分为 _dir / _vol 两类，这里无需限制后缀；匹配到的列一概剔除。
    """
    raw = [
        r"^BB_Breakthrough_.*",          # 布林带突破
        r"^KC_Breakthrough_.*",          # 肯特纳突破
        r"^DC_Breakthrough_.*",          # 唐奇安通道突破
        r"^ATR_Breakthrough_.*",         # ATR 动态通道突破
        r"^Choppiness_Breakthrough_.*",  # 震荡指数突破
        r"^Box_Breakthrough_.*",         # 箱体突破
        r"^Fractals_(Up|Down)_.*",       # 分型事件
        r"^Sign_Change_.*",              # 符号变化率
    ]
    return [re.compile(p) for p in raw]


def find_categorical_columns(all_cols: List[str]) -> Set[str]:
    pats = compile_category_patterns()
    keep = []
    drop = set()
    for c in all_cols:
        if c == DATETIME_COL:
            continue
        matched = any(p.match(c) for p in pats)
        if matched:
            drop.add(c)
        else:
            keep.append(c)
    return drop


def human(n):
    if n < 1_000:
        return f"{n}"
    if n < 1_000_000:
        return f"{n/1_000:.1f}k"
    if n < 1_000_000_000:
        return f"{n/1_000_000:.1f}M"
    return f"{n/1_000_000_000:.1f}B"


def selective_copy_columns_streaming(in_path: str, out_path: str,
                                     columns_to_keep: List[str]) -> Dict[str, float]:
    """
    使用 PyArrow Dataset 流式扫描，仅投影 columns_to_keep，并分批写出到 out_path。
    仅列选择，无行过滤，极低内存。
    """
    t0 = time.perf_counter()
    pf = pq.ParquetFile(in_path)
    total_rows = pf.metadata.num_rows

    # 以输入列的原始顺序组织输出（把 datetime 放在它本来的位置）
    input_order = [f.name for f in pf.schema_arrow]
    order_set = set(columns_to_keep)
    ordered_keep = [c for c in input_order if c in order_set]

    # 目标 Schema（按原有字段的类型构造）
    schema = pf.schema_arrow
    fields = [schema.field(c) for c in ordered_keep]
    out_schema = pa.schema(fields)

    # Dataset 扫描器
    dataset = ds.dataset(in_path, format="parquet")
    scanner = ds.Scanner.from_dataset(
        dataset,
        columns=ordered_keep,
        use_threads=True,
        batch_size=BATCH_SIZE,
    )

    # Writer（逐批写）
    writer = pq.ParquetWriter(out_path, out_schema, compression="zstd")

    processed = 0
    last_shown = t0
    for batch in scanner.to_batches():
        writer.write_table(pa.Table.from_batches([batch]))
        processed += batch.num_rows
        now = time.perf_counter()
        # 实时进度
        if now - last_shown >= PROGRESS_REFRESH_SEC:
            pct = (processed / total_rows) * 100.0 if total_rows else 100.0
            rps = processed / max(now - t0, 1e-6)
            remain = ((total_rows - processed) / max(rps, 1e-6)
                     if total_rows else 0.0)
            bar_len = 26
            filled = int(bar_len * pct / 100.0)
            bar = "█" * filled + "·" * (bar_len - filled)
            print(f"\r[WRITE] |{bar}| {pct:5.1f}%  "
                  f"{human(processed)}/{human(total_rows)} rows  "
                  f"{rps:,.0f} rows/s  ETA {remain:5.1f}s",
                  end="", flush=True)
            last_shown = now

    writer.close()
    print()  # 换行

    t1 = time.perf_counter()
    in_sz = os.path.getsize(in_path) / (1024 ** 3)
    out_sz = os.path.getsize(out_path) / (1024 ** 3)
    log(f"[OK] {os.path.basename(out_path)} 写出完成  "
        f"用时 {t1 - t0:.1f}s  大小 {out_sz:.2f} GB（源 {in_sz:.2f} GB）")

    return {
        "rows": total_rows,
        "kept_cols": len(columns_to_keep),
        "in_gb": in_sz,
        "out_gb": out_sz,
        "secs": t1 - t0,
    }


def fix_one_file(in_file: str, out_file: str) -> Dict[str, int]:
    in_path = os.path.join(ROOT, in_file)
    out_path = os.path.join(ROOT, out_file)
    if not os.path.isfile(in_path):
        raise FileNotFoundError(f"缺少输入文件：{in_path}")

    log(f"\n==== 处理 {in_file} ====")
    all_cols = get_parquet_columns(in_path)
    n_all = len(all_cols)
    if DATETIME_COL not in all_cols:
        raise RuntimeError(f"{in_file} 中不含 '{DATETIME_COL}' 列")

    drop_cols = find_categorical_columns(all_cols)
    keep_cols = [c for c in all_cols if c not in drop_cols]

    # 打印列统计
    log(f"[COLS] 总列数：{n_all}  将剔除：{len(drop_cols)}  保留：{len(keep_cols)}")
    if len(drop_cols) > 0:
        s = sorted(list(drop_cols))[:12]
        for i, c in enumerate(s, 1):
            log(f"  - drop[{i:02d}]: {c}")
        if len(drop_cols) > len(s):
            log(f"  ... 其余 {len(drop_cols) - len(s)} 列省略")

    # 流式拷贝（仅投影保留列）
    stats = selective_copy_columns_streaming(in_path, out_path, keep_cols)
    log(f"[DONE] {in_file} → {out_file}  "
        f"行数：{stats['rows']:,}  保留列：{stats['kept_cols']}")

    return {"total": n_all, "removed": len(drop_cols), "kept": len(keep_cols)}


def main():
    log("step3_data_fix.py  —  分类型因子低内存剔除")
    log("========================================")

    # 方向
    dir_res = fix_one_file(IN_DIR_FILE, OUT_DIR_FILE)
    # 波动
    vol_res = fix_one_file(IN_VOL_FILE, OUT_VOL_FILE)

    log("\n============== 汇总 ==============")
    log(f"[DIR] 原始列：{dir_res['total']}  "
        f"移除：{dir_res['removed']}  保留：{dir_res['kept']}")
    log(f"[VOL] 原始列：{vol_res['total']}  "
        f"移除：{vol_res['removed']}  保留：{vol_res['kept']}")
    log("输出文件：")
    log(f"  - {os.path.join(ROOT, OUT_DIR_FILE)}")
    log(f"  - {os.path.join(ROOT, OUT_VOL_FILE)}")


if __name__ == "__main__":
    main()