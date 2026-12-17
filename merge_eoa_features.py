#!/usr/bin/env python3
"""按账户地址合并 EOA 基础属性和结构特征。"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from extract_features import check_output, peak_rss_gib


def merge_features(base_file, new_file, out_file, *, report_file=None, overwrite=False):
    o = check_output(out_file, (base_file, new_file), overwrite)
    r = (check_output(report_file, (base_file, new_file, out_file), overwrite)
         if report_file else None)
    start = time.perf_counter()
    print("📂 正在读取原始特征文件...")
    base = pd.read_csv(base_file, dtype={"Address": str})
    print("📂 正在读取结构特征文件...")
    new = pd.read_csv(new_file, dtype={"addr": str})
    if "Address" not in base or "addr" not in new:
        raise ValueError("Expected Address in the base table and addr in extracted features.")
    if new["addr"].isna().any() or base["Address"].isna().any():
        raise ValueError("Missing address keys; clean the inputs explicitly.")
    if new["addr"].duplicated().any():
        raise ValueError("Extracted features must have one row per sender.")
    columns = [c for c in new if c != "addr"]
    if not columns:
        raise ValueError("No feature columns found.")
    overlap = set(columns).intersection(base.columns)
    if overlap:
        raise ValueError(f"Base already has these feature columns: {sorted(overlap)}")
    new = new.rename(columns={"addr": "Address"})
    matched = base["Address"].isin(new["Address"])
    print("🔄 正在按 Address 合并特征...")
    merged = base.merge(new, on="Address", how="left", sort=False, validate="many_to_one")
    print("⚙️ 正在填充缺失值...")
    merged[columns] = merged[columns].fillna(0.0)
    if len(merged) != len(base):
        raise RuntimeError("Unexpected row-count change during the left join.")
    o.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(o, index=False, mode="w" if overwrite else "x")
    info = {
        "base_file": str(base_file), "extracted_file": str(new_file),
        "base_rows": len(base), "matched_rows": int(matched.sum()),
        "unmatched_rows": int((~matched).sum()), "appended_columns": columns,
        "total_seconds": time.perf_counter() - start,
        "peak_process_rss_gib": peak_rss_gib(),
    }
    if r is not None:
        r.parent.mkdir(parents=True, exist_ok=True)
        with r.open("w" if overwrite else "x", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    print(f"✅ 已生成 {o}，共 {len(merged):,} 个节点，新增 {len(columns)} 个特征维度；"
          f"{info['unmatched_rows']:,} 个未匹配节点已补零")
    return merged, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        merge_features(args.base, args.features, args.output,
                       report_file=args.report, overwrite=args.overwrite)
    except (ValueError, OSError, pd.errors.ParserError) as e:
        parser.exit(2, f"Error: {e}\n")


if __name__ == "__main__":
    main()
