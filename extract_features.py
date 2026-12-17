#!/usr/bin/env python3
"""以太坊 EOA 转账网络的结构特征提取。"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = ":START_ID"
DESTINATION = ":END_ID"
ROW_FEATURES = (
    "out_deg", "num_unique_recv", "recv_entropy", "avg_amount",
    "std_amount", "gini_recv_amount", "max_recv_share",
)
STAR_FEATURES = ("star_k", "starness")
FEATURE_SETS = {
    "all": ROW_FEATURES + STAR_FEATURES,
    "entropy": ("recv_entropy",),
    "star": ("starness",),
    "both": ("recv_entropy", "starness"),
}
DATASETS = {"Ponzi": "Ponzi_unbalance", "Phish": "Phish_unbalance"}
FREQUENCIES = ("edge_rows", "transaction_count")
EPS = 1e-12


# ========== 工具函数 ==========
def entropy(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def gini(array):
    arr = np.asarray(array, dtype=float).flatten()
    if arr.size == 0 or np.all(arr == 0):
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    return float(2.0 * np.sum(np.arange(1, n + 1) * arr) /
                 (n * np.cumsum(arr)[-1]) - (n + 1) / n)


def check_output(path, inputs=(), overwrite=False):
    path = Path(path)
    if any(path.resolve() == Path(p).resolve() for p in inputs):
        raise ValueError(f"Output must differ from each input: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Choose another path or use --overwrite.")
    return path


def read_edges(path, feature_set, frequency):
    if feature_set not in FEATURE_SETS or frequency not in FREQUENCIES:
        raise ValueError("Unknown feature set or entropy frequency mode.")
    header = pd.read_csv(path, nrows=0).columns
    required = [SOURCE, DESTINATION]
    uses_entropy = feature_set in ("all", "entropy", "both")
    if frequency == "transaction_count" and uses_entropy:
        required.append("count")
    if feature_set == "all" and "sum" in header:
        required.append("sum")
    missing = set(required) - set(header)
    if missing:
        raise ValueError(f"Transfer table is missing columns: {sorted(missing)}")
    data = pd.read_csv(path, usecols=required, dtype={SOURCE: str, DESTINATION: str})
    if data[[SOURCE, DESTINATION]].isna().any().any():
        raise ValueError("Missing sender/recipient IDs. Clean the input explicitly.")
    if "count" in data:
        numeric = pd.to_numeric(data["count"], errors="raise")
        values = numeric.to_numpy(dtype=float)
        if not (np.isfinite(values).all() and (values > 0).all()
                and (values == np.floor(values)).all()):
            raise ValueError("The count column must contain finite positive integers.")
        data["count"] = numeric
    if "sum" in data:
        numeric = pd.to_numeric(data["sum"], errors="raise")
        values = numeric.to_numpy(dtype=float)
        if not (np.isfinite(values).all() and (values >= 0).all()):
            raise ValueError("The sum column must contain finite nonnegative amounts.")
        data["sum"] = numeric
    return data


# ========== 接收频次特征 ==========
def compute_receiver_features(edges, feature_set="all", frequency="edge_rows"):
    """按发送者计算接收频次熵及交易记录统计特征。"""
    columns = ROW_FEATURES if feature_set == "all" else ("recv_entropy",)
    output = []
    has_amount = "sum" in edges
    for sender, group in edges.groupby(SOURCE, sort=True):
        counts = group[DESTINATION].value_counts().values
        weights = (group.groupby(DESTINATION)["count"].sum().values
                   if frequency == "transaction_count" else counts)
        row = {"addr": sender, "recv_entropy": entropy(weights)}
        if feature_set == "all":
            if has_amount:
                by_recipient = group.groupby(DESTINATION)["sum"].sum().values
                vals = group["sum"].values
                mean = np.mean(vals)
                std = np.std(vals)  # 总体标准差
                g = gini(by_recipient)
                largest = by_recipient.max() / (by_recipient.sum() + EPS)
            else:
                mean = std = g = 0.0
                largest = counts.max() / (counts.sum() + EPS)
            row.update(out_deg=len(group),
                       num_unique_recv=counts.size,
                       avg_amount=mean, std_amount=std,
                       gini_recv_amount=g, max_recv_share=largest)
        output.append(row)
    return pd.DataFrame(output, columns=["addr", *columns]).set_index("addr")


# ========== 星形得分 ==========
def compute_star_score(edges, feature_set="all"):
    """依据不同接收者之间的有向连接计算星形得分，保留自环。"""
    neighbors = edges.groupby(SOURCE, sort=True)[DESTINATION].agg(set).to_dict()
    columns = STAR_FEATURES if feature_set == "all" else ("starness",)
    output = []
    for sender, receivers in neighbors.items():
        k = len(receivers)
        if k <= 1:
            score = 1.0
        else:
            internal = sum(len(neighbors[u].intersection(receivers))
                           for u in receivers if u in neighbors)
            score = 1.0 - internal / (k * (k - 1) + EPS)
        output.append({"addr": sender, "star_k": k, "starness": score})
    return pd.DataFrame(output, columns=["addr", *columns]).set_index("addr")


def peak_rss_gib():
    """获取进程峰值常驻内存，单位 GiB。"""
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        system = platform.system()
        if system == "Linux":
            return value / 1024**2
        if system == "Darwin":
            return value / 1024**3
    except ImportError:
        pass
    return None


# ========== 主函数 ==========
def extract_features(edge_file, out_file, *, feature_set="all",
                     frequency="edge_rows", report_file=None, overwrite=False):
    """提取指定结构特征，并保存计算时间和内存统计。"""
    if feature_set not in FEATURE_SETS or frequency not in FREQUENCIES:
        raise ValueError("Unknown feature set or entropy frequency mode.")
    o = check_output(out_file, (edge_file,), overwrite)
    r = (check_output(report_file, (edge_file, out_file), overwrite)
         if report_file else None)
    start = time.perf_counter()
    edges = read_edges(edge_file, feature_set, frequency)
    times = {"read_seconds": time.perf_counter() - start}
    print(f"📂 正在读取边文件: {edge_file}，共 {len(edges):,} 条记录", flush=True)

    a = b = None
    times["receiver_seconds"] = times["star_seconds"] = 0.0
    if feature_set in ("all", "entropy", "both"):
        tic = time.perf_counter()
        a = compute_receiver_features(edges, feature_set, frequency)
        times["receiver_seconds"] = time.perf_counter() - tic
        print("✅ 接收频次特征计算完成", flush=True)
    if feature_set in ("all", "star", "both"):
        tic = time.perf_counter()
        b = compute_star_score(edges, feature_set)
        times["star_seconds"] = time.perf_counter() - tic
        print("✅ 星形得分计算完成", flush=True)

    tic = time.perf_counter()
    if a is not None and b is not None:
        features = a.join(b, how="outer").fillna(0.0)
    else:
        features = a if a is not None else b
    features = features.loc[:, list(FEATURE_SETS[feature_set])]
    o.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(o, mode="w" if overwrite else "x")
    times["join_write_seconds"] = time.perf_counter() - tic
    times["total_seconds"] = time.perf_counter() - start

    info = {
        "input_file": str(edge_file), "input_bytes": Path(edge_file).stat().st_size,
        "edge_record_count": len(edges), "extracted_senders": len(features),
        "feature_set": feature_set, "entropy_frequency": frequency,
        "feature_columns": list(features.columns), "timing": times,
        "peak_process_rss_gib": peak_rss_gib(),
        "platform": platform.system(), "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    if r is not None:
        r.parent.mkdir(parents=True, exist_ok=True)
        with r.open("w" if overwrite else "x", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    print(f"✅ 特征已保存到 {o}，共 {len(features):,} 个节点，{len(features.columns)} 个特征维度")
    return features, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", choices=DATASETS,
                        help="Use the corresponding benchmark's EOA transfer table.")
    source.add_argument("--edge-file", type=Path, help="Path to a directed EOA transfer CSV.")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="all")
    parser.add_argument("--entropy-frequency", choices=FREQUENCIES, default="edge_rows")
    parser.add_argument("--report", type=Path, help="Optional time and process-memory JSON.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    edge = args.edge_file or (
        args.dataset_root / DATASETS[args.dataset] / "edge" / "trans_eoa_eoa.csv")
    try:
        extract_features(edge, args.output, feature_set=args.feature_set,
                         frequency=args.entropy_frequency,
                         report_file=args.report, overwrite=args.overwrite)
    except (ValueError, OSError, pd.errors.ParserError) as e:
        parser.exit(2, f"Error: {e}\n")


if __name__ == "__main__":
    main()
