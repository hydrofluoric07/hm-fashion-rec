"""公共工具函数：日志、内存压缩、Parquet 读写、MAP@12 与 Recall@K 评估。"""

import logging
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from config import LOG_DIR, ensure_dirs


def get_logger(logfile: str = "run.log", name: str = "hm_rec") -> logging.Logger:
    """初始化同时输出到终端与文件的 Logger。"""
    ensure_dirs()
    logger = logging.getLogger(f"{name}_{logfile}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

        fh = logging.FileHandler(LOG_DIR / logfile, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True, logger=None) -> pd.DataFrame:
    """
    按数值范围向下压缩整型与浮点列，显著降低内存占用。
    尽量在“特征算完、准备落盘或喂给模型前”的最后一步再压缩
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if pd.api.types.is_integer_dtype(col_type):
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                df[col] = df[col].astype(np.int8)
            elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                df[col] = df[col].astype(np.int16)
            elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
        elif pd.api.types.is_float_dtype(col_type):
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= np.finfo(np.float32).min and c_max <= np.finfo(np.float32).max:
                df[col] = df[col].astype(np.float32)

    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    if verbose:
        msg = f"Memory reduced: {start_mem:.2f} MB -> {end_mem:.2f} MB ({100 * (start_mem - end_mem) / max(start_mem, 1e-6):.1f}%)"
        if logger:
            logger.info(msg)
        else:
            print(msg)
    return df


def apk(actual: Sequence[int], predicted: Sequence[int], k: int = 12) -> float:
    """计算单个用户的 Average Precision @ K（对齐 Kaggle H&M 官方指标）。

    注意：
    - actual 为该用户在目标周实际购买的商品集合/去重列表；
    - predicted 按预测相关性从高到低排序，重复商品不会重复计分。
    """
    if not actual:
        return 0.0

    if len(predicted) > k:
        predicted = predicted[:k]

    actual_set = set(actual)
    seen = set()
    score = 0.0
    num_hits = 0.0

    for i, p in enumerate(predicted):
        if p in actual_set and p not in seen:
            seen.add(p)
            num_hits += 1.0
            score += num_hits / (i + 1.0)

    return score / min(len(actual_set), k)


def mapk(
    actual_dict: Dict[int, Sequence[int]],
    predicted_dict: Dict[int, Sequence[int]],
    k: int = 12,
) -> float:
    """计算验证集所有真实有购买行为用户的 MAP@K。"""
    if not actual_dict:
        return 0.0
    scores = [
        apk(actual_items, predicted_dict.get(cid, ()), k=k)
        for cid, actual_items in actual_dict.items()
    ]
    return float(np.mean(scores))


def build_ground_truth(gt_df: pd.DataFrame) -> Dict[int, List[int]]:
    """将目标周交易表转换为 {cid: [unique_aid, ...]} 字典。"""
    return (
        gt_df.drop_duplicates(["cid", "aid"])
        .groupby("cid")["aid"]
        .apply(list)
        .to_dict()
    )


def evaluate_recall(
    cand_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    score_col: str,
    k_list: Iterable[int] = (12, 30, 50, 100),
    logger=None,
) -> Dict[str, float]:
    """评估单路或多路召回结果在目标周上的 Recall@K、HitRate@K 和 MAP@12。

    Args:
        cand_df: 包含 ['cid', 'aid', score_col] 的候选表。
        gt_df: 目标周真实交易表，包含 ['cid', 'aid']。
        score_col: 用于按用户内降序排列候选的分数列。
        k_list: 需要评估的截断 K 值列表。
    """
    gt_unique = gt_df[["cid", "aid"]].drop_duplicates()
    gt_users = set(gt_unique["cid"].unique())
    total_gt_pairs = len(gt_unique)
    total_gt_users = len(gt_users)

    if total_gt_pairs == 0:
        return {}

    # 仅保留目标周有真实购买的用户来加速评测
    sub = cand_df[cand_df["cid"].isin(gt_users)].copy()
    sub.sort_values(["cid", score_col], ascending=[True, False], inplace=True)
    sub["rank"] = sub.groupby("cid").cumcount() + 1

    gt_dict = build_ground_truth(gt_unique)
    top12 = sub[sub["rank"] <= 12]
    pred_dict = top12.groupby("cid")["aid"].apply(list).to_dict()

    metrics: Dict[str, float] = {
        "avg_cand_per_user": float(len(cand_df) / max(cand_df["cid"].nunique(), 1)),
        "map@12": mapk(gt_dict, pred_dict, k=12),
    }

    merged = sub[["cid", "aid", "rank"]].merge(
        gt_unique.assign(_hit=1), on=["cid", "aid"], how="inner"
    )
    for k in k_list:
        hit_k = merged[merged["rank"] <= k]
        recall_k = len(hit_k) / total_gt_pairs
        hit_rate_k = hit_k["cid"].nunique() / total_gt_users
        metrics[f"recall@{k}"] = float(recall_k)
        metrics[f"hitrate@{k}"] = float(hit_rate_k)

    if logger:
        summary = " | ".join(
            f"{m}: {v:.5f}" if m != "avg_cand_per_user" else f"{m}: {v:.1f}"
            for m, v in metrics.items()
        )
        logger.info(f"[Eval] {summary}")
    return metrics


def save_parquet(df: pd.DataFrame, path: Path, logger=None) -> None:
    """统一以 snappy 压缩落盘 parquet。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression="snappy")
    if logger:
        size_mb = path.stat().st_size / 1024**2
        logger.info(f"Saved {path} | shape={df.shape} | size={size_mb:.2f} MB")


def load_parquet(path: Path, columns: List[str] = None, logger=None) -> pd.DataFrame:
    """读取 parquet 文件。"""
    df = pd.read_parquet(path, columns=columns)
    if logger:
        logger.info(f"Loaded {path} | shape={df.shape}")
    return df

