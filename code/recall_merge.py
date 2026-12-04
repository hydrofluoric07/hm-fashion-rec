"""Stage 1 汇总：合并多路召回候选、保留各路独立分数特征并评估总召回上限。

与传统手动加权不同，本脚本通过 outer join 合并各路召回：
- 保留每路召回的原始得分与排名（缺失填 0 / 大值），作为精排强特征；
- 统计 `n_recall_sources`（被多少路召回同时命中）；
- 针对 train/valid 贴上目标周真实购买标签 `label` (0/1)，并输出总 Recall@K。

输出：
    - user_data/recall/{split}_week_{target_week}/candidates.parquet
"""

import argparse
import json
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, get_recall_dir
from utils import evaluate_recall, get_logger, load_parquet, save_parquet, reduce_mem_usage

RECALL_SOURCES = ["repurchase", "same_product", "popular", "covisit"]


def parse_args():
    parser = argparse.ArgumentParser(description="多路召回合并与评估")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--sources", nargs="+", default=RECALL_SOURCES, help="参与合并的召回源列表")
    parser.add_argument("--logfile", default="recall_merge.log")
    return parser.parse_args()


def main():
    args = parse_args()
    log = get_logger(args.logfile, name="recall_merge")

    meta = json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    target_week = args.week if args.week is not None else meta[f"{args.split}_week"]
    recall_dir = get_recall_dir(args.split, target_week)
    log.info(f"Merge recalls | split={args.split} | target_week={target_week} | sources={args.sources}")

    # 1. 依次读取存在的 recall_{src}.parquet，按 ['cid', 'aid'] outer join
    # 2. 生成命中路数 n_recall_sources 与各路归一化/排名特征
    # 3. 若 split != 'test'，关联目标周交易生成 label (0/1)，并计算总 Recall@K
    # 4. 落盘 candidates.parquet
    repurchase = load_parquet(recall_dir / "recall_repurchase.parquet", logger=log)
    same_product = load_parquet(recall_dir / "recall_same_product.parquet", logger=log)
    popular = load_parquet(recall_dir / "recall_popular.parquet", logger=log)
    covisit = load_parquet(recall_dir / "recall_covisit.parquet", logger=log)
    trans = load_parquet(PROCESSED_DIR / "transactions.parquet", logger=log)
    gt = trans[trans["week"] == target_week] if args.split != "test" else None

    all_ = repurchase.merge(same_product, how="outer", on=["cid", "aid"]) \
        .merge(popular, how="outer", on=["cid", "aid"]) \
        .merge(covisit, how="outer", on=["cid", "aid"])
    log.info(all_.head(10))
    log.info(all_.columns)
    all_["n_recall_sources"] = 0
    all_["rrf_score"] = 0.0
    k0 = 10

    # for col in all_.select_dtypes(include="float").columns: 可能某_rank列没有缺失会导致被跳过
    for col in all_.columns: # 自动找出 articles 表里所有“字符串类型（object）”的列名并逐个遍历
        if col.endswith("_rank"):
            # all_[col] = all_[col].fillna(999).astype(np.int16)
            # all_["n_recall_sources"] += all_[col] != 999 # 未命中的也加分
            # all_["rrf_score"] += 1.0 / (k0 + all_[col])
            hit = all_[col].notna()
            all_["n_recall_sources"] += hit.astype(np.int8)
            all_["rrf_score"] += np.where(hit, 1.0 / (k0 + all_[col]), 0.0)
            all_[col] = all_[col].fillna(999).astype(np.int16)
        elif col.endswith("_score"):
            all_[col] = all_[col].fillna(0.0)
    all_["min_recall_rank"] = all_[["repurchase_rank", "same_prod_rank", "pop_rank", "covisit_rank"]].min(axis=1)

    all_["label"] = 0
    if args.split != "test" and not gt.empty:
        keys = gt[["cid", "aid"]].drop_duplicates()
        mask = pd.MultiIndex.from_frame(all_[["cid", "aid"]]).isin(pd.MultiIndex.from_frame(keys))
        all_["label"] = mask.astype(np.int8)
        evaluate_recall(all_, gt, "rrf_score", logger=log)
    
    all_ = reduce_mem_usage(all_, logger=log)
    save_parquet(all_, recall_dir / "candidates.parquet", logger=log)

if __name__ == "__main__":
    main()

