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

from config import PROCESSED_DIR, get_recall_dir
from utils import evaluate_recall, get_logger, load_parquet, save_parquet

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

    # TODO:
    # 1. 依次读取存在的 recall_{src}.parquet，按 ['cid', 'aid'] outer join
    # 2. 生成命中路数 n_recall_sources 与各路归一化/排名特征
    # 3. 若 split != 'test'，关联目标周交易生成 label (0/1)，并计算总 Recall@K
    # 4. 落盘 candidates.parquet
    raise NotImplementedError("TODO: 实现多路召回合并与评估逻辑")


if __name__ == "__main__":
    main()

