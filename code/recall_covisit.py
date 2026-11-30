"""召回 4：近期同篮共现 / ItemCF 召回（Co-visitation Recall）。

输入：
    - user_data/processed/transactions.parquet
逻辑（待实现）：
    - 仅选取最近 4~8 周的历史交易（过滤已下架/过季商品，同时大幅降低计算量）。
    - 基于同用户同日（或邻近天）共同购买关系构建商品共现相似度矩阵（IUF 加权 / 余弦相似度）。
    - 用用户最近购买的若干商品触发相似商品召回，按得分取 Top-K。
输出：
    - user_data/recall/{split}_week_{target_week}/recall_covisit.parquet
      字段：['cid', 'aid', 'covisit_score', 'covisit_rank']
"""

import argparse
import json

from config import PROCESSED_DIR, RECALL_TOP_K, get_recall_dir
from utils import evaluate_recall, get_logger, load_parquet, save_parquet


def parse_args():
    parser = argparse.ArgumentParser(description="召回 4：近期同篮共现 / ItemCF 召回")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--lookback_weeks", type=int, default=6, help="构图使用的历史周数")
    parser.add_argument("--top_k", type=int, default=RECALL_TOP_K["covisit"])
    parser.add_argument("--logfile", default="recall_covisit.log")
    return parser.parse_args()


def main():
    args = parse_args()
    log = get_logger(args.logfile, name="recall_covisit")

    meta = json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    target_week = args.week if args.week is not None else meta[f"{args.split}_week"]
    out_dir = get_recall_dir(args.split, target_week)
    log.info(
        f"Recall [covisit] | split={args.split} | target_week={target_week} "
        f"| lookback={args.lookback_weeks}w | top_k={args.top_k}"
    )

    # TODO: 实现向量化或 Polars 版的同篮共现 / ItemCF 召回
    raise NotImplementedError("TODO: 实现近期同篮共现 / ItemCF 召回逻辑")


if __name__ == "__main__":
    main()

