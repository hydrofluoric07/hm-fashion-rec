"""召回 3：近期热门 + 分人群（年龄段）热门召回（Popular Recall，解决冷启动与低活用户）。

输入：
    - user_data/processed/transactions.parquet
    - user_data/processed/customers.parquet (含 age)
逻辑（待实现）：
    - 统计 `target_week - 1`（最近 1 周）的全局 Top-K 热门商品；
    - 按用户 `age` 分桶（如 <25, 25-35, 35-45, 45-55, 55+, 缺失）统计各年龄段近 1 周 Top-K；
    - 为目标用户群生成候选，保证每个用户至少有保底候选商品。
输出：
    - user_data/recall/{split}_week_{target_week}/recall_popular.parquet
      字段：['cid', 'aid', 'pop_score', 'pop_rank']
"""

import argparse
import json

from config import PROCESSED_DIR, RECALL_TOP_K, get_recall_dir
from utils import evaluate_recall, get_logger, load_parquet, save_parquet


def parse_args():
    parser = argparse.ArgumentParser(description="召回 3：近期热门与分人群热门召回")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=RECALL_TOP_K["popular"])
    parser.add_argument("--logfile", default="recall_popular.log")
    return parser.parse_args()


def main():
    args = parse_args()
    log = get_logger(args.logfile, name="recall_popular")

    meta = json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    target_week = args.week if args.week is not None else meta[f"{args.split}_week"]
    out_dir = get_recall_dir(args.split, target_week)
    log.info(f"Recall [popular] | split={args.split} | target_week={target_week} | top_k={args.top_k}")

    # TODO: 实现近 1 周全局热门 + 分年龄段热门召回，并评估 Baseline MAP@12
    raise NotImplementedError("TODO: 实现近期热门与分年龄段热门召回逻辑")


if __name__ == "__main__":
    main()

