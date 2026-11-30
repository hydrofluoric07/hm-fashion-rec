"""召回 2：同款不同色召回（Same-Product Recall）。

输入：
    - user_data/processed/transactions.parquet
    - user_data/processed/articles.parquet (含 product_code)
逻辑（待实现）：
    - 在 `week < target_week` 中找到用户近期买过的 `product_code`。
    - 关联同一 `product_code` 下、近期仍有销量的其他热销 `aid`（不同颜色/花色）。
输出：
    - user_data/recall/{split}_week_{target_week}/recall_same_product.parquet
      字段：['cid', 'aid', 'same_prod_score', 'same_prod_rank']
"""

import argparse
import json

from config import PROCESSED_DIR, RECALL_TOP_K, get_recall_dir
from utils import evaluate_recall, get_logger, load_parquet, save_parquet


def parse_args():
    parser = argparse.ArgumentParser(description="召回 2：同款不同色召回")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=RECALL_TOP_K["same_product"])
    parser.add_argument("--logfile", default="recall_same_product.log")
    return parser.parse_args()


def main():
    args = parse_args()
    log = get_logger(args.logfile, name="recall_same_product")

    meta = json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    target_week = args.week if args.week is not None else meta[f"{args.split}_week"]
    out_dir = get_recall_dir(args.split, target_week)
    log.info(f"Recall [same_product] | split={args.split} | target_week={target_week} | top_k={args.top_k}")

    # TODO: 读取 transactions & articles(aid, product_code)，实现同款不同色召回并落盘
    raise NotImplementedError("TODO: 实现同款不同色召回逻辑")


if __name__ == "__main__":
    main()

