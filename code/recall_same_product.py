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
import pandas as pd
import numpy as np

from config import PROCESSED_DIR, RECALL_TOP_K, get_recall_dir
from utils import evaluate_recall, get_logger, load_parquet, save_parquet, reduce_mem_usage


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

    trans = load_parquet(PROCESSED_DIR / "transactions.parquet", logger=log)
    articles = load_parquet(PROCESSED_DIR / "articles.parquet", logger=log)
    baseline_date = pd.Timestamp(meta["max_date"]) - pd.Timedelta(days=7 * (meta["max_week"] - target_week + 1))
    aid_product_code = articles[["aid", "product_code"]].copy()

    hist = trans[trans["week"] < target_week]
    gt = trans[trans["week"] == target_week] if args.split != "test" else None
    alpha, beta = 1.0, 1.0

    # 款式 → 近期热销单品候选池
    hist = hist.merge(aid_product_code, on=["aid"], how="left")
    hot_weeks = 4
    top_m = 30 # 每个用户保留的款式
    top_p = 10 # 每个款式的热门颜色
    hot_begin = baseline_date - pd.Timedelta(days=hot_weeks*7)
    hot_hist = hist[hist["t_dat"] > hot_begin].copy()
    hot_hist["hot_score"] = 1 / (1 + (baseline_date - hot_hist["t_dat"]).dt.days) ** alpha
    hot_items = hot_hist.groupby(['aid'], as_index=False).agg(
        hot_score=("hot_score", "sum")
    )
    hot_items = hot_items.merge(aid_product_code, on=["aid"], how="left")
    hot_items = hot_items.sort_values(["hot_score"], ascending=[False]).groupby(["product_code"]).head(top_p).reset_index(drop=True)
    # hot_items["hot_items"] /= hot_items["hot_score"].sum() 所有单品等比例缩小，无用
    # hot_items["hot_score"] = hot_items["hot_score"] / hot_items.groupby("product_code")["hot_score"].transform("sum")
    hot_items["hot_score"] = np.log(1 + hot_items["hot_score"])

    # 用户 → 款式
    user_hist = hist[hist["cid"].isin(gt["cid"].unique())].copy() if (args.split != "test" and not gt.empty) else hist
    user_hist["product_code_score"] = 1 / (1 + (baseline_date - user_hist["t_dat"]).dt.days) ** beta
    customer_product_code = user_hist[["cid", "product_code", "product_code_score"]].copy()
    customer_product_code = customer_product_code.groupby(["cid", 'product_code'], as_index=False).agg(
        product_code_score=("product_code_score", "sum")
    )
    customer_product_code = customer_product_code.sort_values(["product_code_score"], ascending=[False]).groupby("cid").head(top_m).reset_index(drop=True)
    
    # 生成候选
    cand = customer_product_code.merge(hot_items, on=["product_code"], how="inner")
    keys = user_hist[["cid", "aid"]].drop_duplicates()
    m = cand.merge(keys, on=["cid", "aid"], how="left", indicator=True)
    cand = m[m["_merge"]=="left_only"].drop(columns=["_merge"])
    # mask = pd.MultiIndex.from_frame(cand[["cid", "aid"]]).isin(pd.MultiIndex.from_frame(keys))
    # cand = cand[~mask]
    cand["same_prod_score"] = cand["product_code_score"] * cand["hot_score"]
    cand.sort_values(["cid", "same_prod_score", "hot_score"], ascending=[True, False, False], inplace=True)
    cand["same_prod_rank"] = cand.groupby(["cid"]).cumcount()+1
    cand = cand[cand["same_prod_rank"]<=args.top_k].reset_index(drop=True)
    cand = cand[["cid", "aid", "same_prod_score", "same_prod_rank"]]
    if args.split != 'test' and not gt.empty:
        evaluate_recall(cand[['cid', 'aid', 'same_prod_score']], gt, 'same_prod_score', logger=log)
    cand = reduce_mem_usage(cand, logger=log)
    save_parquet(cand, out_dir / "recall_same_product.parquet", logger=log)
    # 读取 transactions & articles(aid, product_code)，实现同款不同色召回并落盘


if __name__ == "__main__":
    main()

