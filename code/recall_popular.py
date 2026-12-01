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
import pandas as pd
import numpy as np

from config import PROCESSED_DIR, RECALL_TOP_K, get_recall_dir
from utils import evaluate_recall, get_logger, load_parquet, save_parquet, reduce_mem_usage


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

    # 实现近 1 周全局热门 + 分年龄段热门召回，并评估 Baseline MAP@12
    trans = load_parquet(PROCESSED_DIR / "transactions.parquet", columns=["t_dat", "week", "cid", "aid"], logger=log)
    customers = load_parquet(PROCESSED_DIR / "customers.parquet", columns=["cid", "age"], logger=log)
    baseline_date = pd.Timestamp(meta['max_date']) - pd.Timedelta(days=7*(meta['max_week'] - target_week +1))
    age = customers["age"]
    customers["age_bin"] = np.select(
        [age==-1, age<25, age<35, age<45, age<55],
        ["-1", "<25", "25-35", "35-45", "45-55"],
        default=">=55"
    )

    gt = trans[trans["week"] == target_week] if args.split != "test" else None

    hist_date = baseline_date - pd.Timedelta(days=14)
    hist = trans[(trans["week"] < target_week) & (trans["t_dat"] > hist_date)]
    hist = hist.merge(customers[["cid", "age_bin"]], how="left", on=["cid"])

    alpha = 1.0
    bins = customers[["age_bin"]].drop_duplicates()
    hist["pop_score"] = 1 / (1 + (baseline_date - hist["t_dat"]).dt.days) ** alpha
    # age_bin aid pop_score
    age_hot_items = hist[["age_bin", "aid", "pop_score"]].groupby(["age_bin", "aid"]).agg(
        age_score=("pop_score", "sum")
    ).reset_index()
    age_hot_items["age_score"] /= age_hot_items.groupby(["age_bin"])["age_score"].transform("sum")
    global_hot_items = hist[["aid", "pop_score"]].groupby(["aid"]).agg(
        global_score=("pop_score", "sum")
    ).reset_index()
    global_hot_items["global_score"] /= global_hot_items["global_score"].sum()

    # 召回
    global_top = global_hot_items.nlargest(args.top_k, "global_score")[["aid"]]
    global_top = bins.merge(global_top, how="cross")
    cand_pool = pd.concat([global_top[["age_bin", "aid"]], age_hot_items[["age_bin", "aid"]]], ignore_index=True).drop_duplicates(["age_bin", "aid"])
    
    cand_pool = cand_pool.merge(age_hot_items, how="left", on=["age_bin", "aid"])
    cand_pool["age_score"] = cand_pool["age_score"].fillna(0.0)
    cand_pool = cand_pool.merge(global_hot_items, how="left", on=["aid"])
    cand_pool["global_score"] = cand_pool["global_score"].fillna(0.0)

    w = 0.7
    cand_pool["w"] = np.where(cand_pool["age_bin"]=="-1", 0.0, w)
    cand_pool["pop_score"] = cand_pool["w"] * cand_pool["age_score"] + (1 - cand_pool["w"]) * cand_pool["global_score"]
    cand_pool = cand_pool.sort_values(["age_bin", "pop_score", "global_score"], ascending=[True, False, False], kind="stable")
    cand_pool["pop_rank"] = cand_pool.groupby(["age_bin"], as_index=False).cumcount()+1
    cand_pool = cand_pool[cand_pool["pop_rank"] <= args.top_k ].copy()

    target_users = customers[["cid","age_bin"]].drop_duplicates("cid")
    if args.split != "test" and not gt.empty:
        target_users = target_users[target_users["cid"].isin(gt["cid"].unique())]
    cand = target_users.merge(cand_pool, how="left", on=["age_bin"])
    cand = cand[['cid', 'aid', 'pop_score', 'pop_rank']]
    if args.split != "test" and not gt.empty:
        evaluate_recall(cand, gt, "pop_score", logger=log)
    cand = reduce_mem_usage(cand, logger=log)
    save_parquet(cand, out_dir / "recall_popular.parquet", logger=log)


if __name__ == "__main__":
    main()

