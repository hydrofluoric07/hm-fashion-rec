"""召回 1：历史复购召回（Repurchase Recall，H&M 第一强召回）。

输入：
    - user_data/processed/transactions.parquet
    - user_data/processed/meta.json
逻辑（待实现）：
    - 严格筛选 `week < target_week` 的历史交易（避免时间穿越）。
    - 计算用户历史购买过的商品的时间衰减权重（如 1 / (days_diff + 1)^alpha），聚合并按用户取 Top-K。
输出：
    - user_data/recall/{split}_week_{target_week}/recall_repurchase.parquet
      字段：['cid', 'aid', 'repurchase_score', 'repurchase_rank']
"""

import argparse
import json
import pandas as pd

from config import PROCESSED_DIR, RECALL_TOP_K, get_recall_dir
from utils import evaluate_recall, get_logger, load_parquet, save_parquet, reduce_mem_usage


def parse_args():
    parser = argparse.ArgumentParser(description="召回 1：历史复购召回")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--week", type=int, default=None, help="目标预测周（默认从 meta.json 自动读取）")
    parser.add_argument("--top_k", type=int, default=RECALL_TOP_K["repurchase"])
    parser.add_argument("--logfile", default="recall_repurchase.log")
    return parser.parse_args()


def main():
    args = parse_args()
    log = get_logger(args.logfile, name="recall_repurchase")

    meta = json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    target_week = args.week if args.week is not None else meta[f"{args.split}_week"]
    out_dir = get_recall_dir(args.split, target_week)
    log.info(f"Recall [repurchase] | split={args.split} | target_week={target_week} | top_k={args.top_k}")

    trans = load_parquet(PROCESSED_DIR / "transactions.parquet", logger=log)
    hist = trans[trans["week"] < target_week]
    gt = trans[trans["week"] == target_week] if args.split != "test" else None
    if args.split != "test" and not gt.empty:
        hist = hist[hist["cid"].isin(gt["cid"].unique())].copy()

    alpha = 1.0

    baseline_date = pd.Timestamp(meta["max_date"]) - pd.Timedelta(days=7 * (meta["max_week"] - target_week + 1))
    hist['days_diff'] = (baseline_date - hist['t_dat']).dt.days
    hist['repurchase_score'] = 1 / (1 + hist['days_diff']) ** alpha

    cand = hist.groupby(['cid', 'aid'], as_index=False).agg(repurchase_score=("repurchase_score", "sum"), last_t_dat=("t_dat", "max"))
    cand.sort_values(["cid", "repurchase_score", "last_t_dat"], ascending=[True, False, False], inplace=True)
    cand["repurchase_rank"] = cand.groupby("cid").cumcount()+1
    cand = cand[cand["repurchase_rank"]<=args.top_k].reset_index(drop=True)
    cand = cand[["cid", "aid", "repurchase_score", "repurchase_rank"]]
    if args.split != 'test':
        metrics = evaluate_recall(cand[['cid', 'aid', 'repurchase_score']], gt, 'repurchase_score', logger=log)
    cand = reduce_mem_usage(cand, logger=log)
    save_parquet(cand, out_dir / "recall_repurchase.parquet", logger=log)

    # 1. 计算每条记录距离 target_week 开始日期的天数差 days_diff
    # 2. 按 (cid, aid) 聚合时间衰减得分 -> repurchase_score
    # 3. 按 cid 排序取 Top-K，生成 repurchase_rank


if __name__ == "__main__":
    main()

