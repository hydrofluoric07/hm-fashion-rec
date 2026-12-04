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
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, diags

from config import PROCESSED_DIR, RECALL_TOP_K, get_recall_dir
from utils import evaluate_recall, get_logger, load_parquet, save_parquet, reduce_mem_usage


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
    lookback_weeks = args.lookback_weeks
    alpha = 1.0
    beta = 1.0
    top_l = 15
    top_m = 30  # 每个商品保留的最高相似度关联商品数

    baseline_date = pd.Timestamp(meta["max_date"]) - pd.Timedelta(days=7 * (meta["max_week"] - target_week + 1))
    trans = load_parquet(PROCESSED_DIR / "transactions.parquet", logger=log)
    hist = trans[(trans["week"] < target_week) & (trans["week"] >= target_week - lookback_weeks)]

    # Step 1: 清洗购物篮并计算篮子权重
    basket = hist[["cid", "t_dat", "aid"]].drop_duplicates().copy()
    basket["basket_size"] = basket.groupby(["cid", "t_dat"])["aid"].transform("count")
    basket = basket[(basket["basket_size"] >= 2) & (basket["basket_size"] <= 30)].copy()
    basket["basket_id"] = basket.groupby(["cid", "t_dat"]).ngroup()
    basket["weight"] = 1.0 / (
        np.log1p(basket["basket_size"])
        * (1 + (baseline_date - basket["t_dat"]).dt.days) ** alpha
    )

    # Step 2: 构建商品共现相似度矩阵 -> 截断 Top-M 得到 sim_df(aid_i, aid_j, sim)
    n_baskets = int(basket["basket_id"].max()) + 1
    n_articles = int(meta["n_articles"])

    # 2.1 构造 basket × item 稀疏矩阵 B，非零元素为 sqrt(w_b)
    B = csr_matrix(
        (
            np.sqrt(basket["weight"].to_numpy(dtype=np.float32)),
            (basket["basket_id"].to_numpy(), basket["aid"].to_numpy()),
        ),
        shape=(n_baskets, n_articles),
    )

    # 2.2 稀疏矩阵乘法计算两两加权共现矩阵 C = B^T B，并清零对角线
    C = (B.T @ B).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()

    # 2.3 余弦归一化：S_ij = C_ij / sqrt(N_i * N_j)
    item_norm = np.asarray(B.power(2).sum(axis=0)).ravel()
    inv_sqrt_norm = np.zeros_like(item_norm, dtype=np.float32)
    nonzero_mask = item_norm > 0
    inv_sqrt_norm[nonzero_mask] = 1.0 / np.sqrt(item_norm[nonzero_mask])
    D_inv = diags(inv_sqrt_norm)
    S = (D_inv @ C @ D_inv).tocsr()

    # 2.4 按行截断：每个商品 aid_i 只保留相似度最高的 Top-M 个关联商品 aid_j
    src_list, dst_list, sim_list = [], [], []
    for aid_i in range(n_articles):
        start, end = S.indptr[aid_i], S.indptr[aid_i + 1]
        if start == end:
            continue
        cols = S.indices[start:end]
        vals = S.data[start:end]
        if len(vals) > top_m:
            top_idx = np.argpartition(vals, -top_m)[-top_m:]
            cols = cols[top_idx]
            vals = vals[top_idx]
        src_list.append(np.full(len(cols), aid_i, dtype=np.int32))
        dst_list.append(cols.astype(np.int32))
        sim_list.append(vals.astype(np.float32))

    sim_df = pd.DataFrame(
        {
            "aid_i": np.concatenate(src_list) if src_list else np.array([], dtype=np.int32),
            "aid_j": np.concatenate(dst_list) if dst_list else np.array([], dtype=np.int32),
            "sim": np.concatenate(sim_list) if sim_list else np.array([], dtype=np.float32),
        }
    )
    log.info(f"Built co-visitation sim_df: {sim_df.shape}")

    hist_all = trans[trans["week"] < target_week]
    gt = trans[trans["week"] == target_week] if args.split != "test" else None

    if args.split != "test" and not gt.empty:
        hist_all = hist_all[hist_all["cid"].isin(gt["cid"].unique())]

    sim_df = sim_df.rename(columns={"aid_i":"aid"})
    triger_week_before = 10
    triggers = hist_all[(hist_all["week"] < target_week) & (hist_all["week"] >= target_week - triger_week_before)].copy()
    triggers["trigger_weight"] = 1.0 / (1 + (baseline_date - triggers["t_dat"]).dt.days) ** beta
    triggers = (
        triggers.groupby(["cid", "aid"], as_index=False)
        .agg(trigger_weight=("trigger_weight", "sum"))
        .sort_values(["cid", "trigger_weight"], ascending=[True, False])
        .groupby("cid")
        .head(top_l)
        .reset_index(drop=True)
    )

    batch_size = 50_000
    cids = triggers["cid"].unique()
    parts = []
    for s in range(0, len(cids), batch_size):
        batch_cids = cids[s:s + batch_size]
        chunk = triggers[triggers["cid"].isin(batch_cids)]
        m = chunk.merge(sim_df, on="aid", how="inner")
        if m.empty:
            continue
        m["covisit_score"] = m["trigger_weight"] * m["sim"]
        part = m.groupby(["cid", "aid_j"], as_index=False)["covisit_score"].sum()
        part.sort_values(["cid", "covisit_score"], ascending=[True, False], inplace=True)
        part["covisit_rank"] = part.groupby("cid").cumcount() + 1
        part = part[part["covisit_rank"] <= args.top_k]
        parts.append(part)
    cand = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["cid", "aid_j", "covisit_score", "covisit_rank"])
    )
    cand = cand.rename(columns={"aid_j": "aid"})
    cand["aid"] = cand["aid"].astype(np.int32)
    log.info(cand.head())
    cand = cand[["cid", "aid", "covisit_score", "covisit_rank"]]
    if args.split != "test" and not gt.empty:
        evaluate_recall(cand, gt, "covisit_score", logger=log)
    cand = reduce_mem_usage(cand, logger=log)
    save_parquet(cand, out_dir / "recall_covisit.parquet", logger=log)



if __name__ == "__main__":
    main()

