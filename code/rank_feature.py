"""Stage 2：精排特征工程。

严格遵守防穿越原则：所有统计特征仅使用 `week < target_week` 的历史数据计算！

特征体系规划：
1. 召回侧特征：各路召回得分、排名、命中路数（已由 recall_merge 生成）。
2. 用户侧特征：历史购买频次、最近一次购买距今天数(Recency)、客单价均值/标准差、线上渠道占比、年龄/会员状态。
3. 商品侧特征：近 1/2/4 周销量、销量环比增长趋势(爆款/衰退)、历史均价与最新价差(是否打折)、核心类目属性。
4. 用户×商品交叉特征：历史是否买过该商品/同款/同品类、上次购买该商品/品类距今天数、商品价格与用户平均消费力的比值。

输出：
    - user_data/features/features_{split}_week_{target_week}.parquet
"""

import argparse
import gc
import json
import pandas as pd
import numpy as np

from config import FEATURE_DIR, PROCESSED_DIR, get_recall_dir
from utils import get_logger, load_parquet, reduce_mem_usage, save_parquet


def parse_args():
    parser = argparse.ArgumentParser(description="精排特征工程")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--logfile", default="rank_feature.log")
    return parser.parse_args()


def build_item_features(hist, articles, customers, target_week, articles_aids, logger=None):
    """构建商品侧小表（按 aid 粒度先合并压缩，再一次性 merge 回 candidates）。"""
    articles_feature = articles[[
        "aid", "product_code", "product_type_no", "department_no", "section_no",
        "garment_group_no", "index_group_no", "colour_group_code",
        "graphical_appearance_no", "perceived_colour_master_id",
    ]]
    articles_feature = articles_feature[articles_feature["aid"].isin(articles_aids)].copy()

    hist_i = hist[hist["aid"].isin(articles_aids)]
    feat = (
        hist_i.assign(
            total_purchase=np.int8(1),
            _1week_purchase=(hist_i["week"] >= target_week - 1).astype(np.int8),
            _2week_purchase=(hist_i["week"] >= target_week - 2).astype(np.int8),
            _4week_purchase=(hist_i["week"] >= target_week - 4).astype(np.int8),
            is_online=(hist_i["sales_channel_id"] == 2).astype(np.int8),
        )
        .groupby("aid", as_index=False)
        .agg(
            total_purchase=("total_purchase", "sum"),
            _1week_purchase=("_1week_purchase", "sum"),
            _2week_purchase=("_2week_purchase", "sum"),
            _4week_purchase=("_4week_purchase", "sum"),
            online_rate=("is_online", "mean"),
            hist_avg_price=("price", "mean"),
        )
    )
    feat["purchase_trend"] = 4.0 * feat["_1week_purchase"] / feat["_4week_purchase"].replace(0, np.nan)

    # 商品复购率
    d = hist_i[["cid", "aid", "t_dat"]].drop_duplicates()
    pair = d.groupby(["cid", "aid"]).size().rename("n_days").reset_index()
    del d
    pair["is_repeat"] = pair["n_days"] >= 2
    item = pair.groupby("aid", as_index=False).agg(
        buyers=("cid", "size"),
        repeat_buyers=("is_repeat", "sum"),
        total_days=("n_days", "sum"),
    )
    item["repurchase_rate"] = item["repeat_buyers"] / item["buyers"]
    item["repeat_event_rate"] = (item["total_days"] - item["buyers"]) / item["total_days"]
    item = item[["aid", "repurchase_rate", "repeat_event_rate"]]

    # 用 max 日期 inner join 替代全表 transform("max") 计算最新均价
    aid_max_dat = hist_i.groupby("aid", as_index=False)["t_dat"].max()
    newest_price = (
        hist_i[["aid", "t_dat", "price"]]
        .merge(aid_max_dat, on=["aid", "t_dat"], how="inner")
        .groupby("aid", as_index=False)["price"]
        .mean()
        .rename(columns={"price": "newest_avg_price"})
    )
    del aid_max_dat

    # 直接复用去重后的 (cid, aid) 表算商品受众平均年龄
    pair_age = pair[["cid", "aid"]].merge(customers[["cid", "age"]], on="cid", how="left")
    avg_age = pair_age[pair_age["age"] != -1].groupby("aid", as_index=False).agg(
        avg_age=("age", "mean")
    )
    del pair, pair_age, hist_i
    gc.collect()

    item_feat = (
        articles_feature
        .merge(feat, on="aid", how="left")
        .merge(item, on="aid", how="left")
        .merge(newest_price, on="aid", how="left")
        .merge(avg_age, on="aid", how="left")
    )
    item_cnt_cols = ["total_purchase", "_1week_purchase", "_2week_purchase", "_4week_purchase"]
    item_feat[item_cnt_cols] = item_feat[item_cnt_cols].fillna(0).astype(np.int32)
    item_feat = reduce_mem_usage(item_feat, verbose=False)
    return item_feat


def build_user_and_cross_features(
    candidates, hist_chunk, customers, articles, item_feat, target_week, baseline_date, logger=None
):
    """为一个候选分片（全量 train/valid 或 test 的一批用户）拼接用户、商品与交叉特征。"""
    n_candidates = len(candidates)
    customers_cids = candidates["cid"].unique()

    # 1. 用户特征（合并为单次 groupby("cid")，先在小表上拼好再一次性 merge 回 candidates）
    hist_ = hist_chunk[hist_chunk["cid"].isin(customers_cids)].copy()
    hist_ = hist_.merge(
        articles[["aid", "product_code", "product_type_no", "department_no", "garment_group_no", "colour_group_code"]],
        on="aid",
        how="left",
    )

    u_agg = (
        hist_.assign(
            u_total_purchase=np.int8(1),
            u_1week_purchase=(hist_["week"] >= target_week - 1).astype(np.int8),
            u_4week_purchase=(hist_["week"] >= target_week - 4).astype(np.int8),
            online=(hist_["sales_channel_id"] == 2).astype(np.int8),
        )
        .groupby("cid", as_index=False)
        .agg(
            u_total_purchase=("u_total_purchase", "sum"),
            u_1week_purchase=("u_1week_purchase", "sum"),
            u_4week_purchase=("u_4week_purchase", "sum"),
            last_purchase=("t_dat", "max"),
            price_mean=("price", "mean"),
            price_std=("price", "std"),
            price_max=("price", "max"),
            price_min=("price", "min"),
            online_sales_rate=("online", "mean"),
            aid_unique=("aid", "nunique"),
            product_type_unique=("product_type_no", "nunique"),
        )
    )
    u_agg["recency"] = (baseline_date - u_agg["last_purchase"]).dt.days
    u_agg["price_std"] = u_agg["price_std"].fillna(0.0)
    u_agg.drop(columns=["last_purchase"], inplace=True)

    user_feat = customers[customers["cid"].isin(customers_cids)].merge(u_agg, on="cid", how="left")
    u_cnt_cols = ["u_total_purchase", "u_1week_purchase", "u_4week_purchase", "aid_unique", "product_type_unique"]
    user_feat[u_cnt_cols] = user_feat[u_cnt_cols].fillna(0).astype(np.int32)
    user_feat = reduce_mem_usage(user_feat, verbose=False)
    del u_agg

    # 2. 交叉特征先全部聚合完，立刻释放 hist_ 再 merge 回 candidates
    direct_interact = hist_.groupby(["cid", "aid"], as_index=False).agg(
        direct_purchase_count=("price", "count"),
        direct_days_last_purchase=("t_dat", "max"),
    )
    same_product_interact = hist_.groupby(["cid", "product_code"], as_index=False).agg(
        product_purchase_count=("price", "count"),
        product_days_last_purchase=("t_dat", "max"),
    )
    direct_interact["direct_days_last_purchase"] = (baseline_date - direct_interact["direct_days_last_purchase"]).dt.days
    same_product_interact["product_days_last_purchase"] = (baseline_date - same_product_interact["product_days_last_purchase"]).dt.days

    type_purchase_total = hist_.groupby(["cid", "product_type_no"], as_index=False).agg(
        type_purchase_total=("aid", "size"),
        latest_type_purchase=("t_dat", "max"),
    )
    department_purchase_total = hist_.groupby(["cid", "department_no"], as_index=False).agg(
        department_purchase_total=("aid", "size"),
        latest_department_purchase=("t_dat", "max"),
    )
    garment_group_purchase_total = hist_.groupby(["cid", "garment_group_no"], as_index=False).agg(
        garment_group_purchase_total=("aid", "size"),
        latest_garment_purchase=("t_dat", "max"),
    )
    colour_group_purchase_total = hist_.groupby(["cid", "colour_group_code"], as_index=False).agg(
        colour_group_purchase_total=("aid", "size"),
        latest_colour_purchase=("t_dat", "max"),
    )
    del hist_
    gc.collect()

    type_purchase_total["days_last_type_purchase"] = (baseline_date - type_purchase_total["latest_type_purchase"]).dt.days
    department_purchase_total["days_last_department_purchase"] = (baseline_date - department_purchase_total["latest_department_purchase"]).dt.days
    garment_group_purchase_total["days_last_garment_purchase"] = (baseline_date - garment_group_purchase_total["latest_garment_purchase"]).dt.days
    colour_group_purchase_total["days_last_colour_purchase"] = (baseline_date - colour_group_purchase_total["latest_colour_purchase"]).dt.days

    type_purchase_total.drop(columns=["latest_type_purchase"], inplace=True)
    department_purchase_total.drop(columns=["latest_department_purchase"], inplace=True)
    garment_group_purchase_total.drop(columns=["latest_garment_purchase"], inplace=True)
    colour_group_purchase_total.drop(columns=["latest_colour_purchase"], inplace=True)

    # 3. 一次性将用户小表、商品小表及交叉小表 left join 回 candidates
    candidates = (
        candidates
        .merge(user_feat, on="cid", how="left")
        .merge(item_feat, on="aid", how="left")
        .merge(reduce_mem_usage(direct_interact, verbose=False), on=["cid", "aid"], how="left")
        .merge(reduce_mem_usage(same_product_interact, verbose=False), on=["cid", "product_code"], how="left")
        .merge(reduce_mem_usage(type_purchase_total, verbose=False), on=["cid", "product_type_no"], how="left")
        .merge(reduce_mem_usage(department_purchase_total, verbose=False), on=["cid", "department_no"], how="left")
        .merge(reduce_mem_usage(garment_group_purchase_total, verbose=False), on=["cid", "garment_group_no"], how="left")
        .merge(reduce_mem_usage(colour_group_purchase_total, verbose=False), on=["cid", "colour_group_code"], how="left")
    )
    candidates.drop(columns=["product_code"], inplace=True)
    del user_feat, direct_interact, same_product_interact
    del type_purchase_total, department_purchase_total, garment_group_purchase_total, colour_group_purchase_total

    # 交互次数缺失填 0，距上次购买天数保留 NaN（未买过）
    ui_count_cols = [
        "direct_purchase_count",
        "product_purchase_count",
        "type_purchase_total",
        "department_purchase_total",
        "garment_group_purchase_total",
        "colour_group_purchase_total",
    ]
    candidates[ui_count_cols] = candidates[ui_count_cols].fillna(0).astype(np.int32)

    # 品类/属性亲和度（占用户总购买比例）
    u_total_denom = candidates["u_total_purchase"].replace(0, np.nan)
    candidates["ui_type_purchase_ratio"] = (candidates["type_purchase_total"] / u_total_denom).fillna(0.0)
    candidates["ui_department_purchase_ratio"] = (candidates["department_purchase_total"] / u_total_denom).fillna(0.0)
    candidates["ui_garment_purchase_ratio"] = (candidates["garment_group_purchase_total"] / u_total_denom).fillna(0.0)
    candidates["ui_colour_purchase_ratio"] = (candidates["colour_group_purchase_total"] / u_total_denom).fillna(0.0)

    # 画像匹配度：消费力 / 年龄 / 渠道
    candidates["ui_price_diff"] = candidates["newest_avg_price"] - candidates["price_mean"]
    candidates["ui_price_ratio"] = candidates["newest_avg_price"] / candidates["price_mean"].replace(0, np.nan)
    candidates["ui_age_diff"] = candidates["age"].where(candidates["age"] != -1) - candidates["avg_age"]
    candidates["ui_online_diff"] = candidates["online_sales_rate"] - candidates["online_rate"]

    assert len(candidates) == n_candidates, f"Row count mismatch: {len(candidates)} != {n_candidates}"
    candidates = reduce_mem_usage(candidates, verbose=(logger is not None), logger=logger)
    return candidates


def main():
    args = parse_args()
    log = get_logger(args.logfile, name="rank_feature")

    meta = json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    target_week = args.week if args.week is not None else meta[f"{args.split}_week"]
    log.info(f"Build rank features | split={args.split} | target_week={target_week}")

    recall_dir = get_recall_dir(args.split, target_week)
    candidates = load_parquet(recall_dir / "candidates.parquet", logger=log)
    trans = load_parquet(PROCESSED_DIR / "transactions.parquet", logger=log)
    customers = load_parquet(PROCESSED_DIR / "customers.parquet", logger=log)
    articles = load_parquet(PROCESSED_DIR / "articles.parquet", logger=log)

    baseline_date = pd.Timestamp(meta["max_date"]) - pd.Timedelta(days=7 * (meta["max_week"] - target_week + 1))
    hist = trans[trans["week"] < target_week].copy()
    del trans
    gc.collect()

    item_feat = build_item_features(hist, articles, customers, target_week, candidates["aid"].unique(), logger=log)
    hist_u = hist[hist["cid"].isin(candidates["cid"].unique())].copy()
    del hist
    gc.collect()

    candidates = build_user_and_cross_features(
        candidates, hist_u, customers, articles, item_feat, target_week, baseline_date, logger=log
    )
    del hist_u, item_feat
    gc.collect()

    out_path = FEATURE_DIR / f"features_{args.split}_week_{target_week}.parquet"
    save_parquet(candidates, out_path, logger=log)


if __name__ == "__main__":
    main()

