"""Stage 0：数据预处理与瘦身。

核心工作：
1. 读取原始 CSV（保留 article_id 前导 0），将长字符串 customer_id 与 article_id 映射为连续 int32 (cid / aid)。
2. 生成从旧到新的连续整数周编号 `week`（最大周 `max_week` 严格对应训练集最后 7 天）。
3. 清洗基础缺失值与压缩数据类型，落盘为高压缩比 `.parquet`，供后续所有召回/排序脚本复用。
4. 支持 `--debug` 模式（按用户抽样 + 仅保留近 N 周），便于开发期几分钟内跑通全流程。

运行示例：
    python data.py --debug --logfile debug.log
    python data.py --logfile full.log
"""

import argparse
import json

import numpy as np
import pandas as pd

from config import (
    DEBUG_RECENT_WEEKS,
    DEBUG_SAMPLE_RATIO,
    PROCESSED_DIR,
    RAW_DATA_DIR,
    SEED,
    ensure_dirs,
)
from utils import get_logger, reduce_mem_usage, save_parquet


def parse_args():
    parser = argparse.ArgumentParser(description="H&M 数据预处理与 Parquet 瘦身") 
    parser.add_argument("--debug", action="store_true", help="开启调试模式（抽样用户 + 截断近期周）") 
    parser.add_argument("--sample_ratio", type=float, default=DEBUG_SAMPLE_RATIO, help="debug 模式下的用户抽样比例")
    parser.add_argument("--recent_weeks", type=int, default=DEBUG_RECENT_WEEKS, help="debug 模式下保留的最近周数")
    parser.add_argument("--logfile", default="data.log", help="日志文件名")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dirs()
    log = get_logger(args.logfile, name="data")
    log.info(f"Start data preprocessing | debug={args.debug} | raw_dir={RAW_DATA_DIR}")

    # 1. 读取 customers.csv 并构建 cid 映射
    customers_path = RAW_DATA_DIR / "customers.csv"
    customers = pd.read_csv(customers_path)
    log.info(f"Raw customers shape: {customers.shape}")

    if args.debug:
        customers = customers.sample(frac=args.sample_ratio, random_state=SEED).reset_index(drop=True) #采样产生的customers的index是乱序的
        log.info(f"[DEBUG] Sampled customers ({args.sample_ratio:.1%}): {customers.shape}")

    customers["cid"] = np.arange(len(customers), dtype=np.int32)
    cid_map = customers[["cid", "customer_id"]].copy()

    # 基础字段清洗（保留缺失信息语义）
    customers["FN"] = customers["FN"].fillna(0).astype(np.int8)
    customers["Active"] = customers["Active"].fillna(0).astype(np.int8)
    customers["age"] = customers["age"].fillna(-1).astype(np.int16)
    customers["club_member_status"] = (
        customers["club_member_status"].fillna("MISSING").astype("category")
    )
    customers["fashion_news_frequency"] = (
        customers["fashion_news_frequency"]
        .fillna("NONE")
        .replace({"None": "NONE"}) # pandas 1.x 会看到 'None'，pandas 2.0+把 'None' 加进了 pd.read_csv() 的默认缺失值识别列表里，读到的nan
        .astype("category")
    )
    customers["postal_code_id"] = (
        customers["postal_code"].astype("category").cat.codes.astype(np.int32)
    )
    customers_clean = customers.drop(columns=["customer_id", "postal_code"])
    customers_clean = reduce_mem_usage(customers_clean, logger=log)

    # 2. 读取 articles.csv（强制以 str 读取 article_id 保留前导 0）并构建 aid 映射
    articles_path = RAW_DATA_DIR / "articles.csv"
    articles = pd.read_csv(articles_path, dtype={"article_id": str})
    log.info(f"Raw articles shape: {articles.shape}")

    articles["aid"] = np.arange(len(articles), dtype=np.int32)
    aid_map = articles[["aid", "article_id"]].copy()

    # 文本描述单独或按需保留，类别型字段转 category 降内存
    for col in articles.select_dtypes(include="object").columns: # 自动找出 articles 表里所有“字符串类型（object）”的列名并逐个遍历
        if col not in ("article_id", "detail_desc"):
            articles[col] = articles[col].fillna("MISSING").astype("category")
    articles["detail_desc"] = articles["detail_desc"].fillna("")
    articles_clean = articles.drop(columns=["article_id"])
    articles_clean = reduce_mem_usage(articles_clean, logger=log)

    # 3. 读取 transactions_train.csv 并映射 cid / aid
    trans_path = RAW_DATA_DIR / "transactions_train.csv"
    log.info("Reading transactions_train.csv ...")
    trans = pd.read_csv(
        trans_path,
        dtype={"article_id": str, "price": np.float32, "sales_channel_id": np.int8},
        parse_dates=["t_dat"],
    )
    log.info(f"Raw transactions shape: {trans.shape}")

    # 计算按周切分编号：最后 7 天为 max_week，严格从旧到新递增
    max_date = trans["t_dat"].max()
    days_from_end = (max_date - trans["t_dat"]).dt.days
    weeks_from_end = days_from_end // 7

    if args.debug:
        trans = trans[weeks_from_end < args.recent_weeks].copy()
        weeks_from_end = weeks_from_end[weeks_from_end < args.recent_weeks]
        log.info(f"[DEBUG] Kept recent {args.recent_weeks} weeks: {trans.shape}")

    max_week = int(weeks_from_end.max())
    trans["week"] = (max_week - weeks_from_end).astype(np.int16)

    # 映射 cid 与 aid（debug 模式下 inner join 自动过滤非抽样用户）
    cid_lookup = cid_map.set_index("customer_id")["cid"]
    aid_lookup = aid_map.set_index("article_id")["aid"]
    trans["cid"] = trans["customer_id"].map(cid_lookup)
    trans = trans.dropna(subset=["cid"]).copy()
    trans["cid"] = trans["cid"].astype(np.int32)
    trans["aid"] = trans["article_id"].map(aid_lookup).astype(np.int32)

    trans_clean = trans[["t_dat", "week", "cid", "aid", "price", "sales_channel_id"]].copy()
    trans_clean.sort_values(["t_dat", "cid"], inplace=True)
    trans_clean.reset_index(drop=True, inplace=True)

    # 4. 持久化落盘
    save_parquet(customers_clean, PROCESSED_DIR / "customers.parquet", logger=log)
    save_parquet(articles_clean, PROCESSED_DIR / "articles.parquet", logger=log)
    save_parquet(trans_clean, PROCESSED_DIR / "transactions.parquet", logger=log)
    save_parquet(cid_map, PROCESSED_DIR / "cid_map.parquet", logger=log)
    save_parquet(aid_map, PROCESSED_DIR / "aid_map.parquet", logger=log)

    # 保存元信息，供后续脚本自动识别验证周/训练周/测试周
    meta = {
        "debug": args.debug,
        "max_date": str(max_date.date()),
        "min_week": int(trans_clean["week"].min()),
        "max_week": int(trans_clean["week"].max()),
        "valid_week": int(trans_clean["week"].max()),
        "train_week": int(trans_clean["week"].max()) - 1,
        "test_week": int(trans_clean["week"].max()) + 1,
        "n_customers": int(len(customers_clean)),
        "n_articles": int(len(articles_clean)),
        "n_transactions": int(len(trans_clean)),
    }
    meta_path = PROCESSED_DIR / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"Saved metadata to {meta_path}:\n{json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()

