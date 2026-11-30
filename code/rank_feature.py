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
import json

from config import FEATURE_DIR, PROCESSED_DIR, get_recall_dir
from utils import get_logger, load_parquet, reduce_mem_usage, save_parquet


def parse_args():
    parser = argparse.ArgumentParser(description="精排特征工程")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--logfile", default="rank_feature.log")
    return parser.parse_args()


def main():
    args = parse_args()
    log = get_logger(args.logfile, name="rank_feature")

    meta = json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    target_week = args.week if args.week is not None else meta[f"{args.split}_week"]
    log.info(f"Build rank features | split={args.split} | target_week={target_week}")

    # TODO: 读取 candidates.parquet + transactions(week < target_week) + customers + articles，构建特征并落盘
    raise NotImplementedError("TODO: 实现精排特征工程")


if __name__ == "__main__":
    main()

