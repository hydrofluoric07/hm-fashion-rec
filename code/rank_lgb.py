"""Stage 3：LightGBM 精排训练、验证评估与提交生成。

支持：
- `LGBMRanker` (lambdarank，直接优化排序指标) 或 `LGBMClassifier` (二分类，配合负采样)。
- 训练使用 `train` 特征表（可后续扩展多周拼接），验证严格使用 `valid` 特征表计算离线 MAP@12。
- 输出特征重要性 Top-20，便于特征迭代与简历复盘。
- 若开启 `--predict_test`，加载 `test` 特征表并输出 Kaggle 标准提交文件 `submission.csv`。
"""

import argparse
import json

from config import FEATURE_DIR, MODEL_DIR, PROCESSED_DIR, SUBMISSION_DIR, TOP_K_SUBMIT
from utils import build_ground_truth, get_logger, load_parquet, mapk


def parse_args():
    parser = argparse.ArgumentParser(description="LightGBM 精排训练与预测")
    parser.add_argument("--objective", choices=["lambdarank", "binary"], default="lambdarank")
    parser.add_argument("--predict_test", action="store_true", help="是否同时预测测试集并生成 submission.csv")
    parser.add_argument("--logfile", default="rank_lgb.log")
    return parser.parse_args()


def main():
    args = parse_args()
    log = get_logger(args.logfile, name="rank_lgb")
    log.info(f"Start LightGBM ranking | objective={args.objective} | predict_test={args.predict_test}")

    # TODO:
    # 1. 加载 train 与 valid 特征表
    # 2. 对训练集中无正样本的用户做过滤或负采样，训练 LightGBM
    # 3. 在 valid 全量候选上预测得分，按 cid 取 Top-12 计算本地 MAP@12
    # 4. 保存模型与特征重要性；如开启 --predict_test，映射回原始 customer_id/article_id 生成 submission.csv
    raise NotImplementedError("TODO: 实现 LightGBM 精排与评估逻辑")


if __name__ == "__main__":
    main()

