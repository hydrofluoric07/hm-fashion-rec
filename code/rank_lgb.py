"""Stage 3：LightGBM 精排训练、验证评估与提交生成。

支持：
- `LGBMRanker` (lambdarank，直接优化排序指标) 或 `LGBMClassifier` (二分类，配合负采样)。
- 训练使用 `train` 特征表（可后续扩展多周拼接），验证严格使用 `valid` 特征表计算离线 MAP@12。
- 输出特征重要性 Top-20，便于特征迭代与简历复盘。
- 若开启 `--predict_test`，加载 `test` 特征表并输出 Kaggle 标准提交文件 `submission.csv`。
"""

import argparse
import gc
import json
import lightgbm as lgb
import pandas as pd
import numpy as np

from config import FEATURE_DIR, MODEL_DIR, PROCESSED_DIR, SUBMISSION_DIR, TOP_K_SUBMIT, get_recall_dir
from rank_feature import build_item_features, build_user_and_cross_features
from utils import build_ground_truth, get_logger, load_parquet, mapk


def parse_args():
    parser = argparse.ArgumentParser(description="LightGBM 精排训练与预测")
    parser.add_argument("--objective", choices=["lambdarank", "binary"], default="lambdarank")
    parser.add_argument("--predict_test", action="store_true", help="是否同时预测测试集并生成 submission.csv")
    parser.add_argument("--test_chunk_users", type=int, default=150_000, help="test 分块构造特征并推理时每批用户数")
    parser.add_argument("--logfile", default="rank_lgb.log")
    return parser.parse_args()


def main():
    args = parse_args()
    log = get_logger(args.logfile, name="rank_lgb")
    meta = json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    log.info(f"Start LightGBM ranking | objective={args.objective} | predict_test={args.predict_test}")

    # 1. 加载 train 与 valid 特征表
    # 2. 对训练集中无正样本的用户做过滤或负采样，训练 LightGBM
    # 3. 在 valid 全量候选上预测得分，按 cid 取 Top-12 计算本地 MAP@12
    # 4. 保存模型与特征重要性；如开启 --predict_test，映射回原始 customer_id/article_id 生成 submission.csv
    train_week, valid_week, test_week = meta["train_week"], meta["valid_week"], meta["test_week"]
    train_df = load_parquet(FEATURE_DIR / f"features_train_week_{train_week}.parquet", logger=log)
    valid_df = load_parquet(FEATURE_DIR / f"features_valid_week_{valid_week}.parquet", logger=log)
    exclude_cols = ["cid", "aid", "label", "week", "postal_code_id"]
    feature_cols = [c for c in train_df.columns if c not in exclude_cols]
    category_cols = ["club_member_status", "fashion_news_frequency", "product_type_no", "department_no", "section_no", "garment_group_no",
         "index_group_no", "colour_group_code", "graphical_appearance_no", "perceived_colour_master_id"]

    # 过滤全0用户
    # pos_cids = train_df.loc[train_df["label"] > 0, "cid"].unique()
    # train_df = train_df[train_df["cid"].isin(pos_cids)]
    # 1. 过滤训练集全 0 用户并按 cid 排序
    train_df = train_df[train_df.groupby("cid")["label"].transform("max") > 0]
    train_df = train_df.sort_values("cid").reset_index(drop=True)
    train_group = train_df.groupby("cid", sort=False).size().to_numpy()

    # 2. 先对齐 train_df 和全量 valid_df 的类别编码
    for col in category_cols:
        train_df[col] = train_df[col].astype("category")
        cats = train_df[col].cat.categories
        valid_df[col] = pd.Categorical(valid_df[col], categories=cats)

    # 3. 再从对齐后的 valid_df 切出早停子集 valid_eval_df
    valid_eval_df = valid_df[valid_df.groupby("cid")["label"].transform("max") > 0].copy()
    valid_eval_df = valid_eval_df.sort_values("cid").reset_index(drop=True)
    valid_eval_group = valid_eval_df.groupby("cid", sort=False).size().to_numpy()

    X_train, y_train = train_df[feature_cols], train_df["label"]
    X_valid_eval, y_valid_eval = valid_eval_df[feature_cols], valid_eval_df["label"]

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        lambdarank_truncation_level=15,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_estimators=2000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    ranker.fit(
        X_train, y_train, group=train_group,
        eval_set=[(X_valid_eval, y_valid_eval)], eval_group=[valid_eval_group],
        eval_metric=["map", "ndcg"], eval_at=[12],
        callbacks=[
            lgb.early_stopping(50, first_metric_only=True),
            lgb.log_evaluation(100),
        ],
    )
    valid_pred = valid_df[["cid", "aid", "rrf_score"]].copy()
    valid_pred["pred_score"] = ranker.predict(valid_df[feature_cols])
    top = (valid_pred.sort_values(["cid", "pred_score"], ascending=[True, False])
            .groupby("cid").head(12))

    # 4. 在全量 valid Ground Truth 上计算严格离线 MAP@12，并与召回 RRF Baseline 对比
    trans = load_parquet(PROCESSED_DIR / "transactions.parquet", columns=["week", "cid", "aid"], logger=log)
    gt = trans[trans["week"] == valid_week]
    gt_dict = build_ground_truth(gt)

    pred_dict = top.groupby("cid")["aid"].apply(list).to_dict()
    lgb_map12 = mapk(gt_dict, pred_dict, k=TOP_K_SUBMIT)

    top_rrf = (
        valid_pred.sort_values(["cid", "rrf_score"], ascending=[True, False])
        .groupby("cid")
        .head(TOP_K_SUBMIT)
    )
    rrf_pred_dict = top_rrf.groupby("cid")["aid"].apply(list).to_dict()
    rrf_map12 = mapk(gt_dict, rrf_pred_dict, k=TOP_K_SUBMIT)

    log.info(
        f"[Valid Eval] RRF Baseline MAP@{TOP_K_SUBMIT}: {rrf_map12:.5f} | "
        f"LGB ({args.objective}) MAP@{TOP_K_SUBMIT}: {lgb_map12:.5f} | "
        f"Uplift: {lgb_map12 - rrf_map12:+.5f}"
    )

    # 5. 保存模型、特征重要性 Top-20 与评估元信息
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"lgb_{args.objective}.txt"
    ranker.booster_.save_model(str(model_path))
    best_iter = int(ranker.best_iteration_ or ranker.n_estimators)
    log.info(f"Saved model to {model_path} | best_iteration={best_iter}")

    imp_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "gain": ranker.booster_.feature_importance(importance_type="gain"),
                "split": ranker.booster_.feature_importance(importance_type="split"),
            }
        )
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["gain_pct"] = imp_df["gain"] / max(float(imp_df["gain"].sum()), 1e-12) * 100.0
    imp_path = MODEL_DIR / f"feature_importance_{args.objective}.csv"
    imp_df.to_csv(imp_path, index=False)
    log.info(f"Saved feature importance to {imp_path}")
    log.info("Top-20 Feature Importance (by gain):\n" + imp_df.head(20).to_string(index=False))

    run_meta = {
        "objective": args.objective,
        "train_week": train_week,
        "valid_week": valid_week,
        "best_iteration": best_iter,
        "rrf_map12": rrf_map12,
        "lgb_map12": lgb_map12,
        "uplift": lgb_map12 - rrf_map12,
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "category_cols": category_cols,
    }
    meta_out_path = MODEL_DIR / f"lgb_{args.objective}_meta.json"
    meta_out_path.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"Saved run metadata to {meta_out_path}")

    # 6. 若开启 --predict_test，预测测试集、反映射原始 ID 并生成 submission.csv
    if args.predict_test:
        # 先保存类别字典与兜底热门，立即释放训练/验证大表腾出内存
        train_cats = {col: train_df[col].cat.categories for col in category_cols}
        recent_pop = trans[trans["week"] == test_week - 1]["aid"].value_counts()
        if len(recent_pop) < TOP_K_SUBMIT:
            recent_pop = trans["aid"].value_counts()
        del train_df, valid_df, valid_eval_df, X_train, y_train, X_valid_eval, y_valid_eval
        del valid_pred, top, top_rrf, trans, gt
        gc.collect()

        test_feat_path = FEATURE_DIR / f"features_test_week_{test_week}.parquet"
        if test_feat_path.exists():
            test_df = load_parquet(test_feat_path, logger=log)
            for col in category_cols:
                test_df[col] = pd.Categorical(test_df[col], categories=train_cats[col])

            # 分块预测，避免全量数据推理时内存峰值过高
            chunk_size = 2_000_000
            n_test = len(test_df)
            test_scores = np.empty(n_test, dtype=np.float32)
            for start in range(0, n_test, chunk_size):
                end = min(start + chunk_size, n_test)
                test_scores[start:end] = ranker.predict(test_df.iloc[start:end][feature_cols])

            test_pred = test_df[["cid", "aid"]].copy()
            test_pred["pred_score"] = test_scores
            test_top = (
                test_pred.sort_values(["cid", "pred_score"], ascending=[True, False])
                .groupby("cid", sort=False)
                .head(TOP_K_SUBMIT)
            )
            del test_df, test_pred, test_scores
            gc.collect()
        else:
            # 全量 test：按 cid 分块在线构造特征并直接预测 Top-12，避免落盘上亿行特征表导致 OOM
            test_cand_path = get_recall_dir("test", test_week) / "candidates.parquet"
            if not test_cand_path.exists():
                raise FileNotFoundError(
                    f"未找到测试集候选表: {test_cand_path}，请先以 --split test 运行召回与 recall_merge.py"
                )
            log.info(
                f"Streaming test prediction from {test_cand_path} | chunk_users={args.test_chunk_users}"
            )
            test_candidates = load_parquet(test_cand_path, logger=log)
            trans_full = load_parquet(PROCESSED_DIR / "transactions.parquet", logger=log)
            hist = trans_full[trans_full["week"] < test_week].copy()
            del trans_full
            gc.collect()

            customers = load_parquet(PROCESSED_DIR / "customers.parquet", logger=log)
            articles = load_parquet(PROCESSED_DIR / "articles.parquet", logger=log)
            baseline_date = pd.Timestamp(meta["max_date"]) - pd.Timedelta(
                days=7 * (meta["max_week"] - test_week + 1)
            )

            item_feat = build_item_features(
                hist, articles, customers, test_week, test_candidates["aid"].unique(), logger=log
            )

            cand_cids = test_candidates["cid"].to_numpy()
            hist_cids = hist["cid"].to_numpy()
            min_cid, max_cid = int(cand_cids.min()), int(cand_cids.max())
            batch_size = args.test_chunk_users
            n_batches = (max_cid - min_cid) // batch_size + 1

            top_parts = []
            for batch_idx, cid_start in enumerate(range(min_cid, max_cid + 1, batch_size), start=1):
                cid_end = cid_start + batch_size
                cand_mask = (cand_cids >= cid_start) & (cand_cids < cid_end)
                if not cand_mask.any():
                    continue
                hist_mask = (hist_cids >= cid_start) & (hist_cids < cid_end)

                cand_chunk = test_candidates.loc[cand_mask].copy()
                hist_chunk = hist.loc[hist_mask]
                feat_chunk = build_user_and_cross_features(
                    cand_chunk, hist_chunk, customers, articles, item_feat, test_week, baseline_date
                )
                for col in category_cols:
                    feat_chunk[col] = pd.Categorical(feat_chunk[col], categories=train_cats[col])

                scores = ranker.predict(feat_chunk[feature_cols]).astype(np.float32)
                pred_chunk = feat_chunk[["cid", "aid"]].copy()
                pred_chunk["pred_score"] = scores
                top_chunk = (
                    pred_chunk.sort_values(["cid", "pred_score"], ascending=[True, False])
                    .groupby("cid", sort=False)
                    .head(TOP_K_SUBMIT)
                )
                top_parts.append(top_chunk)
                log.info(
                    f"[Test Stream] batch {batch_idx}/{n_batches} | "
                    f"cids=[{cid_start}, {cid_end}) | rows={len(feat_chunk)} | top{TOP_K_SUBMIT}={len(top_chunk)}"
                )
                del cand_chunk, hist_chunk, feat_chunk, pred_chunk, scores
                gc.collect()

            del test_candidates, hist, customers, articles, item_feat, cand_cids, hist_cids
            gc.collect()
            test_top = pd.concat(top_parts, ignore_index=True)
            del top_parts
            gc.collect()

        # 反映射回原始 customer_id 与带前导 0 的 10 位 article_id
        cid_map = load_parquet(PROCESSED_DIR / "cid_map.parquet", logger=log)
        aid_map = load_parquet(PROCESSED_DIR / "aid_map.parquet", logger=log)
        aid_to_str = dict(zip(aid_map["aid"].to_numpy(), aid_map["article_id"].astype(str).to_numpy()))

        # 构造最近 1 周全局 Top-12 热门商品作为冷启动/不足 12 个候选时的兜底
        fallback_items = [aid_to_str[a] for a in recent_pop.head(TOP_K_SUBMIT).index.tolist()]
        fallback_str = " ".join(fallback_items)

        test_top["article_id"] = test_top["aid"].map(aid_to_str)
        cid_to_items = test_top.groupby("cid")["article_id"].apply(list).to_dict()

        predictions = []
        n_padded = 0
        for cid in cid_map["cid"].to_numpy():
            items = cid_to_items.get(cid)
            if not items:
                predictions.append(fallback_str)
                n_padded += 1
            elif len(items) < TOP_K_SUBMIT:
                seen = set(items)
                padded = list(items)
                for fb in fallback_items:
                    if fb not in seen:
                        padded.append(fb)
                        seen.add(fb)
                        if len(padded) == TOP_K_SUBMIT:
                            break
                predictions.append(" ".join(padded))
                n_padded += 1
            else:
                predictions.append(" ".join(items[:TOP_K_SUBMIT]))

        sub = pd.DataFrame(
            {
                "customer_id": cid_map["customer_id"].values,
                "prediction": predictions,
            }
        )
        assert len(sub) == len(cid_map), f"Submission rows mismatch: {len(sub)} != {len(cid_map)}"
        assert sub["prediction"].notna().all(), "Submission contains NaN predictions!"

        SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
        sub_path = SUBMISSION_DIR / f"submission_{args.objective}.csv"
        sub.to_csv(sub_path, index=False)
        log.info(
            f"Saved submission to {sub_path} | rows={len(sub)} | "
            f"fallback_padded_users={n_padded} ({n_padded / max(len(sub), 1):.2%})"
        )
        log.info("Submission head:\n" + sub.head().to_string(index=False))
        



if __name__ == "__main__":
    main()

