# H&M Personalized Fashion Recommendations

面向推荐系统实战学习与简历项目的工程化实现，采用工业界经典的 **「数据预处理 → 多路召回（各自落盘） → 召回合并评估 → 特征工程 → GBDT 精排」** 架构。

## 1. 目录结构

```text
hm-fashion-rec/
├── analyze_data.ipynb          # EDA 数据探索与可视化
├── run_pipeline.ipynb          # 流水线运行控制台（每个模块独立 Cell，可按需单独运行）
├── notebooks/                  # 其他实验/分析 Notebook
├── code/
│   ├── config.py               # 数据绝对路径与全局超参
│   ├── utils.py                # 日志、内存压缩、MAP@12 与 Recall@K 评估
│   ├── data.py                 # CSV -> Parquet、ID 映射(int32)、按周切分与 debug 抽样
│   ├── recall_repurchase.py    # 召回 1：历史复购（时间衰减权重）
│   ├── recall_same_product.py  # 召回 2：同款不同色（product_code）
│   ├── recall_popular.py       # 召回 3：近期全局热门 + 分年龄段热门
│   ├── recall_covisit.py       # 召回 4：近期同篮共现 / ItemCF
│   ├── recall_merge.py         # 多路召回合并去重、保留各路分数特征并输出 Recall@K
│   ├── rank_feature.py         # 用户侧 / 商品侧 / 用户×商品交叉特征构建
│   └── rank_lgb.py             # LightGBM 精排训练、验证集 MAP@12 评估与提交生成
├── user_data/                  # 中间产物持久化目录（已加入 .gitignore）
│   ├── processed/              # 瘦身后的 parquet 数据与 ID 映射表
│   ├── recall/                 # 按 split/week 分目录保存各路召回结果
│   ├── features/               # 精排特征表
│   ├── models/                 # 保存的排序模型
│   ├── submissions/            # Kaggle 提交文件
│   └── log/                    # 运行日志
├── requirements.txt
└── README.md
```

## 2. 使用方式

打开 `run_pipeline.ipynb`：
1. 运行第 1 个 Cell，检查 `/kaggle/input/competitions/h-and-m-personalized-fashion-recommendations` 下的原始数据，并设置 `SPLIT`（`train` / `valid` / `test`）和 `DEBUG_FLAG`（调试时用 `"--debug"`，全量改为空字符串 `""`）。
2. 按需单独运行对应模块的 Cell（每个脚本运行完都会将结果持久化到 `user_data/`，后续步骤直接读取落盘文件）。

## 3. 实验迭代记录（简历/复盘核心资产）

> 每次新增一路召回、一组特征或调整模型，均记录验证周（最后 7 天）的本地离线指标。

| 版本 | 改动说明 | 候选集均值/人 | Recall@50 | Recall@100 | 验证集 MAP@12 | 线上 LB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| v0.1 | Baseline：近期 1 周全局热门 Top-12 | 12 | - | - | - | - |
| v0.2 | 规则：历史复购 + 分年龄段近期热门 | - | - | - | - | - |
| v0.3 | 多路召回（复购 + 同款不同色 + 热门 + 共现） | - | - | - | - | - |
| v0.4 | + LightGBM 精排（基础统计特征） | - | - | - | - | - |
| v0.5 | + 用户×商品交叉特征 + LambdaRank | - | - | - | - | - |
