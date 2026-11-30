"""项目全局配置：直接定义数据路径与超参数。"""

from pathlib import Path

# ==================== 1. 路径配置 ====================
CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent

# Kaggle 竞赛原始数据绝对路径
RAW_DATA_DIR = Path("/kaggle/input/competitions/h-and-m-personalized-fashion-recommendations")

# 中间产物持久化目录
USER_DATA_DIR = PROJECT_DIR / "user_data"
PROCESSED_DIR = USER_DATA_DIR / "processed"
RECALL_DIR = USER_DATA_DIR / "recall"
FEATURE_DIR = USER_DATA_DIR / "features"
MODEL_DIR = USER_DATA_DIR / "models"
SUBMISSION_DIR = USER_DATA_DIR / "submissions"
LOG_DIR = USER_DATA_DIR / "log"

# ==================== 2. 全局超参 ====================
SEED = 42

# 调试模式默认参数（小样本快速验证全流程）
DEBUG_SAMPLE_RATIO = 0.05
DEBUG_RECENT_WEEKS = 12

# 各路召回默认 Top-K
RECALL_TOP_K = {
    "repurchase": 40,
    "same_product": 30,
    "popular": 30,
    "covisit": 40,
}

# 最终提交预测商品数
TOP_K_SUBMIT = 12


def ensure_dirs() -> None:
    """确保所有输出目录存在。"""
    for d in [
        PROCESSED_DIR,
        RECALL_DIR,
        FEATURE_DIR,
        MODEL_DIR,
        SUBMISSION_DIR,
        LOG_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def get_recall_dir(split: str, target_week: int) -> Path:
    """按 split 和 target_week 返回对应的召回落盘目录。"""
    path = RECALL_DIR / f"{split}_week_{target_week}"
    path.mkdir(parents=True, exist_ok=True)
    return path
