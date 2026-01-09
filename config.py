"""
中医问答系统配置文件 - 简化版
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 项目根目录
PROJECT_ROOT = Path(__file__).parent

# 数据目录
DATA_DIR = PROJECT_ROOT / "data"
RAW_TXT_DIR = DATA_DIR / "raw_txt"

JSON_DIR = DATA_DIR / "json"


# 其他目录
MODEL_CACHE_DIR = PROJECT_ROOT / "model_cache"
QDRANT_STORAGE_PATH = PROJECT_ROOT / "qdrant_storage"
LOG_DIR = PROJECT_ROOT / "utils"

# 创建目录
for d in [RAW_TXT_DIR, JSON_DIR, MODEL_CACHE_DIR, QDRANT_STORAGE_PATH, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# API配置
load_dotenv(PROJECT_ROOT / ".env")
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
SILICONFLOW_API_BASE = os.getenv("SILICONFLOW_API_BASE", "https://api.siliconflow.cn/v1")
SILICONFLOW_MODEL = os.getenv("SILICONFLOW_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# 向量化配置
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"  # 模型名称
VECTOR_DIM = 768
COLLECTION_NAME = "tcm_knowledge"
QDRANT_STORAGE_PATH = PROJECT_ROOT / "qdrant_storage"

# 功能开关
ENABLE_RERANKING = False  # 先禁用重排序
ENABLE_ITERATIVE_OPTIMIZATION = False  # 先禁用迭代

# 测试配置
if __name__ == "__main__":
    print("配置检查:")
    print(f"API Key: {'已设置' if SILICONFLOW_API_KEY else '未设置'}")
    print(f"向量模型: {EMBEDDING_MODEL}")
    print(f"Qdrant存储: {QDRANT_STORAGE_PATH}")