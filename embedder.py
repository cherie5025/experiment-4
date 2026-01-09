"""
Embedding 模块 - 最简单版本，直接使用本地模型
"""
import logging
from typing import List
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)

# 你的本地模型路径
LOCAL_MODEL_PATH = r"C:\Users\35786\Desktop\exp4\model_cache\sentence-transformers\paraphrase-multilingual-mpnet-base-v2"

class Embedder:
    """嵌入器类 - 直接使用本地模型"""

    def __init__(self):
        """初始化嵌入器"""
        logger.info(f"加载本地模型: {LOCAL_MODEL_PATH}")

        # 直接加载本地模型
        self.model = SentenceTransformer(LOCAL_MODEL_PATH)

        # 测试获取维度
        test_vector = self.model.encode(["测试"])
        self.dimension = test_vector.shape[1]

        logger.info(f"模型加载完成，维度: {self.dimension}")

    def embed(self, text: str) -> List[float]:
        """嵌入单个文本"""
        if not text or not text.strip():
            text = "空文本"

        embedding = self.model.encode([text], show_progress_bar=False)
        return embedding[0].tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文本"""
        texts = [text if text and text.strip() else "空文本" for text in texts]
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def get_dimension(self) -> int:
        """获取向量维度"""
        return self.dimension

# 兼容性函数
def embed_texts(texts: List[str]) -> List[List[float]]:
    """批量文本 → 向量"""
    embedder = Embedder()
    return embedder.embed_batch(texts)

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    print("测试嵌入器...")
    embedder = Embedder()

    text = "中医治疗头痛"
    vector = embedder.embed(text)
    print(f"文本: {text}")
    print(f"维度: {len(vector)}")
    print(f"前5个值: {vector[:5]}")
    print("✅ 测试通过")