# rerank/reranker.py
"""
Reranker 模块 - 文档重排序
支持本地模型和混合加权两种方式
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """重排序结果"""
    content: str
    metadata: Dict[str, Any]
    score: float
    original_rank: int
    final_rank: int
    details: Dict[str, float] = field(default_factory=dict)  # 各项分数详情


class BaseReranker:
    """Reranker 基类"""

    def __init__(self, model_name: str = "bge-reranker-v2-m3"):
        self.model_name = model_name
        self._is_loaded = False

    def load_model(self):
        """加载模型（子类实现）"""
        raise NotImplementedError

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[RerankResult]:
        """
        对文档进行重排序
        Args:
            query: 查询文本
            documents: 文档列表 [{"content": "...", "metadata": {...}, "score": ...}, ...]
            top_k: 返回 top_k 个文档
        Returns:
            重排序后的文档列表
        """
        raise NotImplementedError

    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """归一化分数到 0-1 范围"""
        if not scores:
            return scores

        min_score = min(scores)
        max_score = max(scores)

        if max_score == min_score:
            return [0.5] * len(scores)

        return [(s - min_score) / (max_score - min_score) for s in scores]


class LocalReranker(BaseReranker):
    """本地模型 Reranker (使用 BGE 等模型)"""

    def __init__(self,
                 model_name: str = "BAAI/bge-reranker-v2-m3",
                 device: Optional[str] = None,
                 max_length: int = 512):
        super().__init__(model_name)
        self.model = None
        self.tokenizer = None
        self.max_length = max_length

        try:
            import torch
            self.torch = torch
            TORCH_AVAILABLE = True
        except ImportError:
            TORCH_AVAILABLE = False
            raise ImportError("torch 不可用，请安装: pip install torch")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def load_model(self):
        """加载本地模型"""
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            logger.info(f"加载重排序模型: {self.model_name}, 设备: {self.device}")

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()

            self._is_loaded = True
            logger.info(f"重排序模型加载完成")

        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            raise

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[RerankResult]:
        """
        使用本地模型进行重排序
        """
        if not self._is_loaded:
            self.load_model()

        if not documents:
            return []

        # 准备 query-document 对
        pairs = []
        for doc in documents:
            content = doc.get("content", "")
            # 截断过长的内容
            if len(content) > 1000:
                content = content[:500] + "..." + content[-500:]
            pairs.append([query, content])

        try:
            with self.torch.no_grad():
                # 编码
                inputs = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=self.max_length
                ).to(self.device)

                # 计算分数
                scores = self.model(**inputs).logits.squeeze(-1)
                scores = self.torch.sigmoid(scores).cpu().numpy()

        except Exception as e:
            logger.error(f"重排序计算失败: {e}")
            # 失败时使用原始排序
            scores = np.arange(len(documents), 0, -1) / len(documents)

        # 创建结果
        results = []
        for idx, (doc, score) in enumerate(zip(documents, scores)):
            original_score = doc.get("score", 0.0)

            result = RerankResult(
                content=doc.get("content", ""),
                metadata=doc.get("metadata", {}),
                score=float(score),
                original_rank=idx,
                final_rank=0,
                details={
                    "rerank_score": float(score),
                    "original_score": float(original_score)
                }
            )
            results.append(result)

        # 按重排序分数排序
        results.sort(key=lambda x: x.score, reverse=True)

        # 更新最终排名
        for rank, result in enumerate(results[:top_k]):
            result.final_rank = rank + 1

        logger.info(f"本地模型重排序完成: {len(documents)} -> {top_k} 个文档")

        return results[:top_k]


class HybridReranker(BaseReranker):
    """
    混合重排序器（推荐）
    结合向量检索分数、权威性和临床实用性
    """

    def __init__(self,
                 classic_source_weights: Dict[str, float] = None,
                 rerank_weights: Dict[str, float] = None,
                 clinical_keywords: List[str] = None):
        super().__init__("hybrid")

        # 经典文献权重（从 config 传入）
        self.classic_weights = classic_source_weights or {
            '黄帝内经': 1.8,
            '伤寒论': 1.6,
            '本草纲目': 1.4,
            '金匮要略': 1.5,
            '温病条辨': 1.3
        }

        # 重排序权重（从 config 传入）
        self.weights = rerank_weights or {
            'relevance': 0.5,  # 原始相关性
            'authority': 0.3,  # 文献权威性
            'clinical': 0.2  # 临床实用性
        }

        # 临床关键词
        self.clinical_keywords = clinical_keywords or [
            '治疗', '疗法', '方剂', '处方', '用药', '剂量',
            '疗效', '临床', '实践', '经验', '案例', '医案',
            '症状', '诊断', '辨证', '治则', '治法'
        ]

        # 中医症状关键词（用于相关性增强）
        self.symptom_keywords = [
            '发热', '头痛', '咳嗽', '腹痛', '腹泻', '便秘',
            '失眠', '乏力', '疼痛', '肿胀', '红肿', '寒热'
        ]

    def calculate_authority_score(self, metadata: Dict[str, Any]) -> Tuple[float, str]:
        """计算权威性分数和来源类型"""
        source = metadata.get("source", "")
        if not source:
            return 1.0, "unknown"

        # 检查是否为经典文献
        for classic, weight in self.classic_weights.items():
            if classic in source:
                return weight, f"classic_{classic}"

        # 检查是否为重要文献
        important_indicators = ['论', '经', '要略', '纲目', '全书', '集成']
        if any(indicator in source for indicator in important_indicators):
            return 1.2, "important"

        # 现代文献
        modern_indicators = ['杂志', '学报', '研究', '现代', '当代']
        if any(indicator in source for indicator in modern_indicators):
            return 1.0, "modern"

        return 0.8, "other"

    def calculate_clinical_score(self, content: str) -> Tuple[float, int]:
        """计算临床实用性分数"""
        if not content:
            return 0.5, 0

        # 统计临床关键词
        keyword_count = 0
        found_keywords = []

        for keyword in self.clinical_keywords:
            if keyword in content:
                keyword_count += 1
                found_keywords.append(keyword)

        # 归一化到 0-1 区间
        max_keywords = 10
        base_score = min(keyword_count / max_keywords, 1.0)

        # 如果有具体治疗方法，加分
        if any(method in content for method in ['治疗', '疗法', '方剂']):
            base_score = min(base_score + 0.2, 1.0)

        # 映射到 0.5-1.0 区间
        final_score = 0.5 + base_score * 0.5

        return final_score, keyword_count

    def calculate_symptom_relevance(self, query: str, content: str) -> float:
        """计算症状相关性"""
        if not query or not content:
            return 0.5

        # 检查查询中是否包含症状关键词
        query_symptoms = [kw for kw in self.symptom_keywords if kw in query]
        if not query_symptoms:
            return 0.5

        # 检查内容中是否包含这些症状
        content_symptoms = [kw for kw in query_symptoms if kw in content]
        symptom_match_ratio = len(content_symptoms) / len(query_symptoms) if query_symptoms else 0

        return 0.5 + symptom_match_ratio * 0.5

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[RerankResult]:
        """
        混合重排序 - 适配 qdrant_adapter 的输出格式
        """
        if not documents:
            return []

        # Qdrant 返回的 score 已经是相似度分数，直接使用
        original_scores = [doc.get("score", 0.0) for doc in documents]

        # 归一化分数到 0-1 范围
        norm_scores = self._normalize_scores(original_scores)

        results = []

        for idx, (doc, norm_score) in enumerate(zip(documents, norm_scores)):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            original_score = original_scores[idx]

            # 计算各项分数
            authority_score, authority_type = self.calculate_authority_score(metadata)
            clinical_score, keyword_count = self.calculate_clinical_score(content)
            symptom_relevance = self.calculate_symptom_relevance(query, content)

            # 增强的加权分数（考虑症状相关性）
            enhanced_relevance = norm_score * symptom_relevance

            # 加权综合分数（确保分数在合理范围内）
            final_score = (
                    enhanced_relevance * self.weights['relevance'] +
                    authority_score * self.weights['authority'] +
                    clinical_score * self.weights['clinical']
            )

            # 限制分数范围
            final_score = max(0.0, min(1.0, final_score))

            result = RerankResult(
                content=content,
                metadata=metadata,
                score=float(final_score),
                original_rank=idx,
                final_rank=0,
                details={
                    "original_score": float(original_score),
                    "normalized_score": float(norm_score),
                    "authority_score": authority_score,
                    "authority_type": authority_type,
                    "clinical_score": clinical_score,
                    "clinical_keywords": keyword_count,
                    "symptom_relevance": symptom_relevance,
                    "enhanced_relevance": enhanced_relevance
                }
            )
            results.append(result)

        # 按综合分数排序
        results.sort(key=lambda x: x.score, reverse=True)

        # 更新最终排名
        for rank, result in enumerate(results[:top_k]):
            result.final_rank = rank + 1

        logger.info(f"混合重排序完成: {len(documents)} -> {top_k} 个文档")
        if results:
            logger.debug(f"最高分: {results[0].score:.3f}, 最低分: {results[-1].score:.3f}")

        return results[:top_k]


class RerankerFactory:
    """Reranker 工厂类"""

    @staticmethod
    def create_reranker(reranker_type: str = "hybrid", **kwargs):
        """
        创建 Reranker 实例

        Args:
            reranker_type: "local" | "hybrid" | "none"
            **kwargs: 传递给具体 Reranker 的参数

        Returns:
            BaseReranker 实例或 None
        """
        if reranker_type == "none" or reranker_type is None:
            return None

        elif reranker_type == "local":
            try:
                return LocalReranker(**kwargs)
            except ImportError:
                logger.warning("torch 不可用，回退到 hybrid reranker")
                return HybridReranker(**kwargs)

        elif reranker_type == "hybrid":
            return HybridReranker(**kwargs)

        else:
            logger.warning(f"未知的 Reranker 类型: {reranker_type}，使用 hybrid")
            return HybridReranker(**kwargs)

    @staticmethod
    def from_config(config):
        """
        从配置创建 Reranker

        Args:
            config: 包含 rerank 配置的字典

        Returns:
            BaseReranker 实例或 None
        """
        if not getattr(config, "ENABLE_RERANKING", True):
            return None

        reranker_type = getattr(config, "RERANKER_TYPE", "hybrid")

        if reranker_type == "hybrid":
            return HybridReranker(
                classic_source_weights=getattr(config, "CLASSIC_SOURCE_WEIGHTS", {}),
                rerank_weights=getattr(config, "RERANK_WEIGHTS", {})
            )

        elif reranker_type == "local":
            return LocalReranker(
                model_name=getattr(config, "RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
            )

        return None


def test_reranker():
    """测试函数"""
    import logging
    logging.basicConfig(level=logging.INFO)

    # 测试数据
    test_docs = [
        {
            "content": "《黄帝内经》提出：正气存内，邪不可干。强调预防为主，治疗为辅的原则。",
            "metadata": {"source": "黄帝内经·素问", "page": 12},
            "score": 0.95
        },
        {
            "content": "现代研究表明，针灸可以缓解疼痛，改善局部血液循环。适用于多种痛症治疗。",
            "metadata": {"source": "现代针灸研究杂志", "page": 45},
            "score": 0.87
        },
        {
            "content": "伤寒论中记载：太阳病，头痛发热，汗出恶风，桂枝汤主之。详细描述了方剂组成和用法。",
            "metadata": {"source": "伤寒论", "page": 23},
            "score": 0.92
        },
    ]

    query = "中医治疗头痛的方法"

    # 测试 HybridReranker
    print("测试 HybridReranker:")
    reranker = HybridReranker()
    results = reranker.rerank(query, test_docs, top_k=2)

    for result in results:
        print(f"\nRank {result.final_rank} (原排名: {result.original_rank + 1}):")
        print(f"来源: {result.metadata['source']}")
        print(f"分数: {result.score:.3f}")
        print(f"内容摘要: {result.content[:60]}...")
        print(f"详情: {result.details}")


if __name__ == "__main__":
    test_reranker()