# rag/iterative_rag.py
"""
迭代式 RAG - 支持多轮对话和查询优化
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
from rag.rag_core import RAGCore
from conversation.conversation_manager import ConversationManager
import config

logger = logging.getLogger(__name__)


class IterativeRAG:
    """迭代式 RAG 系统"""

    def __init__(self,
                 enable_reranking: Optional[bool] = None,
                 max_iterations: Optional[int] = None,
                 enable_conversation: bool = True):
        """
        初始化迭代式 RAG

        Args:
            enable_reranking: 是否启用重排序
            max_iterations: 最大迭代轮数
            enable_conversation: 是否启用对话管理
        """
        # 初始化单轮 RAG
        self.rag_core = RAGCore(
            enable_reranking=enable_reranking or config.ENABLE_RERANKING,
            reranker_type=config.RERANKER_TYPE
        )

        # 初始化对话管理器
        self.conversation_manager = ConversationManager() if enable_conversation else None

        # 迭代配置
        self.max_iterations = max_iterations or config.MAX_ITERATION_TURNS
        self.enable_conversation = enable_conversation

        logger.info(f"迭代式 RAG 初始化完成")
        logger.info(f"  最大迭代轮数: {self.max_iterations}")
        logger.info(f"  对话管理: {'启用' if enable_conversation else '禁用'}")

    def optimize_query(self, original_query: str, conversation_history: List[Dict[str, str]] = None) -> str:
        """
        优化查询语句

        Args:
            original_query: 原始查询
            conversation_history: 对话历史

        Returns:
            优化后的查询
        """
        if not conversation_history or len(conversation_history) < 2:
            return original_query

        # 提取历史中的关键信息
        history_text = ""
        for msg in conversation_history[-4:]:  # 取最近4条消息
            role = "用户" if msg["role"] == "user" else "助手"
            history_text += f"{role}: {msg['content']}\n"

        # 简单优化：如果查询很短且有上下文，尝试完善查询
        if len(original_query.strip()) < 10 and "什么" in original_query:
            # 从历史中提取主题
            last_assistant = None
            for msg in reversed(conversation_history):
                if msg["role"] == "assistant":
                    last_assistant = msg["content"]
                    break

            if last_assistant and ("治疗" in last_assistant or "方法" in last_assistant):
                optimized = f"{original_query}的具体治疗方案和用药"
                logger.info(f"查询优化: '{original_query}' -> '{optimized}'")
                return optimized

        return original_query

    def analyze_retrieval_results(self, query: str, retrieval_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        分析检索结果，决定是否需要迭代

        Args:
            query: 查询
            retrieval_results: 检索结果

        Returns:
            分析结果
        """
        if not retrieval_results:
            return {
                "need_iteration": False,
                "reason": "无检索结果",
                "suggestion": "尝试更一般的查询"
            }

        # 检查结果相关性
        relevance_scores = [r.get("score", 0) for r in retrieval_results]
        avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0

        # 检查结果多样性
        sources = [r.get("metadata", {}).get("source", "") for r in retrieval_results[:3]]
        unique_sources = len(set(sources))

        analysis = {
            "need_iteration": False,
            "avg_relevance": avg_relevance,
            "source_diversity": unique_sources,
            "result_count": len(retrieval_results),
            "reason": "",
            "suggestion": ""
        }

        # 决定是否需要迭代
        if avg_relevance < 0.3:
            analysis["need_iteration"] = True
            analysis["reason"] = f"平均相关性太低 ({avg_relevance:.2f})"
            analysis["suggestion"] = "尝试重新表述查询或扩展查询范围"
        elif unique_sources < 2 and len(retrieval_results) >= 3:
            analysis["need_iteration"] = True
            analysis["reason"] = f"来源单一，只有 {unique_sources} 个不同来源"
            analysis["suggestion"] = "尝试从不同角度查询以获得更全面的信息"

        return analysis

    def iterative_query(self,
                        query: str,
                        session_id: Optional[str] = None,
                        use_conversation: Optional[bool] = None) -> Dict[str, Any]:
        """
        迭代式查询

        Args:
            query: 用户查询
            session_id: 会话ID（用于对话管理）
            use_conversation: 是否使用对话上下文

        Returns:
            包含完整过程的结果
        """
        logger.info(f"开始迭代式查询: '{query}'")

        # 确定是否使用对话
        use_conv = use_conversation if use_conversation is not None else self.enable_conversation

        # 获取对话历史
        conversation_history = []
        optimized_query = query

        if use_conv and session_id and self.conversation_manager:
            # 添加用户消息到对话历史
            self.conversation_manager.add_message(session_id, "user", query)

            # 获取历史并优化查询
            conversation_history = self.conversation_manager.get_conversation_history(session_id)
            optimized_query = self.optimize_query(query, conversation_history)

            if optimized_query != query:
                logger.info(f"查询已优化: '{query}' -> '{optimized_query}'")

        # 存储所有迭代的结果
        all_iterations = []
        current_query = optimized_query

        for iteration in range(self.max_iterations):
            logger.info(f"迭代 {iteration + 1}/{self.max_iterations}: '{current_query}'")

            # 执行单轮 RAG
            result = self.rag_core.query(current_query, use_reranking=True)

            # 分析结果
            analysis = self.analyze_retrieval_results(current_query, result.get("candidates", []))

            # 记录迭代信息
            iteration_info = {
                "iteration": iteration + 1,
                "query": current_query,
                "retrieval_count": result.get("retrieval_count", 0),
                "avg_relevance": analysis["avg_relevance"],
                "need_iteration": analysis["need_iteration"],
                "reason": analysis["reason"],
                "suggestion": analysis["suggestion"],
                "retrieval_sources": [r.get("metadata", {}).get("source", "")
                                      for r in result.get("candidates", [])[:3]]
            }
            all_iterations.append(iteration_info)

            # 如果不需要进一步迭代，或者这是最后一次迭代
            if not analysis["need_iteration"] or iteration == self.max_iterations - 1:
                final_result = result
                final_result["iterations"] = all_iterations
                final_result["total_iterations"] = iteration + 1
                final_result["original_query"] = query
                final_result["optimized_query"] = optimized_query

                # 添加到对话历史
                if use_conv and session_id and self.conversation_manager:
                    self.conversation_manager.add_message(
                        session_id,
                        "assistant",
                        result["answer"],
                        metadata={
                            "iterations": len(all_iterations),
                            "retrieval_count": result.get("retrieval_count", 0)
                        }
                    )

                logger.info(f"迭代完成，共 {iteration + 1} 轮")
                return final_result

            # 准备下一轮查询
            if analysis["suggestion"]:
                current_query = f"{current_query} {analysis['suggestion']}"
                logger.info(f"生成下一轮查询: '{current_query}'")

        # 如果循环结束（通常不会到这里）
        return {
            "question": query,
            "answer": "迭代查询达到最大轮数，但未能获得满意结果。",
            "iterations": all_iterations,
            "total_iterations": self.max_iterations,
            "error": "达到最大迭代轮数"
        }

    def query_with_context(self, query: str, session_id: str) -> Dict[str, Any]:
        """
        带上下文的查询（简化接口）

        Args:
            query: 用户查询
            session_id: 会话ID

        Returns:
            查询结果
        """
        return self.iterative_query(query, session_id, use_conversation=True)

    def get_conversation_history(self, session_id: str) -> List[Dict[str, str]]:
        """获取对话历史"""
        if not self.conversation_manager:
            return []

        return self.conversation_manager.get_conversation_history(session_id)

    def clear_conversation(self, session_id: str):
        """清空对话"""
        if self.conversation_manager:
            session = self.conversation_manager.get_session(session_id)
            if session:
                session.clear()
                logger.info(f"已清空会话 {session_id}")


# =========================
# 测试
# =========================
def test_iterative_rag():
    """测试迭代式 RAG"""
    import logging
    logging.basicConfig(level=logging.INFO)

    print("测试迭代式 RAG")
    print("=" * 50)

    # 创建迭代式 RAG
    iterative_rag = IterativeRAG(
        enable_reranking=True,
        max_iterations=2,
        enable_conversation=True
    )

    # 测试1：简单查询
    print("\n1. 测试简单查询:")
    result1 = iterative_rag.iterative_query("什么是四君子汤？")
    print(f"问题: {result1['question']}")
    print(f"回答摘要: {result1['answer'][:150]}...")
    print(f"迭代轮数: {result1['total_iterations']}")

    # 测试2：带对话的查询
    print("\n2. 测试带对话的查询:")
    session_id = "test_session_001"

    # 第一轮
    result2_1 = iterative_rag.query_with_context("中医怎么治疗感冒？", session_id)
    print(f"第一轮 - 问题: {result2_1['question']}")
    print(f"第一轮 - 回答摘要: {result2_1['answer'][:150]}...")

    # 第二轮（有上下文）
    result2_2 = iterative_rag.query_with_context("那风寒感冒呢？", session_id)
    print(f"第二轮 - 问题: {result2_2['question']}")
    print(f"第二轮 - 回答摘要: {result2_2['answer'][:150]}...")

    # 获取对话历史
    history = iterative_rag.get_conversation_history(session_id)
    print(f"\n对话历史 ({len(history)} 条):")
    for msg in history:
        print(f"  {msg['role']}: {msg['content'][:50]}...")

    print("\n✅ 迭代式 RAG 测试完成")


if __name__ == "__main__":
    test_iterative_rag()