# rag/rag_core.py
"""
RAG核心模块 - 集成LLM生成回答
"""
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from llm.api_client import SiliconFlowAPIClient


class RAGCore:
    """RAG核心处理器"""

    def __init__(self, show_thinking: bool = True):
        """
        初始化RAG核心

        Args:
            show_thinking: 是否显示思考过程（Streamlit专用）
        """
        self.llm_client = SiliconFlowAPIClient(show_thinking=show_thinking)
        print("✅ RAG核心初始化完成")

    def process_query(self,
                      query: str,
                      retrieved_docs: List[Dict[str, Any]],
                      query_vector: Optional[List[float]] = None,
                      search_history: Optional[Dict] = None) -> Dict[str, Any]:
        """
        处理用户查询，生成回答

        Args:
            query: 用户查询
            retrieved_docs: 检索到的文档
            query_vector: 查询向量（可选）
            search_history: 搜索历史（可选）

        Returns:
            Dict包含: answer, sources, scores, raw_docs等
        """
        print(f"🔍 RAG处理查询: '{query}'")
        print(f"   检索到 {len(retrieved_docs)} 个相关文档")

        # 提取文档信息用于显示
        sources_info = []
        for i, doc in enumerate(retrieved_docs[:5]):  # 最多显示5个来源
            metadata = doc.get('metadata', {})
            source_info = {
                'index': i + 1,
                'source': self._extract_source_name(metadata),
                'title': metadata.get('title', metadata.get('doc_id', '无标题')),
                'score': doc.get('score', 0),
                'content_preview': doc.get('content', '')[:150] + '...' if len(
                    doc.get('content', '')) > 150 else doc.get('content', '')
            }
            sources_info.append(source_info)

        try:
            # 调用LLM生成回答
            print("🤖 正在调用大模型生成回答...")
            answer = self.llm_client.call_api_with_thinking(
                query=query,
                context_docs=retrieved_docs,
                search_history=search_history
            )

            print(f"✅ 回答生成完成，长度: {len(answer)} 字符")

            return {
                'success': True,
                'answer': answer,
                'sources': sources_info,
                'doc_count': len(retrieved_docs),
                'has_answer': bool(answer and len(answer.strip()) > 50)
            }

        except Exception as e:
            print(f"❌ RAG处理失败: {e}")
            import traceback
            traceback.print_exc()

            # 如果LLM调用失败，返回检索到的文档
            if retrieved_docs:
                fallback_answer = self._generate_fallback_answer(query, retrieved_docs)
                return {
                    'success': False,
                    'answer': fallback_answer,
                    'sources': sources_info,
                    'doc_count': len(retrieved_docs),
                    'has_answer': True,
                    'error': str(e)
                }
            else:
                return {
                    'success': False,
                    'answer': "❌ 未找到相关的中医文献资料，且大模型服务暂时不可用。",
                    'sources': [],
                    'doc_count': 0,
                    'has_answer': False,
                    'error': str(e)
                }

    def _extract_source_name(self, metadata: Dict) -> str:
        """提取可读的源名称"""
        source = metadata.get('source', '')
        if source and source != '中医文献':
            return source

        source_file = metadata.get('source_file', '')
        if source_file:
            if source_file.endswith('.json'):
                return source_file[:-5]  # 去掉.json
            return source_file

        doc_id = metadata.get('doc_id', '')
        if doc_id:
            return doc_id

        title = metadata.get('title', '')
        if title and len(title) > 40:
            return title[:40] + "..."
        elif title:
            return title

        return "中医文献"

    def _generate_fallback_answer(self, query: str, docs: List[Dict]) -> str:
        """生成备用回答（当LLM不可用时）"""
        if not docs:
            return "❌ 未找到相关的中医文献资料。"

        answer_parts = [
            f"## 🔍 基于检索结果的分析\n",
            f"**您的问题**: {query}\n",
            f"**找到相关文献**: {len(docs)} 篇\n\n",
            "**相关内容摘要**:\n"
        ]

        # 显示前3个最相关的文档
        for i, doc in enumerate(docs[:3], 1):
            metadata = doc.get('metadata', {})
            source = self._extract_source_name(metadata)
            content = doc.get('content', '')
            score = doc.get('score', 0)

            if len(content) > 200:
                content_preview = content[:200] + "..."
            else:
                content_preview = content

            answer_parts.append(
                f"{i}. **{source}** (相关度: {score:.3f})\n"
                f"   {content_preview}\n"
            )

        answer_parts.append("\n---\n")
        answer_parts.append("💡 **提示**: 大模型服务暂时不可用，以上为直接检索结果。")

        return "\n".join(answer_parts)


# 单例实例（可选）
_rag_instance = None


def get_rag_core(show_thinking: bool = True) -> RAGCore:
    """获取RAG核心实例（单例模式）"""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGCore(show_thinking=show_thinking)
    return _rag_instance