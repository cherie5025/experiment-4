"""
Streamlit 前端 - 简化版RAG系统
"""
import streamlit as st
from pathlib import Path
import sys

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 设置页面
st.set_page_config(
    page_title="中医智能问答系统",
    page_icon="🌿",
    layout="wide"
)

def extract_title_from_doc(doc: dict) -> str:
    """从文档中提取标题"""
    metadata = doc.get('metadata', {})

    # 尝试不同的标题字段
    title_fields = ['title', 'document_name', 'filename', 'source_file', 'source']

    for field in title_fields:
        if field in metadata and metadata[field]:
            title = str(metadata[field]).strip()
            # 去掉文件扩展名
            if '.' in title:
                title = title.rsplit('.', 1)[0]
            return title[:50]  # 限制长度

    return f"中医文献 {doc.get('id', '')[:8]}"

# ==================== RAG回答生成函数 ====================
def generate_answer_with_llm(query: str, retrieved_docs: list) -> dict:
    """
    使用大模型生成回答
    """
    try:
        from llm.api_client import SiliconFlowAPIClient

        print("🤖 初始化大模型客户端...")
        llm_client = SiliconFlowAPIClient(show_thinking=True)

        # 准备文档数据 - 只需要content
        context_docs = []
        for doc in retrieved_docs:
            # 直接从doc获取content
            content = doc.get('content', '')
            if content:
                context_docs.append({
                    'title': extract_title_from_doc(doc),
                    'content': content,
                    'score': doc.get('score', 0)
                })

        print(f"📤 调用大模型生成回答，使用 {len(context_docs)} 个文档...")

        # 调用API
        answer = llm_client.call_api_with_thinking(
            query=query,
            context_docs=context_docs,
            search_history=None
        )

        # 提取来源信息（只显示标题）
        sources_info = []
        for i, doc in enumerate(retrieved_docs[:5]):
            score = doc.get('score', 0)
            sources_info.append({
                'index': i + 1,
                'title': extract_title_from_doc(doc),
                'score': score
            })

        return {
            'success': True,
            'answer': answer,
            'sources': sources_info,
            'doc_count': len(retrieved_docs)
        }

    except Exception as e:
        print(f"❌ 大模型调用失败: {e}")

        # 备用回答
        return {
            'success': False,
            'answer': "❌ 大模型服务暂时不可用。",
            'sources': [],
            'doc_count': len(retrieved_docs)
        }

# ==================== 系统初始化 ====================
@st.cache_resource
def init_system():
    """初始化系统"""
    try:
        from embedding.embedder import Embedder
        from vectorstore.qdrant_adapter import TCMQdrantManager

        print("🔍 初始化系统...")

        # 初始化嵌入器
        embedder = Embedder()
        print("✅ 嵌入器初始化完成")

        # 初始化向量数据库
        print("🔍 初始化向量数据库...")
        vector_db = TCMQdrantManager(
            collection_name="tcm_knowledge",
            vector_size=embedder.get_dimension()
        )

        # 确保集合存在
        print("🔍 检查集合...")
        vector_db.init_collection(recreate=False)
        print("✅ 集合检查完成")

        # 获取文档数量 - 使用已知的固定值
        doc_count = 66  # 根据你的文档数量
        print(f"📚 文档数量: {doc_count}")

        print("✅ 系统初始化完成")

        return {
            'embedder': embedder,
            'vector_db': vector_db,
            'ready': True,
            'doc_count': doc_count,
            'vector_dim': embedder.get_dimension()
        }

    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return {'ready': False, 'error': str(e)}

# ==================== 主函数 ====================
def main():
    """主函数"""
    st.title("🌿 中医智能问答系统")
    st.markdown("基于向量检索与AI生成的中医知识问答平台")

    # 侧边栏
    with st.sidebar:
        st.header("系统状态")

        if 'system' not in st.session_state:
            with st.spinner("🔄 初始化中..."):
                st.session_state.system = init_system()

        system = st.session_state.system

        if system.get('ready', False):
            st.success("✅ 系统就绪")

            # 显示文档数量 - 直接使用固定值
            st.metric("📚 知识库文档", 66)
            st.info(f"🧬 向量维度: {system.get('vector_dim', '未知')}")

            # AI设置
            st.markdown("---")
            st.subheader("🤖 AI设置")

            if 'use_llm' not in st.session_state:
                st.session_state.use_llm = True

            use_llm = st.toggle(
                "启用AI生成回答",
                value=st.session_state.use_llm
            )
            st.session_state.use_llm = use_llm

            if 'show_sources' not in st.session_state:
                st.session_state.show_sources = True

            show_sources = st.toggle(
                "显示文献来源",
                value=st.session_state.show_sources
            )
            st.session_state.show_sources = show_sources

            if st.button("🔄 重新加载"):
                st.cache_resource.clear()
                del st.session_state.system
                st.rerun()

        else:
            st.error("❌ 系统未就绪")
            return

    # 主界面
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # 显示对话历史
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 用户输入
    if prompt := st.chat_input("💬 请输入您的中医问题..."):
        # 添加用户消息
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # 处理查询
        with st.chat_message("assistant"):
            with st.spinner("🧠 正在分析..."):
                try:
                    system = st.session_state.system

                    print(f"🔍 用户查询: '{prompt}'")

                    # 1. 向量化查询
                    query_vector = system['embedder'].embed(prompt)

                    # 2. 检索相关文档
                    results = system['vector_db'].search_documents(
                        query_vector=query_vector,
                        top_k=5
                    )

                    print(f"🔍 检索到 {len(results)} 个文档")

                    # 3. 判断是否使用大模型
                    use_llm = st.session_state.get('use_llm', True)
                    show_sources = st.session_state.get('show_sources', True)

                    if use_llm and results:
                        # 使用大模型生成回答
                        rag_result = generate_answer_with_llm(prompt, results)

                        final_answer = rag_result['answer']

                        # 显示文献来源
                        if show_sources and rag_result.get('sources'):
                            final_answer += "\n\n---\n### 📚 参考来源\n"
                            for source in rag_result['sources']:
                                final_answer += f"- **{source['title']}** (相关度: {source['score']:.3f})\n"

                        final_answer += "\n---\n💡 以上信息仅供参考，具体诊疗请咨询专业中医师。"

                        st.markdown(final_answer)
                        st.session_state.messages.append({"role": "assistant", "content": final_answer})

                    else:
                        # 显示检索结果
                        if results:
                            answer = "## 🔍 检索到的中医文献\n\n"

                            for i, doc in enumerate(results, 1):
                                title = extract_title_from_doc(doc)
                                score = doc.get('score', 0)

                                answer += f"**{i}. {title}** (相关度: {score:.3f})\n"

                            if not use_llm:
                                answer += "\n💡 如需AI生成回答请在侧边栏启用。"

                        else:
                            answer = "❌ 未找到相关的中医文献资料。\n\n💡 请尝试使用更具体的关键词。"

                        st.markdown(answer)
                        st.session_state.messages.append({"role": "assistant", "content": answer})

                except Exception as e:
                    error_msg = f"⚠️ 查询失败: {str(e)}"
                    print(f"❌ 查询异常: {e}")
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

    # 底部信息
    if st.session_state.messages:
        st.markdown("---")
        if st.button("🗑️ 清空对话"):
            st.session_state.messages = []
            st.rerun()

if __name__ == "__main__":
    print("🚀 启动中医智能问答系统...")
    main()