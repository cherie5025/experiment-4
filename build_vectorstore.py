# scripts/build_vectorstore.py
import os
import json
import sys
import uuid

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embedding.embedder import embed_texts
from vectorstore.qdrant_adapter import TCMQdrantManager
from chunking.tcm_chunker import TCMChunker

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(BASE_DIR, "tcm_docs")


def load_and_chunk_documents(chunker):
    """加载所有JSON文档并进行分块"""
    all_chunks = []

    for fname in os.listdir(DOCS_DIR):
        if not fname.endswith(".json"):
            continue

        path = os.path.join(DOCS_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)

        # 为文档添加ID（使用文件名）
        doc_id = os.path.splitext(fname)[0]
        doc["id"] = doc_id
        doc["source"] = fname

        # 使用分块器处理文档 - 确保方法名正确
        try:
            chunks = chunker.chunk_tcm_document(doc)  # 方法名应该是这个
        except AttributeError as e:
            print(f"❌ 错误: chunker没有chunk_tcm_document方法")
            print(f"   可用的方法: {[m for m in dir(chunker) if not m.startswith('_')]}")
            raise e

        for chunk in chunks:
            # 为每个chunk生成UUID
            chunk["uuid"] = str(uuid.uuid4())
            chunk["source_file"] = fname
            all_chunks.append(chunk)

        print(f"  文件 {fname}: {len(chunks)} chunks")

    return all_chunks


def main():
    try:
        # 1. 初始化分块器
        print("🔄 初始化分块器...")
        chunker = TCMChunker(chunk_size=400, overlap=80)
        print(f"  分块器参数: chunk_size={chunker.chunk_size}, overlap={chunker.overlap}")

        # 2. 加载并分块文档
        print("\n📚 正在加载和分块文档...")
        all_chunks = load_and_chunk_documents(chunker)
        print(f"📝 共生成 {len(all_chunks)} 个文本块")

        # 3. 检查chunk结构
        if all_chunks:
            print("\n🔍 检查第一个chunk的结构:")
            first_chunk = all_chunks[0]
            print(f"  ID: {first_chunk.get('id', '未找到')}")
            print(f"  UUID: {first_chunk.get('uuid', '未找到')}")
            print(f"  内容长度: {len(first_chunk.get('content', ''))} 字符")
            print(f"  可用字段: {list(first_chunk.keys())}")

        # 4. 提取文本用于embedding
        chunk_texts = [chunk["content"] for chunk in all_chunks]

        # 5. 初始化 Qdrant
        print("\n🗄️ 初始化向量数据库...")
        tcm_manager = TCMQdrantManager()
        tcm_manager.init_collection()

        # 6. 生成 embeddings
        print("\n🔢 正在生成向量表示...")
        batch_size = 32
        all_embeddings = []

        for i in range(0, len(chunk_texts), batch_size):
            batch_texts = chunk_texts[i:i + batch_size]
            print(f"  处理批次 {i // batch_size + 1}/{(len(chunk_texts) - 1) // batch_size + 1}")
            batch_embeddings = embed_texts(batch_texts)
            all_embeddings.extend(batch_embeddings)

        # 7. 构造 points（使用UUID作为ID）
        print("\n🔨 构造数据库记录...")
        points = []
        for i, (chunk, emb) in enumerate(zip(all_chunks, all_embeddings)):
            # 构建payload
            payload = {
                "text": chunk.get("content", ""),
                "title": chunk.get("title", ""),
                "section": chunk.get("section", ""),
                "subsection": chunk.get("subsection", ""),
                "source": chunk.get("source_file", ""),
                "doc_id": chunk.get("doc_id", ""),
                "original_id": chunk.get("id", ""),  # 保存原始ID
                "structure_type": chunk.get("structure_type", ""),
                "chunk_index": chunk.get("chunk_index", 0),
                "total_chunks": chunk.get("total_chunks", 1),
                "tcm_features": chunk.get("tcm_features", {})
            }

            points.append({
                "id": chunk["uuid"],  # 使用UUID
                "vector": emb,
                "payload": payload
            })

        # 8. 插入数据库
        print("\n💾 正在写入向量数据库...")
        tcm_manager.add_documents(points)

        print(f"\n✅ 成功写入 {len(points)} 个文本块到向量数据库")
        print(f"📊 统计信息:")
        print(f"   - 平均文本长度: {sum(len(chunk['content']) for chunk in all_chunks) / len(all_chunks):.1f} 字符")

        # 9. 输出一些样本信息
        if all_chunks:
            print(f"\n📋 样本块示例:")
            for i in range(min(3, len(all_chunks))):
                chunk = all_chunks[i]
                print(f"   [{i + 1}] 结构: {chunk.get('structure_type', 'unknown')}")
                print(f"       章节: {chunk.get('section', '')[:30]}...")
                print(f"       内容: {chunk['content'][:80]}...")
                print()

        # 10. 验证数据库
        print("🔍 验证数据库写入...")
        try:
            collection_info = tcm_manager.client.get_collection("tcm_knowledge")
            print(f"  向量数量: {collection_info.points_count}")
            print(f"  向量维度: {collection_info.config.params.vectors.size}")
        except Exception as e:
            print(f"  ⚠️ 验证时出现小问题: {e}")

        # 主动关闭连接
        tcm_manager.client.close()

        print("\n🎉 向量数据库构建完成！")

    except Exception as e:
        print(f"\n❌ 构建过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()