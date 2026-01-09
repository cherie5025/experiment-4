# vectorstore/qdrant_adapter.py - 最终修复版
"""
Qdrant向量数据库适配器 - 兼容1.16.2+版本
修复版：使用 search() 方法，避免 query_points 参数问题
"""
from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    VectorParams,
    Distance,
    Filter,
    FieldCondition,
    MatchValue,
    SearchParams,
    SearchRequest
)
import uuid
from typing import List, Dict, Any, Optional
from pathlib import Path


class TCMQdrantManager:
    def __init__(self, collection_name: str = "tcm_knowledge", vector_size: int = 768, path: str = None):
        """初始化 Qdrant 管理器"""
        if path is None:
            project_root = Path(__file__).parent.parent
            path = str(project_root / "qdrant_storage")

        self.client = QdrantClient(path=path)
        self.collection_name = collection_name
        self.vector_size = vector_size

        print(f"✅ Qdrant 初始化: 集合={collection_name}, 路径={path}")

    def init_collection(self, recreate: bool = False):
        """初始化向量库"""
        try:
            collections = self.client.get_collections()
            existing_collections = [c.name for c in collections.collections]

            if self.collection_name in existing_collections:
                if recreate:
                    print(f"🔄 重新创建集合: {self.collection_name}")
                    self.client.recreate_collection(
                        collection_name=self.collection_name,
                        vectors_config=VectorParams(
                            size=self.vector_size,
                            distance=Distance.COSINE
                        )
                    )
                else:
                    print(f"✅ 集合已存在: {self.collection_name}")
            else:
                print(f"🆕 创建新集合: {self.collection_name}")
                self.client.recreate_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )

        except Exception as e:
            print(f"❌ 初始化集合失败: {e}")
            raise

    def add_documents(self, points: List[Dict[str, Any]]):
        """添加文档向量"""
        if not points:
            print("⚠️  没有文档可添加")
            return

        qdrant_points = []

        for p in points:
            point_id = p.get("id", "")
            try:
                if isinstance(point_id, str) and "_" in point_id:
                    point_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, point_id)
                else:
                    point_uuid = uuid.uuid4()
            except:
                point_uuid = uuid.uuid4()

            qdrant_points.append(
                PointStruct(
                    id=str(point_uuid),
                    vector=p["vector"],
                    payload={**p.get("payload", {}), "original_id": point_id}
                )
            )

        print(f"📥 添加 {len(qdrant_points)} 个文档到集合 {self.collection_name}")

        # 使用 upsert
        self.client.upsert(
            collection_name=self.collection_name,
            points=qdrant_points
        )

        print(f"✅ 文档添加完成")

    def search_documents(self, query_vector: List[float], top_k: int = 10) -> List[dict]:
        """
        搜索相似文档 - 修复版
        """
        try:
            print(f"🔍 开始搜索: 集合={self.collection_name}, top_k={top_k}")

            # 尝试使用 search() 方法
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True
            )

            print(f"🔍 搜索返回 {len(search_result)} 个结果")

            results = []
            for point in search_result:
                payload = point.payload or {}

                # 调试：查看payload内容
                print(f"🔍 Payload keys: {list(payload.keys())}")

                # 尝试获取内容
                content = ""
                for key in ['content', 'text', 'chunk_text']:
                    if key in payload and payload[key]:
                        content = payload[key]
                        break

                # 如果没有找到标准字段，尝试其他字段
                if not content and payload:
                    # 查找任何包含文本的字段
                    for key, value in payload.items():
                        if isinstance(value, str) and len(value) > 20:
                            content = value
                            print(f"🔍 从字段 '{key}' 获取内容")
                            break

                # 获取metadata
                metadata = {}
                if 'metadata' in payload:
                    metadata = payload['metadata']
                elif payload:
                    # 如果没有metadata字段，整个payload作为metadata
                    metadata = payload

                results.append({
                    'id': str(point.id),
                    'score': point.score,
                    'content': content if isinstance(content, str) else str(content) if content else "",
                    'metadata': metadata if isinstance(metadata, dict) else {}
                })

            print(f"🔍 处理完成，返回 {len(results)} 个结果")
            return results

        except Exception as e:
            print(f"❌ 搜索失败: {e}")

            # 如果search失败，尝试query_points
            try:
                print("🔄 尝试使用 query_points 方法...")
                search_result = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=top_k,
                    with_payload=True
                )

                results = []
                if hasattr(search_result, 'points'):
                    for point in search_result.points:
                        payload = point.payload or {}
                        results.append({
                            'id': str(point.id),
                            'score': point.score if hasattr(point, 'score') else 0,
                            'content': payload.get('content', ''),
                            'metadata': payload.get('metadata', {})
                        })

                print(f"🔍 query_points 返回 {len(results)} 个结果")
                return results

            except Exception as e2:
                print(f"❌ query_points 也失败: {e2}")
                return []


# 简化的测试函数
def quick_test():
    """快速测试"""
    import sys
    from pathlib import Path

    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

    print("=== 快速测试 ===")

    # 初始化
    manager = TCMQdrantManager()

    # 测试查询 - 使用假向量
    test_vector = [0.1] * 768

    print("\n🔍 测试检索...")
    results = manager.search_documents(test_vector, top_k=3)

    if results:
        print(f"✅ 成功！找到 {len(results)} 个结果")
        for i, r in enumerate(results[:2]):
            print(f"  结果{i+1}: 分数={r.get('score', 0):.3f}")
            if r.get('content'):
                print(f"        内容: {r['content'][:80]}...")
    else:
        print("❌ 没有找到结果")

        # 测试直接搜索
        print("\n🔄 测试直接搜索...")
        from qdrant_client import QdrantClient
        client = QdrantClient(path="C:/Users/35786/Desktop/exp4/qdrant_storage")

        try:
            direct_results = client.search(
                collection_name="tcm_knowledge",
                query_vector=test_vector,
                limit=3
            )
            print(f"直接搜索找到 {len(direct_results)} 个结果")
            for r in direct_results[:2]:
                print(f"  - 分数: {r.score}, ID: {r.id}")
        except Exception as e:
            print(f"直接搜索失败: {e}")


if __name__ == "__main__":
    quick_test()