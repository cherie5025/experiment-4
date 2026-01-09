import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from embedding.embedder import Embedder
from vectorstore.qdrant_adapter import TCMQdrantManager

print("=== 直接测试检索 ===")

# 1. 初始化
embedder = Embedder()
vector_db = TCMQdrantManager(
    collection_name="tcm_knowledge",
    vector_size=embedder.get_dimension()
)

# 2. 测试多个查询
test_queries = [
    "咳嗽",
    "哮喘",
    "肺炎",
    "中药治疗",
    "针灸"
]

for query in test_queries:
    print(f"\n🔍 测试查询: '{query}'")

    # 生成向量
    query_vector = embedder.embed(query)
    print(f"  向量长度: {len(query_vector)}")

    # 检索
    results = vector_db.search_documents(query_vector, top_k=3)
    print(f"  找到 {len(results)} 个结果")

    if results:
        for i, r in enumerate(results[:2]):
            print(f"    结果{i + 1}: 分数={r.get('score', 0):.3f}")
            print(f"          内容: {r.get('content', '')[:80]}...")
    else:
        print("    ❌ 没有找到结果")