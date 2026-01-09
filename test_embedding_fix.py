# test_embedding_fix.py
import sys
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 60)
print("测试修复后的嵌入器")
print("=" * 60)

try:
    from embedding.embedder import Embedder

    # 测试1：使用本地路径
    print("\n测试1：使用本地模型路径")
    local_path = r"C:\Users\35786\Desktop\exp4\model_cache\sentence-transformers\paraphrase-multilingual-mpnet-base-v2"

    try:
        embedder = Embedder(model_name=local_path, force_local=True)
        print("✅ 本地模型加载成功")

        # 简单测试
        result = embedder.embed("中医测试")
        print(f"向量维度: {len(result)}")

    except Exception as e:
        print(f"❌ 本地模型加载失败: {e}")

    # 测试2：检查路径
    print("\n测试2：检查模型路径")
    from pathlib import Path

    model_path = Path(local_path)
    print(f"路径: {model_path}")
    print(f"是否存在: {model_path.exists()}")
    print(f"是否是目录: {model_path.is_dir()}")

    if model_path.exists():
        print("\n目录内容:")
        files = list(model_path.iterdir())
        for i, item in enumerate(files[:10]):  # 只显示前10个
            size = item.stat().st_size / 1024 / 1024 if item.is_file() else 0
            print(f"  {item.name} ({size:.1f}MB)" if item.is_file() else f"  {item.name}/")

        if len(files) > 10:
            print(f"  ... 还有 {len(files) - 10} 个文件")

except Exception as e:
    print(f"\n❌ 测试过程出错: {e}")
    import traceback

    traceback.print_exc()