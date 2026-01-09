# scripts/analyze_chunks.py
import json
import os


def analyze_chunks():
    docs_dir = "tcm_docs"

    for fname in os.listdir(docs_dir):
        if not fname.endswith(".json"):
            continue

        path = os.path.join(docs_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)

        print(f"\n📄 文件: {fname}")
        print(f"   标题: {doc.get('title', '')[:50]}...")

        total_subsections = 0
        for section in doc.get("sections", []):
            total_subsections += len(section.get("subsections", []))

        print(f"   章节数: {len(doc.get('sections', []))}")
        print(f"   子节数: {total_subsections}")

        # 显示前几个subsection
        subsections = []
        for section in doc.get("sections", []):
            for sub in section.get("subsections", []):
                heading = sub.get("heading", "")
                content = sub.get("content", "")
                if heading:
                    subsections.append(heading[:50])

        print(f"   前3个子节标题:")
        for i, heading in enumerate(subsections[:3]):
            print(f"     {i + 1}. {heading}...")


if __name__ == "__main__":
    analyze_chunks()