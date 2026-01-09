# chunking/tcm_chunker.py
"""
中医文本分块器（增强版）
支持多种JSON结构：
1. 标准结构：sections -> subsections -> content
2. 扁平结构：只有sections，内容在heading中
3. 混合结构：部分有subsections，部分没有
"""

import re
from typing import List, Dict
from uuid import uuid4


class TCMChunker:
    """
    中医文档分块器（支持多种文档结构）
    """

    def __init__(self, chunk_size: int = 400, overlap: int = 80):
        self.chunk_size = chunk_size
        self.overlap = overlap

    # =========================
    # 对外主入口
    # =========================

    def chunk_tcm_document(self, doc: Dict) -> List[Dict]:
        """
        智能检测文档结构并进行分块

        Args:
            doc: 文档字典，包含title, author, sections等

        Returns:
            分块后的chunk列表
        """
        chunks = []

        doc_title = doc.get("title", "")
        author = doc.get("author", "")
        doc_id = doc.get("id", "")
        source = doc.get("source", "")

        # 智能检测文档结构
        doc_structure = self._detect_structure(doc)

        if doc_structure == "standard":
            # 标准结构：有完整的sections -> subsections
            chunks.extend(self._chunk_standard_structure(doc, doc_id))
        elif doc_structure == "flat":
            # 扁平结构：只有sections，没有subsections
            chunks.extend(self._chunk_flat_structure(doc, doc_id))
        elif doc_structure == "mixed":
            # 混合结构：部分有subsections，部分没有
            chunks.extend(self._chunk_mixed_structure(doc, doc_id))
        elif doc_structure == "simple":
            # 简单结构：没有sections，只有title和author
            chunks.extend(self._chunk_simple_structure(doc, doc_id))

        # 为每个chunk添加通用元数据
        for chunk in chunks:
            if not chunk.get("title"):
                chunk["title"] = doc_title
            if not chunk.get("author"):
                chunk["author"] = author
            if not chunk.get("source"):
                chunk["source"] = source
            if not chunk.get("doc_id"):
                chunk["doc_id"] = doc_id

            # 确保每个chunk有唯一ID
            if not chunk.get("id"):
                chunk["id"] = str(uuid4())

        return chunks

    # =========================
    # 结构检测
    # =========================

    def _detect_structure(self, doc: Dict) -> str:
        """
        检测文档结构类型
        """
        sections = doc.get("sections", [])

        if not sections:
            return "simple"  # 没有sections

        # 检查是否有subsections
        has_subsections = False
        has_content_in_sections = False

        for section in sections:
            subsections = section.get("subsections", [])
            if subsections:
                has_subsections = True
                # 检查subsections中是否有content
                for sub in subsections:
                    if sub.get("content", "").strip():
                        return "standard"  # 标准结构

            # 检查section本身是否有heading作为内容
            heading = section.get("heading", "")
            if heading and len(heading) > 20:  # 标题较长可能包含内容
                has_content_in_sections = True

        if has_subsections:
            return "mixed"  # 混合结构
        elif has_content_in_sections:
            return "flat"  # 扁平结构
        else:
            return "simple"  # 简单结构

    # =========================
    # 各种结构的分块方法
    # =========================

    def _chunk_standard_structure(self, doc: Dict, doc_id: str) -> List[Dict]:
        """
        处理标准结构：sections -> subsections -> content
        """
        chunks = []

        for sec_idx, section in enumerate(doc.get("sections", [])):
            section_title = section.get("heading", "")

            for sub_idx, subsection in enumerate(section.get("subsections", [])):
                subsection_title = subsection.get("heading", "")
                content = subsection.get("content", "").strip()

                if not content:
                    continue

                # 对每个subsection的content进行分块
                sub_chunks = self._chunk_text(content)

                for chunk_idx, chunk_text in enumerate(sub_chunks):
                    chunks.append({
                        "id": f"{doc_id}_{sec_idx}_{sub_idx}_{chunk_idx}",
                        "doc_id": doc_id,
                        "content": chunk_text,
                        "section": section_title,
                        "subsection": subsection_title,
                        "chunk_index": chunk_idx,
                        "total_chunks": len(sub_chunks),
                        "structure_type": "subsection_content",
                        "tcm_features": self._extract_tcm_features(chunk_text)
                    })

        return chunks

    def _chunk_flat_structure(self, doc: Dict, doc_id: str) -> List[Dict]:
        """
        处理扁平结构：只有sections，内容在heading中
        """
        chunks = []
        sections = doc.get("sections", [])

        # 将sections的heading作为内容
        content_parts = []

        for sec_idx, section in enumerate(sections):
            heading = section.get("heading", "").strip()
            if heading:
                content_parts.append(heading)

        # 将所有heading合并为大文本
        full_text = "\n".join(content_parts)

        if full_text.strip():
            # 对整个文档进行分块
            text_chunks = self._chunk_text(full_text)

            for chunk_idx, chunk_text in enumerate(text_chunks):
                chunks.append({
                    "id": f"{doc_id}_flat_{chunk_idx}",
                    "doc_id": doc_id,
                    "content": chunk_text,
                    "section": "全文",
                    "subsection": "",
                    "chunk_index": chunk_idx,
                    "total_chunks": len(text_chunks),
                    "structure_type": "flat_content",
                    "tcm_features": self._extract_tcm_features(chunk_text)
                })

        return chunks

    def _chunk_mixed_structure(self, doc: Dict, doc_id: str) -> List[Dict]:
        """
        处理混合结构：部分有subsections，部分没有
        """
        chunks = []

        for sec_idx, section in enumerate(doc.get("sections", [])):
            section_title = section.get("heading", "")
            subsections = section.get("subsections", [])

            if subsections:
                # 处理有subsections的部分
                for sub_idx, subsection in enumerate(subsections):
                    subsection_title = subsection.get("heading", "")
                    content = subsection.get("content", "").strip()

                    if content:
                        sub_chunks = self._chunk_text(content)

                        for chunk_idx, chunk_text in enumerate(sub_chunks):
                            chunks.append({
                                "id": f"{doc_id}_{sec_idx}_{sub_idx}_{chunk_idx}",
                                "doc_id": doc_id,
                                "content": chunk_text,
                                "section": section_title,
                                "subsection": subsection_title,
                                "chunk_index": chunk_idx,
                                "total_chunks": len(sub_chunks),
                                "structure_type": "subsection_content",
                                "tcm_features": self._extract_tcm_features(chunk_text)
                            })
            else:
                # 处理没有subsections的部分（heading作为内容）
                heading = section.get("heading", "").strip()
                if heading and len(heading) > 10:  # 过滤过短的heading
                    heading_chunks = self._chunk_text(heading)

                    for chunk_idx, chunk_text in enumerate(heading_chunks):
                        chunks.append({
                            "id": f"{doc_id}_{sec_idx}_heading_{chunk_idx}",
                            "doc_id": doc_id,
                            "content": chunk_text,
                            "section": section_title,
                            "subsection": "",
                            "chunk_index": chunk_idx,
                            "total_chunks": len(heading_chunks),
                            "structure_type": "section_heading",
                            "tcm_features": self._extract_tcm_features(chunk_text)
                        })

        return chunks

    def _chunk_simple_structure(self, doc: Dict, doc_id: str) -> List[Dict]:
        """
        处理简单结构：没有sections，只有title和author
        """
        chunks = []

        # 组合title和author作为内容
        title = doc.get("title", "")
        author = doc.get("author", "")

        content_parts = []
        if title:
            content_parts.append(title)
        if author and isinstance(author, str) and len(author) > 10:
            content_parts.append(author)

        full_text = "\n".join(content_parts)

        if full_text.strip():
            text_chunks = self._chunk_text(full_text)

            for chunk_idx, chunk_text in enumerate(text_chunks):
                chunks.append({
                    "id": f"{doc_id}_simple_{chunk_idx}",
                    "doc_id": doc_id,
                    "content": chunk_text,
                    "section": "全文",
                    "subsection": "",
                    "chunk_index": chunk_idx,
                    "total_chunks": len(text_chunks),
                    "structure_type": "simple_content",
                    "tcm_features": self._extract_tcm_features(chunk_text)
                })

        return chunks

    # =========================
    # 核心分块逻辑
    # =========================

    def _chunk_text(self, text: str) -> List[str]:
        """
        通用文本分块逻辑
        """
        if not text.strip():
            return []

        # 先按段落分割
        paragraphs = [p.strip() for p in text.split('\n') if p.strip()]

        chunks = []
        current_chunk = ""

        for paragraph in paragraphs:
            # 如果当前chunk加上这个段落不超过chunk_size，就添加
            if len(current_chunk) + len(paragraph) + 1 <= self.chunk_size:
                if current_chunk:
                    current_chunk += "\n" + paragraph
                else:
                    current_chunk = paragraph
            else:
                # 当前chunk已满，保存并开始新的chunk
                if current_chunk:
                    chunks.append(current_chunk)

                # 如果段落本身就很长，需要进一步分割
                if len(paragraph) > self.chunk_size:
                    # 对长段落进行句子级分割
                    sentences = self._split_sentences(paragraph)
                    current_chunk = ""

                    for sent in sentences:
                        if len(current_chunk) + len(sent) + 1 <= self.chunk_size:
                            if current_chunk:
                                current_chunk += sent
                            else:
                                current_chunk = sent
                        else:
                            if current_chunk:
                                chunks.append(current_chunk)
                            current_chunk = sent
                else:
                    current_chunk = paragraph

        # 添加最后一个chunk
        if current_chunk:
            chunks.append(current_chunk)

        # 应用overlap（如果有）
        if self.overlap > 0 and len(chunks) > 1:
            chunks = self._apply_overlap(chunks)

        return chunks

    def _split_sentences(self, text: str) -> List[str]:
        """按中文句子切分"""
        parts = re.split(r'(?<=[。！？；])', text)
        return [p.strip() for p in parts if p.strip()]

    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        """应用overlap"""
        overlapped_chunks = []

        for i in range(len(chunks)):
            if i == 0:
                overlapped_chunks.append(chunks[i])
            else:
                # 取前一个chunk的最后overlap个字符
                prev_chunk = chunks[i - 1]
                overlap_text = prev_chunk[-self.overlap:] if len(prev_chunk) > self.overlap else prev_chunk
                overlapped_chunks.append(overlap_text + chunks[i])

        return overlapped_chunks

    # =========================
    # 中医特征提取
    # =========================

    def _extract_tcm_features(self, text: str) -> Dict:
        """提取中医特征"""
        features = {
            "has_prescription": bool(re.search(r'方[：:]|组成[：:]|药[：:]|^\s*[^\n]{2,10}\d+g', text)),
            "has_symptoms": bool(re.search(r'症状[：:]|表现[：:]|证候|主治|主诉', text)),
            "has_diagnosis": bool(re.search(r'辨证|病机|诊断|证属', text)),
            "has_formula": bool(re.search(r'\d+g.*\d+g', text)),  # 检测处方格式
            "keywords": self._extract_keywords(text),
        }
        return features

    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词"""
        keywords = [
            "气血", "阴阳", "脏腑", "肺", "脾", "肾", "肝", "心",
            "风寒", "风热", "痰湿", "虚证", "实证", "寒热", "虚实",
            "咳嗽", "喘", "发热", "自汗", "盗汗", "痰", "瘀", "痛"
        ]
        return [kw for kw in keywords if kw in text]


# =========================
# 测试函数
# =========================

def test_chunker():
    """测试分块器"""
    chunker = TCMChunker(chunk_size=300, overlap=50)

    # 测试不同结构的文档
    test_docs = [
        {
            "id": "test_standard",
            "title": "标准结构测试",
            "author": "测试作者",
            "sections": [
                {
                    "heading": "章节1",
                    "subsections": [
                        {
                            "heading": "子节1.1",
                            "content": "这是一个测试内容。" * 50
                        }
                    ]
                }
            ]
        },
        {
            "id": "test_flat",
            "title": "扁平结构测试",
            "author": "测试作者",
            "sections": [
                {"heading": "第一节 气血理论：" + "气血为人身之本。" * 10},
                {"heading": "第二节 阴阳学说：" + "阴阳者，天地之道也。" * 10}
            ]
        }
    ]

    for doc in test_docs:
        print(f"\n{'=' * 50}")
        print(f"测试文档: {doc['id']}")
        print(f"{'=' * 50}")

        chunks = chunker.chunk_tcm_document(doc)
        print(f"生成 {len(chunks)} 个chunks")

        for i, chunk in enumerate(chunks[:3]):  # 只显示前3个
            print(f"\nChunk {i + 1}:")
            print(f"  结构类型: {chunk.get('structure_type', 'unknown')}")
            print(f"  章节: {chunk.get('section', '')}")
            print(f"  子节: {chunk.get('subsection', '')}")
            print(f"  内容预览: {chunk['content'][:100]}...")
            print(f"  长度: {len(chunk['content'])} 字符")


if __name__ == "__main__":
    test_chunker()