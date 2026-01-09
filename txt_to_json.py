# preprocessing/txt_to_json.py

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from preprocessing.text_cleaner import TextCleaner


class TxtToJsonConverter:
    """
    将中医 txt 文档（吴银根体）转换为结构化 json
    """

    def __init__(self):
        self.cleaner = TextCleaner()

        # 一级标题（如：学术思想）
        self.level1_pattern = re.compile(r"^[^\d\s].{0,20}$")

        # 二级标题：1．XXX / 1.XXX / 1、XXX
        self.level2_pattern = re.compile(r"^\d+[．\.、]\s*(.+)$")

    def convert(self, txt_path: Path, output_path: Path):
        raw_text = txt_path.read_text(encoding="utf-8", errors="ignore")
        clean_text = self.cleaner.clean_text(raw_text)

        document = self._parse_document(clean_text)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    # =========================
    # 核心解析逻辑
    # =========================

    def _parse_document(self, text: str) -> Dict:
        lines = [line.strip() for line in text.split("\n") if line.strip()]

        title, author, start_idx = self._parse_title_and_author(lines)

        sections = []
        current_section = None
        current_subsection = None

        for line in lines[start_idx:]:
            # 一级标题
            if self._is_level1_heading(line):
                if current_section:
                    self._flush_subsection(current_section, current_subsection)
                    sections.append(current_section)

                current_section = {
                    "heading": line,
                    "subsections": []
                }
                current_subsection = None
                continue

            # 二级标题
            level2_match = self.level2_pattern.match(line)
            if level2_match and current_section:
                self._flush_subsection(current_section, current_subsection)

                current_subsection = {
                    "heading": level2_match.group(1).strip(),
                    "content": []
                }
                continue

            # 正文内容
            if current_subsection:
                current_subsection["content"].append(line)

        # 收尾
        if current_section:
            self._flush_subsection(current_section, current_subsection)
            sections.append(current_section)

        return {
            "title": title,
            "author": author,
            "sections": sections
        }

    # =========================
    # 辅助函数
    # =========================

    def _parse_title_and_author(self, lines: List[str]) -> (Optional[str], Optional[str], int):
        """
        解析文档开头的书名和作者
        """
        title = None
        author = None
        start_idx = 0

        for i in range(min(5, len(lines))):
            if "——" in lines[i]:
                parts = lines[i].split("——")
                if len(parts) == 2:
                    title = parts[1].strip()
            if i + 1 < len(lines) and "学术经验" in lines[i]:
                title = lines[i].strip()

        # 常见作者模式
        for i in range(min(5, len(lines))):
            if re.search(r"[吴李张王赵钱孙周]", lines[i]) and "学术" not in lines[i]:
                author = lines[i].strip()
                break

        # 找到正文起始位置（通常是“学术思想”）
        for i, line in enumerate(lines):
            if "学术思想" in line:
                start_idx = i
                break

        return title, author, start_idx

    def _is_level1_heading(self, line: str) -> bool:
        """
        判断是否为一级标题
        """
        if len(line) > 20:
            return False
        if self.level2_pattern.match(line):
            return False
        return True

    def _flush_subsection(self, section: Dict, subsection: Optional[Dict]):
        if subsection and subsection["content"]:
            section["subsections"].append({
                "heading": subsection["heading"],
                "content": "\n".join(subsection["content"]).strip()
            })


if __name__ == "__main__":
    input_dir = Path("C:/Users/35786/Desktop/exp4/data/raw_txt")
    output_dir = Path("C:/Users/35786/Desktop/exp4/data/json")

    converter = TxtToJsonConverter()

    for txt_file in input_dir.glob("*.txt"):
        out_file = output_dir / (txt_file.stem + ".json")
        converter.convert(txt_file, out_file)
        print(f"✔ 转换完成: {txt_file.name}")
