# preprocessing/text_cleaner.py

import re
from typing import List


class TextCleaner:
    """
    中医文本清洗器
    只负责：去噪、规范化
    不负责：分块、embedding、数据库
    """

    def __init__(self):
        # 常见噪音正则
        self.noise_patterns = [
            r"DOI[:：]\s*\S+",
            r"基金项目[:：].*",
            r"通讯作者[:：].*",
            r"参考文献",
            r"References",
            r"^\[\d+\]$",          # 单独一行的 [1]
        ]

    def clean_text(self, text: str) -> str:
        """
        主清洗入口
        """
        text = self._normalize(text)
        text = self._remove_noise_lines(text)
        text = self._merge_short_lines(text)
        return text.strip()

    def _normalize(self, text: str) -> str:
        """
        统一符号、空白
        """
        text = text.replace("\r\n", "\n")
        text = text.replace("\u3000", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text

    def _remove_noise_lines(self, text: str) -> str:
        """
        删除明显噪音行
        """
        cleaned_lines: List[str] = []

        for line in text.split("\n"):
            line_strip = line.strip()
            if not line_strip:
                cleaned_lines.append("")
                continue

            if any(re.search(pat, line_strip, re.IGNORECASE)
                   for pat in self.noise_patterns):
                continue

            cleaned_lines.append(line_strip)

        return "\n".join(cleaned_lines)

    def _merge_short_lines(self, text: str) -> str:
        """
        合并明显被 OCR 打断的短行
        """
        lines = text.split("\n")
        merged = []
        buffer = ""

        for line in lines:
            if len(line) < 15 and not line.endswith(("。", "；", "：")):
                buffer += line
            else:
                if buffer:
                    merged.append(buffer + line)
                    buffer = ""
                else:
                    merged.append(line)

        if buffer:
            merged.append(buffer)

        return "\n".join(merged)
