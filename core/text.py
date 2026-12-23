"""共享轻量文本分词：中文按字/二元组，英文/数字按词与子词。

从 assistant.runtime 迁出，供 cognitive 记忆读取层与 assistant 共同依赖；
本模块不依赖任何业务模块，保持迁移前的分词结果逐项一致。
"""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+(?:[.\-][a-zA-Z0-9_]+)*|[\u4e00-\u9fff]")
_STOP_BIGRAMS = {"什么", "怎么", "是什", "么是", "一下", "这个", "那个", "我们", "你们", "可以", "是否", "有没", "没有"}


def tokenize(text: str) -> set[str]:
    """轻量中文检索分词：英文/数字按词，汉字按二元组。"""
    raw = _TOKEN_RE.findall((text or "").lower())
    tokens: set[str] = set()
    cjk_run: list[str] = []
    for t in raw + [""]:
        if len(t) == 1 and "\u4e00" <= t <= "\u9fff":
            cjk_run.append(t)
            continue
        if cjk_run:
            for ch in cjk_run:
                tokens.add(ch)
            for a, b in zip(cjk_run, cjk_run[1:]):
                bg = a + b
                if bg not in _STOP_BIGRAMS:
                    tokens.add(bg)
            cjk_run = []
        if t:
            tokens.add(t)
            for part in re.split(r"[._\-]", t):
                if len(part) >= 2 or part.isdigit():
                    tokens.add(part)
    return tokens