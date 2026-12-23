"""检索层：把 notes/*.md 按二级标题切块，用 BM25 检索，返回可引用的编号。

语料只有几十块，BM25 不需要向量库和 API key，结果也可复现。
代价是只认字面：问题换了说法就可能检索不到，评测里专门统计了这种情况。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

NOTES_DIR = Path(__file__).parent / "notes"

# 问句里的套话。不去掉的话，“QLIKE 是什么”会匹配到任何标题带“是什么”的笔记
QUESTION_WORDS = re.compile(
    r"是什么|为什么|什么意思|什么|怎么样|怎么|如何|请问|解释一下|解释|吗|呢"
)


@dataclass(frozen=True)
class Chunk:
    id: str  # 例如 dm-test#2，回答里用 [dm-test#2] 引用
    title: str
    text: str


def tokenize(text: str) -> list[str]:
    """英文和数字按词切；中文没有空格，用相邻两个字（bigram）近似分词。"""
    text = QUESTION_WORDS.sub(" ", text.lower())
    tokens = re.findall(r"[a-z0-9]+", text)
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens += [run[i : i + 2] for i in range(len(run) - 1)] or [run]
    return tokens


def load_chunks(folder: Path = NOTES_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(folder.glob("*.md")):
        sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]
        for i, section in enumerate(sections, start=1):
            title, _, body = section.partition("\n")
            chunks.append(Chunk(f"{path.stem}#{i}", title.strip(), body.strip()))
    return chunks


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        # 标题重复一次，相当于给标题里的词加权
        self.counts = [Counter(tokenize(f"{c.title} {c.title} {c.text}")) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / max(len(chunks), 1)
        self.doc_freq = Counter(token for c in self.counts for token in c)

    def _idf(self, token: str) -> float:
        df = self.doc_freq[token]
        return math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        tokens = set(tokenize(query))
        scored = []
        for chunk, counts, length in zip(self.chunks, self.counts, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            score = sum(
                self._idf(t) * counts[t] * (self.k1 + 1) / (counts[t] + norm)
                for t in tokens
                if t in counts
            )
            if score > 0:
                scored.append((chunk, score))
        return sorted(scored, key=lambda pair: -pair[1])[:k]


@lru_cache(maxsize=1)
def default_index() -> BM25:
    return BM25(load_chunks())
