"""faiss 向量索引（全池粗召回用）+ 范围内精确余弦。

纪律（旧工程）：范围内用精确余弦召回，不能用全池 faiss（会静默丢范围内条目）。
faiss 仅用于"从大池粗召回候选"这一步。
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


class FaissIndex:
    def __init__(self, dim: int):
        import faiss
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # 内积；向量已归一化 == 余弦
        self._ids: List[str] = []

    def build(self, vectors: np.ndarray, ids: List[str]) -> None:
        v = vectors.astype(np.float32)
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
        self.index.add(v)
        self._ids.extend(ids)

    def search(self, query: np.ndarray, topk: int) -> List[Tuple[str, float]]:
        q = query.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-12)
        scores, idx = self.index.search(q.reshape(1, -1), topk)
        return [(self._ids[i], float(scores[0][k]))
                for k, i in enumerate(idx[0]) if i >= 0]


def exact_cosine(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """范围内精确余弦（不用全池 faiss，避免静默丢范围内条目）。"""
    m = matrix.astype(np.float32)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    q = query.astype(np.float32)
    q = q / (np.linalg.norm(q) + 1e-12)
    return m @ q
