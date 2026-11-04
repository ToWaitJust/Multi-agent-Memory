"""轻量记忆图：node/edge 邻接 + 懒算 node embedding。

依据 03 §4 / event_loader 三层映射：节点 = Thread/Ticket，边 typed 且参与计算
（subscribes/references/derives_from/depends_on/similar_to），边强度静态。
自身不作为源（选源时排除 node_id 自身）。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from scheduler.models import GraphEdge, GraphNode  # noqa: E402


class MemoryGraph:
    def __init__(self, nodes: List[GraphNode], edges: List[GraphEdge],
                 embedder=None, dim: int = 1024):
        self.nodes = {n.node_id: n for n in nodes}
        self._in: Dict[str, List[GraphEdge]] = {}
        for e in edges:
            self._in.setdefault(e.dst, []).append(e)
        self._embedder = embedder
        self._dim = dim
        self._node_emb: Dict[str, np.ndarray] = {}

    def in_neighbors(self, node_id: str, depth: int = 1) -> List[Tuple[str, float]]:
        """沿入边取邻居（含强度）。depth>1 递归。"""
        if depth <= 0:
            return []
        out: List[Tuple[str, float]] = []
        for e in self._in.get(node_id, []):
            out.append((e.src, e.strength))
            if depth > 1:
                out.extend(self.in_neighbors(e.src, depth - 1))
        return out

    def node_embedding(self, node_id: str) -> np.ndarray:
        """懒算 + 缓存 node topic embedding；无 embedder 时确定性 fallback。"""
        if node_id in self._node_emb:
            return self._node_emb[node_id]
        node = self.nodes.get(node_id)
        if node is None:
            return np.zeros(self._dim, dtype=np.float32)
        emb = None
        if self._embedder is not None and node.topic:
            try:
                emb = self._embedder.embed_one(node.topic)
            except Exception:
                emb = None
        if emb is None:
            rng = np.random.RandomState(abs(hash(node_id)) % (2 ** 32))
            emb = rng.randn(self._dim).astype(np.float32)
        emb = np.asarray(emb, dtype=np.float32)
        self._node_emb[node_id] = emb
        return emb
