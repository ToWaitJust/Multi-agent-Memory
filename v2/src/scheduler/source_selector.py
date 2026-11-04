"""Stage A 选源：图入边邻居 ∪ 语义 top-N。

src_score = λ·strength + (1−λ)·cos(topic_emb, query_emb)
λ 默认 0.0（D-068 实测纯语义最优，作为起点非结论）。
候选池 = 图邻域 ∪ 语义 top-N；自身不作为源；返回排序后候选源 agent id。
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from scheduler.config import LAMBDA_DEFAULT, SEMANTIC_TOPK, SELECTOR_DEPTH  # noqa: E402
from scheduler.graph import MemoryGraph  # noqa: E402
from infra.vector_index import exact_cosine  # noqa: E402


class SourceSelector:
    def __init__(self, graph: MemoryGraph, lam: float = LAMBDA_DEFAULT,
                 semantic_topk: int = SEMANTIC_TOPK, depth: int = SELECTOR_DEPTH):
        self.graph = graph
        self.lam = lam
        self.semantic_topk = semantic_topk
        self.depth = depth

    def select(self, query_emb: np.ndarray, node_id: Optional[str] = None) -> List[str]:
        q = np.asarray(query_emb, dtype=np.float32)
        graph_scores: Dict[str, float] = {}

        # 1. 图邻居（入边，depth）：用边强度作 strength
        if node_id and node_id in self.graph.nodes:
            for nid, strength in self.graph.in_neighbors(node_id, self.depth):
                if nid == node_id:
                    continue
                graph_scores[nid] = max(graph_scores.get(nid, 0.0), strength)

        # 2. 语义 top-N（全部 node，纯语义余弦）
        node_ids = list(self.graph.nodes.keys())
        if node_ids:
            node_embs = np.stack([self.graph.node_embedding(n) for n in node_ids])
            cos = exact_cosine(node_embs, q)
            order = np.argsort(-cos)[: self.semantic_topk]
            for k in order:
                nid = node_ids[int(k)]
                if nid == node_id:
                    continue
                graph_scores.setdefault(nid, 0.0)

        # 3. src_score = λ·strength + (1−λ)·cos
        cand = []
        for nid, strength in graph_scores.items():
            node_emb = self.graph.node_embedding(nid)
            denom = (np.linalg.norm(node_emb) * np.linalg.norm(q) + 1e-12)
            cosv = float(node_emb.dot(q) / denom)
            src_score = self.lam * strength + (1 - self.lam) * cosv
            cand.append((nid, src_score, self.graph.nodes[nid].owner_agent))

        # 4. 聚合到源 agent（同 owner 取最高 src_score）
        agent_best: Dict[str, Tuple[str, float]] = {}
        for nid, sscore, owner in cand:
            if owner not in agent_best or sscore > agent_best[owner][1]:
                agent_best[owner] = (nid, sscore)
        ranked = sorted(agent_best.items(), key=lambda kv: -kv[1][1])
        return [owner for owner, _ in ranked]
