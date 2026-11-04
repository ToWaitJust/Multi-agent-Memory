"""程序化 GT 生成器（02 §4.3 / 03 §6）。

GT = 覆盖子任务依赖 ∩ 不超预算 ∩ 排除隐私/冲突项，程序化生成，零人工编造。
合成场景（long_horizon）构造时即标注 gt（gt_is_programmatic=True）；
真实场景无显式 GT 时，build_gt_from_graph 用结构可达性作 GT 代理（诚实标注 proxy）。

另含评估指标（recall@K / MRR / nDCG / ceiling），K≈|relevant| 口径（旧工程纪律）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]  # v2/
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from scheduler.models import GraphEdge, GraphNode, MemoryItem  # noqa: E402
from scheduler.shared_pool import SharedMemoryPool  # noqa: E402


def build_gt_from_episode(episode: dict) -> Set[str]:
    """合成场景：GT 已由 episode 构造时程序化标注。"""
    return set(episode["gt"])


def build_gt_from_graph(mapping, query_node_id: str, depth: int = 2,
                        keep: str = "latest") -> Set[str]:
    """通用 GT 代理：沿 query node 入边递归 depth 层 → 可达 node 的 owner 的全部 memory，
    排除 privacy_flag，每个 conflict_group 仅保留最新（keep='latest'）或最高 importance。

    诚实边界：真实场景无显式 GT 时使用，属 proxy，须在论文 Scope 注明。
    """
    pool: SharedMemoryPool = mapping.pool
    # 收集可达 node 的 owner_agent
    reachable_owners = set()

    def _walk(nid, d):
        for e in mapping.edges:  # 入边：e.dst == nid → e.src 是上游
            if e.dst == nid and d > 0:
                reachable_owners.add(e.src)
                _walk(e.src, d - 1)

    _walk(query_node_id, depth)
    # owner 映射：node 的 owner_agent
    node_owner = {n.node_id: n.owner_agent for n in mapping.nodes}
    owners = {node_owner.get(nid) for nid in reachable_owners if node_owner.get(nid)}

    cand = [m for m in pool.all_items()
            if m.owner_agent in owners and not m.privacy_flag]
    # 冲突去重：同 conflict_group 仅留最新/最高
    seen_group: Dict[str, MemoryItem] = {}
    out: List[MemoryItem] = []
    for m in cand:
        grp = getattr(m, "conflict_group", None)
        if grp is None:
            out.append(m)
            continue
        if grp not in seen_group:
            seen_group[grp] = m
        else:
            prev = seen_group[grp]
            if keep == "latest" and m.timestamp > prev.timestamp:
                seen_group[grp] = m
            elif keep == "importance" and m.importance > prev.importance:
                seen_group[grp] = m
    out.extend(seen_group.values())
    return {m.mem_id for m in out}


def evaluate(selected_ids: List[str], gt: Set[str], K: int) -> dict:
    """K≈|relevant| 口径评估。"""
    gt = set(gt)
    hit = [mid for mid in selected_ids if mid in gt]
    recall = len(hit) / max(1, len(gt))
    mrr = 0.0
    for rank, mid in enumerate(selected_ids, 1):
        if mid in gt:
            mrr = 1.0 / rank
            break
    dcg = sum(1.0 / np.log2(rank + 1)
              for rank, mid in enumerate(selected_ids, 1) if mid in gt)
    idcg = sum(1.0 / np.log2(rank + 1)
               for rank in range(1, min(len(gt), K) + 1))
    ndcg = dcg / max(1e-9, idcg)
    ceiling = min(1.0, K / max(1, len(gt)))
    return {"recall": recall, "mrr": mrr, "ndcg": ndcg,
            "hit": len(hit), "gt_size": len(gt), "ceiling": ceiling,
            "selected": len(selected_ids)}
