"""冲突组感知（H4，02 v3.0 §5.5 的模块化落地，2026-11-06 长程模式）。

职责（单一，可独立测试）：
1. mine_conflict_groups：从候选记忆中程序化挖掘「同主题多版本」组
   （同 owner + 内容余弦 ≥ 阈值 → 连通分量，组内按 timestamp 旧→新排序）。
2. conflict_stale_ids：给出应被硬过滤出局的「组内旧版本」集合
   （|S∩g|≤1 且组内新鲜优先，硬约束走过滤不走打分——继承多维约束铁律）。

参数出生证明（02 v3.0 §5.8）：
- threshold=0.85 → 身份 C 标定量：exp_hard_exam 在真实语料（Zenith 150 + ThalX 82）
  实测多版本对集中出现在 cos≥0.85（17 组/32 对），判据值随决策落盘 diagnostics 审计；
- policy="freshness" → 身份 D 设计常量：组内新鲜优先（H4 硬规则版），验证有增量后
  升级可学习门控（γ 权重位已预留）。

诚实边界：语义相似近 1 的新旧版本对，纯语义不可分——本模块的价值前提正是
「time 是该场景唯一可用的判定信号」（exp_hard_exam 已机制级验证）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


@dataclass
class ConflictGroup:
    group_id: str
    member_ids: List[str]          # 旧 → 新
    newest_id: str


def _ts_key(item) -> Tuple[str, int]:
    """时间排序键：日期字符串 + 序号兜底（同日按语料追加序，诚实 tie-break）。"""
    return (str(getattr(item, "timestamp", "") or ""), int(getattr(item, "_seq", 0) or 0))


def mine_conflict_groups(items: Sequence, threshold: float = 0.85,
                         probe=None) -> Tuple[List[ConflictGroup], Dict]:
    """挖掘同 owner 且内容余弦 ≥ threshold 的连通分量。

    items: 需具备 .mem_id / .content / .timestamp / .owner_agent / .embedding
    probe: 可选 CostProbe，成对相似度计算如实计量。
    返回 (groups, diagnostics)；diagnostics 含判据值（D-067 审计纪律）。
    """
    n = len(items)
    idx_of = {it.mem_id: i for i, it in enumerate(items)}
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_pairs = 0
    pair_hits: List[Tuple[float, int, int]] = []
    for i in range(n):
        ei = items[i].embedding
        if ei is None:
            continue
        ei = np.asarray(ei, np.float32)
        for j in range(i + 1, n):
            if items[i].owner_agent != items[j].owner_agent:
                continue
            ej = items[j].embedding
            if ej is None:
                continue
            ej = np.asarray(ej, np.float32)
            cos = float(ei.dot(ej) / (np.linalg.norm(ei) * np.linalg.norm(ej) + 1e-12))
            n_pairs += 1
            if probe is not None:
                probe.add_conflict_checks(1)
            if cos >= threshold:
                pair_hits.append((cos, i, j))
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)

    groups: List[ConflictGroup] = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        ordered = sorted(members, key=lambda k: _ts_key(items[k]))  # 旧 → 新
        gid = items[ordered[0]].mem_id
        groups.append(ConflictGroup(
            group_id=gid,
            member_ids=[items[k].mem_id for k in ordered],
            newest_id=items[ordered[-1]].mem_id,
        ))
    groups.sort(key=lambda g: -max((c for c, i, j in pair_hits
                                    if items[i].mem_id in g.member_ids), default=0.0))
    diag = {
        "threshold": threshold,          # 判据值强制暴露（D-067）
        "n_pairs_checked": n_pairs,
        "n_pairs_hit": len(pair_hits),
        "n_groups": len(groups),
        "policy": "freshness",
        "policy_identity": "D-设计常量(γ预留可学习位)",
        "threshold_identity": "C-标定量(真实语料0.85+,见exp_hard_exam)",
    }
    return groups, diag


def conflict_stale_ids(groups: Iterable[ConflictGroup]) -> Set[str]:
    """应被硬过滤出局的组内旧版本（每组保留最新一个，|S∩g|≤1 的过滤式实现）。"""
    stale: Set[str] = set()
    for g in groups:
        for mid in g.member_ids:
            if mid != g.newest_id:
                stale.add(mid)
    return stale
