"""MemoryScheduler：四阶段编排（A 选源 → B 打分 → C 配额 → D 驱逐）。

流水线：embedding query → 选源 → 取记忆 → 硬约束过滤（privacy 前置，决策3）
→ 打分 → 配额/驱逐 → diagnostics 强制落盘（D-067 审计纪律）。
"""
from __future__ import annotations

import os
import sys
import time
from typing import List, Optional

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from scheduler.models import MemoryItem, QueryContext, ScheduleDecision  # noqa: E402
from scheduler.shared_pool import SharedMemoryPool  # noqa: E402
from scheduler.graph import MemoryGraph  # noqa: E402
from scheduler.source_selector import SourceSelector  # noqa: E402
from scheduler.scorer import HybridScorer  # noqa: E402
from scheduler.budget import BudgetController  # noqa: E402
from scheduler.conflict import mine_conflict_groups, conflict_stale_ids  # noqa: E402
from infra.cost_probe import CostProbe  # noqa: E402


class MemoryScheduler:
    def __init__(self, pool: SharedMemoryPool, graph: MemoryGraph, embedder,
                 scorer: Optional[HybridScorer] = None,
                 selector: Optional[SourceSelector] = None,
                 budget: Optional[BudgetController] = None,
                 conflict_threshold: Optional[float] = None):
        """conflict_threshold: None=关闭冲突感知（向后兼容）；float=启用 H4 硬规则
        （同 owner 内容余弦≥阈值成组，组内新鲜优先硬过滤，02 v3.0 §5.5）。"""
        self.pool = pool
        self.graph = graph
        self.embedder = embedder
        self.scorer = scorer or HybridScorer()
        self.selector = selector or SourceSelector(graph)
        self.budget = budget or BudgetController()
        self.conflict_threshold = conflict_threshold
        self.cost_probe = CostProbe("scheduler")

    def schedule(self, qctx: QueryContext) -> ScheduleDecision:
        probe = self.cost_probe
        t_all = time.perf_counter()
        query_emb = np.asarray(self.embedder.embed_one(qctx.query), np.float32)

        # A. 选源（L0：图邻域 + 语义 topN，≈0 成本层）
        probe.add_gate_lookup(1)
        sources = self.selector.select(query_emb, qctx.node_id)

        # 取记忆（有源则按源取，无源退回全池）
        cand = self.pool.fetch(sources) if sources else self.pool.all_items()

        # 硬约束过滤（决策3：privacy 是给定前置条件，不过滤打分）
        cand = [m for m in cand if not m.privacy_flag]

        # 冲突组硬过滤（H4，02 v3.0 §5.5）：组内旧版本打分前即出局——
        # 语义不可分的新旧对，旧版不可能胜出，提前滤掉省 L1 打分成本
        conflict_diag = {}
        if self.conflict_threshold is not None and len(cand) >= 2:
            groups, conflict_diag = mine_conflict_groups(
                cand, threshold=self.conflict_threshold, probe=probe)
            stale = conflict_stale_ids(groups)
            if stale:
                cand = [m for m in cand if m.mem_id not in stale]
            conflict_diag["n_stale_filtered"] = len(stale)
            conflict_diag["n_before"] = conflict_diag.get("n_pairs_checked", 0)

        # 源置信度：仅对 top-k 选中源，用其「与 query 最相关记忆的最大余弦」作偏置强度
        # （更语义驱动、更贴合 D5 的源偏置语义；未进 top-k 的源不偏置，避免噪声放大）
        source_conf = {}
        top_k = max(1, min(3, len(sources)))
        for agent in sources[:top_k]:
            mems = self.pool.by_owner(agent)
            if not mems:
                continue
            cos = []
            for m in mems:
                if m.embedding is None:
                    continue
                a = np.asarray(m.embedding, np.float32)
                denom = np.linalg.norm(a) * np.linalg.norm(query_emb) + 1e-12
                cos.append(float(a.dot(query_emb) / denom))
            if cos:
                source_conf[agent] = float(max(cos))  # 该源最相关记忆的匹配度

        # B. 打分（α·item先验 + β·源置信度；MLP 训练后融合条件化）
        self.scorer.set_query(query_emb)
        self.scorer.set_source_conf(source_conf)
        probe.add_scoring(len(cand))  # L1 确定性打分计量
        scored = [(m, self.scorer.score(m, qctx)) for m in cand]

        # C. 配额 + D. 驱逐
        dec = self.budget.allocate(scored, qctx.budget, query_emb)
        probe.add_fill_step(len(dec.injected) + len(dec.evicted))  # L3 装填/驱逐计量
        dec.selected_sources = sources
        dec.diagnostics.update({
            "lambda": self.selector.lam,
            "n_sources": len(sources),
            "n_candidates_after_filter": len(cand),
            "cost": probe.to_dict(),   # D-067 审计：成本账本随决策落盘
        })
        if conflict_diag:
            dec.diagnostics["conflict"] = conflict_diag  # 判据值+过滤量强制暴露（D-067）
        probe.stop_timer()
        return dec

    def feedback(self, decision: ScheduleDecision, reward: int) -> None:
        """bandit ±1 一步更新（占位：仅条件化维；M3 接真实反馈回路）。
        当前诚实标记：反馈回路在 M3 实现，此处仅记录到 diagnostics 供审计。
        """
        decision.diagnostics["feedback_reward"] = reward
