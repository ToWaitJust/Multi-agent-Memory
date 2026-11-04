"""MemoryScheduler：四阶段编排（A 选源 → B 打分 → C 配额 → D 驱逐）。

流水线：embedding query → 选源 → 取记忆 → 硬约束过滤（privacy 前置，决策3）
→ 打分 → 配额/驱逐 → diagnostics 强制落盘（D-067 审计纪律）。
"""
from __future__ import annotations

import os
import sys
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


class MemoryScheduler:
    def __init__(self, pool: SharedMemoryPool, graph: MemoryGraph, embedder,
                 scorer: Optional[HybridScorer] = None,
                 selector: Optional[SourceSelector] = None,
                 budget: Optional[BudgetController] = None):
        self.pool = pool
        self.graph = graph
        self.embedder = embedder
        self.scorer = scorer or HybridScorer()
        self.selector = selector or SourceSelector(graph)
        self.budget = budget or BudgetController()

    def schedule(self, qctx: QueryContext) -> ScheduleDecision:
        query_emb = np.asarray(self.embedder.embed_one(qctx.query), np.float32)

        # A. 选源
        sources = self.selector.select(query_emb, qctx.node_id)

        # 取记忆（有源则按源取，无源退回全池）
        cand = self.pool.fetch(sources) if sources else self.pool.all_items()

        # 硬约束过滤（决策3：privacy 是给定前置条件，不过滤打分）
        cand = [m for m in cand if not m.privacy_flag]

        # B. 打分（α·prior ± β·mlp）
        self.scorer.set_query(query_emb)
        scored = [(m, self.scorer.score(m, qctx)) for m in cand]

        # C. 配额 + D. 驱逐
        dec = self.budget.allocate(scored, qctx.budget, query_emb)
        dec.selected_sources = sources
        dec.diagnostics.update({
            "lambda": self.selector.lam,
            "n_sources": len(sources),
            "n_candidates_after_filter": len(cand),
        })
        return dec

    def feedback(self, decision: ScheduleDecision, reward: int) -> None:
        """bandit ±1 一步更新（占位：仅条件化维；M3 接真实反馈回路）。
        当前诚实标记：反馈回路在 M3 实现，此处仅记录到 diagnostics 供审计。
        """
        decision.diagnostics["feedback_reward"] = reward
