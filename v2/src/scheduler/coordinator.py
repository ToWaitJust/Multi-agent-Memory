"""MemoryScheduler：渐进式披露四层编排（02 v3.0 §5.4 L0-L3）。

管线（每层独立方法 + 独立成本计量 + 独立 diagnostics，D-067 审计纪律）：
- L0 来源级粗筛（≈0 成本层）：图邻域 + 语义 topN 选源，只查表/图遍历，
  不逐条打分（source_conf 的逐条余弦归 L1 计量——账本诚实）。
- L1 确定性打分：条目余弦 + source_conf 偏置 + 冲突组硬过滤（H4，
  打分前滤旧版省 L1 成本）。
- L2 LLM 精评（预算控制的核心层）：只对 L1 高分小批量调用外部
  llm_refine_fn；未注入 = 跳过并如实标注 skipped（不假装算过）。
- L3 greedy 装填 + 驱逐：λ 对偶性价比装填（budget.LambdaDual）。

兼容性：构造签名与旧版完全一致（新增参数均有默认值），旧调用零改动。
"""
from __future__ import annotations

import os
import sys
import time
from typing import Callable, List, Optional, Tuple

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
                 conflict_threshold: Optional[float] = None,
                 llm_refine_fn: Optional[Callable[[List[MemoryItem], QueryContext],
                                                  List[Tuple[str, float]]]] = None,
                 l2_topk: int = 8):
        """conflict_threshold: None=关闭冲突感知（向后兼容）；float=启用 H4 硬规则
        （同 owner 内容余弦≥阈值成组，组内新鲜优先硬过滤，02 v3.0 §5.5）。

        llm_refine_fn: L2 精评回调 (candidates, qctx) -> [(mem_id, llm_score)]。
        None = 无 L2 层（跳过并如实标注，绝不假装精评过）。参数身份 D。
        l2_topk: 送入 L2 的候选上限（预算直接控制这里，§5.4 D 节）。身份 D。
        """
        self.pool = pool
        self.graph = graph
        self.embedder = embedder
        self.scorer = scorer or HybridScorer()
        self.selector = selector or SourceSelector(graph)
        self.budget = budget or BudgetController()
        self.conflict_threshold = conflict_threshold
        self.llm_refine_fn = llm_refine_fn
        self.l2_topk = l2_topk
        self.cost_probe = CostProbe("scheduler")

    # ------------------------------------------------------------------ L0
    def _l0_gate(self, query_emb: np.ndarray, qctx: QueryContext,
                 probe: CostProbe) -> Tuple[List[str], dict]:
        """L0 来源级粗筛（≈0 成本层）：选源只做查表/图遍历/少量向量运算。"""
        probe.add_gate_lookup(1)
        sources = self.selector.select(query_emb, qctx.node_id)
        return sources, {"n_sources": len(sources)}

    # ------------------------------------------------------------------ L1
    def _l1_score(self, sources: List[str], query_emb: np.ndarray,
                  qctx: QueryContext, probe: CostProbe) -> List[Tuple[MemoryItem, float]]:
        """L1 确定性打分：取记忆 → privacy 硬过滤 → 冲突组过滤 → 逐条打分
        （含 source_conf 的逐条余弦——L0 层名义上做、账本记在 L1，诚实计量）。"""
        cand = self.pool.fetch(sources) if sources else self.pool.all_items()
        # 硬约束过滤（决策3：privacy 是给定前置条件，不过滤打分）
        cand = [m for m in cand if not m.privacy_flag]

        # 冲突组硬过滤（H4，§5.5）：旧版本打分前出局，直接省 L1 成本
        conflict_diag = {}
        if self.conflict_threshold is not None and len(cand) >= 2:
            groups, cdiag = mine_conflict_groups(
                cand, threshold=self.conflict_threshold, probe=probe)
            stale = conflict_stale_ids(groups)
            if stale:
                cand = [m for m in cand if m.mem_id not in stale]
            cdiag["n_stale_filtered"] = len(stale)
            conflict_diag = cdiag

        # source_conf：top-k 源内逐条余弦取最大（每次余弦都记 L1 打分成本）
        source_conf = {}
        top_k = max(1, min(3, len(sources)))
        for agent in sources[:top_k]:
            mems = self.pool.by_owner(agent)
            cos = []
            for m in mems:
                if m.embedding is None:
                    continue
                a = np.asarray(m.embedding, np.float32)
                denom = np.linalg.norm(a) * np.linalg.norm(query_emb) + 1e-12
                cos.append(float(a.dot(query_emb) / denom))
                probe.add_scoring(1)  # 诚实计量：这是逐条余弦，不是查表
            if cos:
                source_conf[agent] = float(max(cos))

        self.scorer.set_query(query_emb)
        self.scorer.set_source_conf(source_conf)
        probe.add_scoring(len(cand))
        scored = [(m, self.scorer.score(m, qctx)) for m in cand]
        scored.sort(key=lambda t: -t[1])
        self._last_conflict_diag = conflict_diag
        return scored

    # ------------------------------------------------------------------ L2
    def _l2_refine(self, scored: List[Tuple[MemoryItem, float]],
                   qctx: QueryContext, probe: CostProbe) -> Tuple[List[Tuple[MemoryItem, float]], dict]:
        """L2 LLM 精评：只对 L1 高分小批量调外部回调，预算直接控制本层。
        未注入回调 → skipped=True（诚实标注，不假装算过）。"""
        if self.llm_refine_fn is None:
            return scored, {"skipped": True, "n_candidates_sent": 0}
        batch = [m for m, _ in scored[:self.l2_topk]]
        refined = self.llm_refine_fn(batch, qctx)
        score_map = {m.mem_id: s for m, s in scored}
        for mem_id, s in refined:
            if mem_id in score_map:
                score_map[mem_id] = float(s)  # L2 精评覆盖 L1 分数
        n_calls = 1  # 批量精评按 1 次调用计（token 由回调方报或后续接）
        probe.add_llm(calls=n_calls, items=len(batch))
        refined_set = {mid for mid, _ in refined}
        out = [(m, score_map[m.mem_id]) for m, _ in scored]
        return out, {"skipped": False, "n_candidates_sent": len(batch),
                     "n_refined": len(refined_set)}

    # ------------------------------------------------------------------ L3
    def _l3_fill(self, scored: List[Tuple[MemoryItem, float]], qctx: QueryContext,
                 query_emb: np.ndarray, probe: CostProbe) -> ScheduleDecision:
        """L3 greedy 装填 + 驱逐：λ 对偶性价比装填（budget.LambdaDual）。"""
        dec = self.budget.allocate(scored, qctx.budget, query_emb)
        probe.add_fill_step(len(dec.injected) + len(dec.evicted))
        return dec

    # ------------------------------------------------------------------ 编排
    def schedule(self, qctx: QueryContext) -> ScheduleDecision:
        probe = self.cost_probe
        t_all = time.perf_counter()
        query_emb = np.asarray(self.embedder.embed_one(qctx.query), np.float32)

        sources, l0_diag = self._l0_gate(query_emb, qctx, probe)
        scored = self._l1_score(sources, query_emb, qctx, probe)
        scored, l2_diag = self._l2_refine(scored, qctx, probe)
        dec = self._l3_fill(scored, qctx, query_emb, probe)

        dec.selected_sources = sources
        dec.diagnostics.update({
            "pipeline": "L0-L3 (02 v3.0 §5.4)",
            "l0": l0_diag,
            "l2": l2_diag,
            "lambda": self.selector.lam,
            "n_candidates_after_filter": len(scored),
            "cost": probe.to_dict(),   # D-067 审计：成本账本随决策落盘
        })
        if getattr(self, "_last_conflict_diag", None):
            dec.diagnostics["conflict"] = self._last_conflict_diag
        probe.stop_timer()
        return dec

    def feedback(self, decision: ScheduleDecision, reward: int) -> None:
        """bandit ±1 一步更新（占位：仅条件化维；M3 接真实反馈回路）。
        当前诚实标记：反馈回路在 M3 实现，此处仅记录到 diagnostics 供审计。
        """
        decision.diagnostics["feedback_reward"] = reward
