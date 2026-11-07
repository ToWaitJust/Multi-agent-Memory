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
from scheduler.feedback import SourceBandit, ItemBandit  # noqa: E402
from infra.cost_probe import CostProbe  # noqa: E402


class MemoryScheduler:
    def __init__(self, pool: SharedMemoryPool, graph: MemoryGraph, embedder,
                 scorer: Optional[HybridScorer] = None,
                 selector: Optional[SourceSelector] = None,
                 budget: Optional[BudgetController] = None,
                 conflict_threshold: Optional[float] = None,
                 llm_refine_fn: Optional[Callable[[List[MemoryItem], QueryContext],
                                                  List[Tuple[str, float]]]] = None,
                 l2_topk: int = 8,
                 use_source_bandit: bool = False,
                 use_item_bandit: bool = False,
                 item_neighbors: Optional[dict] = None,
                 item_gate_tau: Optional[float] = None,
                 graph_bias_fn: Optional[Callable[[List[str]], dict]] = None,
                 cost_probe: Optional[CostProbe] = None):
        """graph_bias_fn: 会话连续性图偏置 (anchors: List[mem_id]) -> {mem_id: bias}。
        锚 = 上一轮被使用（正奖励）的条目；其图邻居获得强度×γ 偏置——
        把「语义远但结构近」的项搬进候选前沿（02 v3.0 R2 图引导落地）。
        None = 关闭（向后兼容）。"""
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
        self.bandit = SourceBandit() if use_source_bandit else None
        self.item_bandit = (ItemBandit(neighbors=item_neighbors,
                                       gate_tau=item_gate_tau)
                            if use_item_bandit else None)
        self.graph_bias_fn = graph_bias_fn
        self._anchors: List[str] = []   # 会话连续性锚：最近被正奖励的条目
        self._last_query_emb = None     # 本轮查询锚（bandit 来源锚门控用）
        self.cost_probe = cost_probe or CostProbe("scheduler")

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

        # source_conf：
        # - 有源：top-k 选中源内逐条余弦取最大（每次余弦记 L1 打分，诚实计量）
        # - 无源（回退全池）：pass-1 先验 → 每 owner 取成员最大 prior
        #   （给 bandit 偏置造落点；多轮反馈回路在此生效，02 §5.2）
        source_conf = {}
        if sources:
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
        else:
            priors = [self.scorer.llm_prior_fn(m, qctx, query_emb) for m in cand]
            probe.add_scoring(len(cand))
            for m, p in zip(cand, priors):
                if p > source_conf.get(m.owner_agent, -1e9):
                    source_conf[m.owner_agent] = float(p)

        # bandit 源效用偏置（多轮累积，02 §5.2）：加在 source_conf 上同尺度
        if self.bandit is not None and self.bandit.u:
            bias = self.bandit.bias_map()
            for s in source_conf:
                source_conf[s] = float(np.clip(source_conf[s] + bias.get(s, 0.0), -1.0, 1.5))

        self.scorer.set_query(query_emb)
        self.scorer.set_source_conf(source_conf)
        probe.add_scoring(len(cand))
        scored = [(m, self.scorer.score(m, qctx)) for m in cand]

        # 条目级 bandit 偏置（多轮累积的正确载体，02 §5.2）：
        # 直接加分不缩放（源级是乘 prior 的，同源内部零杠杆——粒度边界见 feedback.py）
        # 语义门控（02 §5.6，机制发现④修法）：gate_tau 开启时信用只在
        # cos(当前查询, 来源查询)≥tau 的同域内生效——上一主题攒的信用
        # 不再越权抬升无关主题的条目（跨主题泄漏修复）。
        if self.item_bandit is not None and self.item_bandit.u:
            ib = self.item_bandit.bias_map(query_anchor=query_emb)
            scored = [(m, s + ib.get(m.mem_id, 0.0)) for m, s in scored]

        # 会话连续性图偏置（R2 图引导，02 §5.3）：锚的图邻居按边强度×γ 加分。
        # 偏置函数自行做「图×语义合取门控」（结构近 ∧ 语义沾边才加），
        # 防止把同天/同时序但主题无关的邻居顶进前沿（挤出效应，2026-11-06 实测）。
        graph_diag = {}
        if self.graph_bias_fn is not None and self._anchors:
            gb = self.graph_bias_fn(self._anchors, query_emb)
            if gb:
                scored = [(m, s + gb.get(m.mem_id, 0.0)) for m, s in scored]
                graph_diag = {"n_anchors": len(self._anchors),
                              "n_biased": sum(1 for m, _ in scored if m.mem_id in gb),
                              "bias_max": float(max(gb.values()))}
        scored.sort(key=lambda t: -t[1])
        self._last_conflict_diag = conflict_diag
        self._last_graph_diag = graph_diag
        return scored

    # ------------------------------------------------------------------ L2
    def _l2_refine(self, scored: List[Tuple[MemoryItem, float]],
                   qctx: QueryContext, probe: CostProbe) -> Tuple[List[Tuple[MemoryItem, float]], dict]:
        """L2 LLM 精评：只对 L1 高分小批量调外部回调，预算直接控制本层。

        融合语义 = **重排序**（2026-11-06 v2，llm_refine.py 落地时定稿）：
        L1 top-k 内按 LLM 相关性降序重排，top-k 外保持 L1 序。实现 = 把 rel
        线性重标定到 L1 头段分数域 [min_head, max_head] + 序数决胜项
        （i·1e-6，防并列）——序编码进分数后 L3 装填的排序才看得见。
        零新参数：min/max 从数据读取，决胜项是排序实现的固有部分（非可调）。
        理由：①精评的产出是 top-k 内部定序（L3 按序装填）；②不引入 L1/L2
        融合权重 → 无黑户参数；③旧「覆盖」语义会把 rel∈[0,1] 压到 L1 分数
        （~2-3）之下，序全乱。
        回调可返回 (items, diag) 或 items；diag.error 存在 → 诚实降级原序。
        未注入回调 → skipped=True（诚实标注，不假装算过）。"""
        if self.llm_refine_fn is None:
            return scored, {"skipped": True, "n_candidates_sent": 0}
        batch = [m for m, _ in scored[:self.l2_topk]]
        out = self.llm_refine_fn(batch, qctx)
        diag_extra: dict = {}
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
            refined, diag_extra = out
        else:
            refined = out
        n_calls = 1  # 批量精评按 1 次调用计（token 由回调方报或后续接）
        probe.add_llm(calls=n_calls, items=len(batch))
        if not refined:
            return scored, {"skipped": False, "n_candidates_sent": len(batch),
                            "n_refined": 0, **diag_extra}
        rel_map = {mid: s for mid, s in refined}
        head = scored[:self.l2_topk]
        tail = scored[self.l2_topk:]
        head_vals = [s for _, s in head]
        lo, hi = min(head_vals), max(head_vals)
        head_sorted = sorted(head, key=lambda t: -rel_map.get(t[0].mem_id, 0.0))
        k = len(head_sorted)
        head_rescored = [
            (m, lo + (hi - lo) * rel_map.get(m.mem_id, 0.0) + (k - i) * 1e-6)
            for i, (m, _) in enumerate(head_sorted)]
        out_scored = head_rescored + tail
        return out_scored, {"skipped": False, "n_candidates_sent": len(batch),
                            "n_refined": len(rel_map), **diag_extra}

    # ------------------------------------------------------------------ L3
    def _l3_fill(self, scored: List[Tuple[MemoryItem, float]], qctx: QueryContext,
                 query_emb: np.ndarray, probe: CostProbe,
                 force_full: Optional[set] = None) -> ScheduleDecision:
        """L3 greedy 装填 + 驱逐：λ 对偶性价比装填（budget.LambdaDual）。
        force_full: 强制全文披露集合（E7 跨轮展开，02 §8 M8）。"""
        dec = self.budget.allocate(scored, qctx.budget, query_emb,
                                   force_full=force_full)
        probe.add_fill_step(len(dec.injected) + len(dec.evicted))
        return dec

    # ------------------------------------------------------------------ 编排
    def schedule(self, qctx: QueryContext,
                 force_full_ids: Optional[set] = None) -> ScheduleDecision:
        probe = self.cost_probe
        t_all = time.perf_counter()
        query_emb = np.asarray(self.embedder.embed_one(qctx.query), np.float32)
        self._last_query_emb = query_emb   # 查询锚：bandit 来源锚门控（02 §5.6）

        sources, l0_diag = self._l0_gate(query_emb, qctx, probe)
        scored = self._l1_score(sources, query_emb, qctx, probe)
        scored, l2_diag = self._l2_refine(scored, qctx, probe)
        dec = self._l3_fill(scored, qctx, query_emb, probe,
                            force_full=force_full_ids)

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
        if getattr(self, "_last_graph_diag", None):
            dec.diagnostics["graph_bias"] = self._last_graph_diag
        if self.bandit is not None:
            dec.diagnostics["bandit"] = self.bandit.stats()
        if self.item_bandit is not None:
            dec.diagnostics["item_bandit"] = self.item_bandit.stats()
        # 会话连续性锚（R2 图引导）：本轮 top-1 披露项即「当前工作上下文」，
        # 下一轮图偏置以其邻居为对象。feedback() 的正奖励会覆盖之（更准）。
        if self.graph_bias_fn is not None and dec.injected:
            top1 = max(dec.injected, key=lambda t: t[1])[0]
            self._anchors = [top1]
        probe.stop_timer()
        return dec

    def reset_session(self) -> None:
        """主题/任务切换时清空**短期工作上下文**（锚）。
        bandit 效用是长期学习，跨主题保留（生命周期不同：锚=分钟级上下文，
        u=天级累积偏好）。"""
        self._anchors = []

    def feedback(self, decision: ScheduleDecision, reward) -> None:
        """bandit ±1 反馈（M3 多轮版）。

        reward: int（全决策单一 reward，旧行为兼容）或
                dict {mem_id: ±1}（逐条 reward → 按源聚合 EMA 更新 SourceBandit）。
        """
        if isinstance(reward, dict):
            decision.diagnostics["feedback_reward"] = {
                "n_items": len(reward),
                "mean": float(np.mean(list(reward.values()))) if reward else 0.0,
            }
            # 会话连续性锚更新：正奖励（被使用）的条目成为下一轮图引导锚点
            positives = [mid for mid, r in reward.items() if float(r) > 0]
            if positives:
                self._anchors = positives[-2:]  # 保留最近 2 个（最新工作上下文）
            if self.item_bandit is not None:
                self.item_bandit.update({k: float(v) for k, v in reward.items()},
                                        anchor=self._last_query_emb)
                decision.diagnostics["item_bandit"] = self.item_bandit.stats()
            if self.bandit is not None:
                by_source: Dict[str, List[float]] = {}
                id2item = {m.mem_id: m for m in self.pool.all_items()}
                for mid, r in reward.items():
                    it = id2item.get(mid)
                    if it is not None:
                        by_source.setdefault(it.owner_agent, []).append(float(r))
                agg = {s: float(np.mean(rs)) for s, rs in by_source.items()}
                self.bandit.update(agg)
                decision.diagnostics["bandit"] = self.bandit.stats()
        else:
            decision.diagnostics["feedback_reward"] = reward
