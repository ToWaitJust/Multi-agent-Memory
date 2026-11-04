"""Stage C 配额 + Stage D 驱逐。

软偏置 μ·src_score 全模式叠加；位置感知注入（高置信放首尾，治 lost-in-the-middle）。
μ 默认**自适应**（D5 结论：固定 μ 在干扰强度变化时失手，μ 应由池内区分度自适应），
关闭自适应时回退到 config.MU_SOFT_BIAS。
超预算移交 Evictor：可学习优先级保留（高 score + 临界路径 + 高 importance）。
退化阈值先标定（REL_VAR_THRESHOLD），判据暴露到 diagnostics（D-067）。
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional, Tuple

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from scheduler.config import MU_SOFT_BIAS, POSITION_AWARE, REL_VAR_THRESHOLD  # noqa: E402
from scheduler.models import MemoryItem, ScheduleDecision  # noqa: E402


def approx_tokens(text: str) -> int:
    """token 数代理（中文约 2 字符/token）。自测/机制演示用；真实接入 tokenizer 待 M3。"""
    return max(1, len(text) // 2)


def adaptive_mu(scores: List[float], mu_max: float = MU_SOFT_BIAS) -> float:
    """自适应 μ：候选集区分度大 → μ 大（强化高置信），区分度小 → μ 小（避免乱序）。

    纯观测，不依赖 GT（D5 结论的工程化：μ 应自适应、耦合源置信度）。
    """
    if len(scores) < 2:
        return 0.0
    arr = np.asarray(scores, np.float32)
    std = arr.std()
    if std < 1e-6:
        return 0.0
    gap = (arr.max() - arr.mean()) / std
    return float(np.clip(gap, 0.0, mu_max))


def minmax_norm(scores):
    arr = np.asarray(scores, np.float32)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


class Evictor:
    """可学习优先级驱逐（文献空白点）。保留高 score + 临界路径(dependencies) + 高 importance。"""

    def __init__(self, rel_var_threshold: float = REL_VAR_THRESHOLD):
        self.rel_var_threshold = rel_var_threshold

    def evict(self, items_over: List[Tuple[MemoryItem, float]],
              budget: int) -> Tuple[List[MemoryItem], List[str], dict]:
        scored = []
        for it, s in items_over:
            # 可学习优先级 = 相关性 + 临界路径权重 + importance 权重
            priority = s + 0.1 * len(it.dependencies) + 0.1 * it.importance
            scored.append((it, s, priority))
        scored.sort(key=lambda t: -t[2])
        kept, evicted, used = [], [], 0
        for it, s, p in scored:
            cost = approx_tokens(it.content)
            if used + cost <= budget:
                kept.append(it)
                used += cost
            else:
                evicted.append(it.mem_id)
        diag = {
            "n_evicted": len(evicted),
            "evicted_ratio": len(evicted) / max(1, len(items_over)),
            "rel_var_threshold": self.rel_var_threshold,
        }
        return kept, evicted, diag


class BudgetController:
    def __init__(self, mu: float = MU_SOFT_BIAS, position_aware: bool = POSITION_AWARE,
                 tier: str = "fast", adaptive: bool = True):
        self.mu = mu
        self.position_aware = position_aware
        self.tier = tier
        self.adaptive = adaptive
        self.evictor = Evictor()

    def allocate(self, scored_items: List[Tuple[MemoryItem, float]],
                 budget: int, query_emb=None) -> ScheduleDecision:
        if not scored_items:
            return ScheduleDecision()
        base = [s for _, s in scored_items]
        mu = adaptive_mu(base, self.mu) if self.adaptive else self.mu
        norm = minmax_norm(base)
        soft = [b + mu * n for b, n in zip(base, norm)]

        # 降序排列（按 soft）
        order = sorted(range(len(soft)), key=lambda i: -soft[i])

        # 位置感知：高置信放首尾，治 lost-in-the-middle
        if self.position_aware:
            order = self._position_aware(order)

        # 预算约束 + 溢出驱逐
        kept, used = [], 0
        overflow = []
        for i in order:
            it = scored_items[i][0]
            cost = approx_tokens(it.content)
            if used + cost <= budget:
                kept.append(it)
                used += cost
            else:
                overflow.append((it, soft[i]))

        evicted_ids, evict_diag = [], {}
        if overflow:
            kept_extra, evicted_ids, evict_diag = self.evictor.evict(overflow, budget - used)
            kept.extend(kept_extra)

        score_map = {scored_items[i][0].mem_id: float(soft[i]) for i in range(len(soft))}
        dec = ScheduleDecision(
            injected=[(it.mem_id, score_map[it.mem_id]) for it in kept],
            injection_order=[it.mem_id for it in kept],
            evicted=evicted_ids,
            scores=score_map,
            diagnostics={
                "mu": mu,
                "adaptive": self.adaptive,
                "tier": self.tier,
                "position_aware": self.position_aware,
                "budget_used": used,
                "n_kept": len(kept),
                "n_candidates": len(scored_items),
                **evict_diag,
            },
        )
        return dec

    @staticmethod
    def _position_aware(order: List[int]) -> List[int]:
        """把 top 1/3 高置信项拆到首尾（头部 + 尾部），中间放其余。"""
        n = len(order)
        if n < 3:
            return order
        top = order[: max(1, n // 3)]
        rest = order[max(1, n // 3):]
        half = len(top) // 2
        return top[:half] + rest + top[half:]
