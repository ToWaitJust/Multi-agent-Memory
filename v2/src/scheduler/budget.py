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


class LambdaDual:
    """拉格朗日对偶 λ（02 v3.0 §5.3/§5.8，参数出生证明身份 A：内生量）。

    更新方程：λ_k ← clip(λ_k + η·(c_k(S) − B_k), 0, λ_max)
    - 账本超支 → λ_k 上涨（系统在该维度收紧）；未超支 → 向 0 衰减。
    - 数学依据 = 拉格朗日对偶梯度上升（投影到非负象限）。
    - η = 设计常量 D（0.1）：太大震荡、太小跟踪慢，敏感性分析留论文级消融。
    - λ 本体由求解过程实时产生，**绝不硬编码**（D-067 TIER_SPEC λ 绑架事故的解药）。
    """

    def __init__(self, dims: Tuple[str, ...] = ("token", "count"),
                 eta: float = 0.1, lam_max: float = 10.0):
        self.eta = eta
        self.lam_max = lam_max
        self.lam = {d: 0.0 for d in dims}

    def update(self, usage: dict, budgets: dict) -> dict:
        """一轮装填后按超支量更新（usage/budgets 维度对齐；缺维度跳过）。

        v2（2026-11-06）：viol 改**相对超支率** (usage−B)/B（无量纲）。
        v1 用绝对差（字符数），约束数值大时（token 账 ~10³）λ 一步顶满
        lam_max → 性价比序被 cost 量级统治，效用信号（mu/bandit/图偏置）
        全部失效（exp_lambda_bandit 松账本轮1 0.6→轮2 0.2 崩塌实证）。
        归一后 η 的「太大震荡、太小跟踪慢」语义才成立（量纲自洽）。"""
        for d, B in budgets.items():
            if d in self.lam and B and B > 0:
                viol = (float(usage.get(d, 0.0)) - float(B)) / float(B)
                self.lam[d] = float(np.clip(self.lam[d] + self.eta * viol, 0.0, self.lam_max))
        return dict(self.lam)

    def item_cost(self, tokens: int) -> float:
        """单条记忆的有效成本 c(m) = λ_token·tokens + λ_count·1（02 §5.3 贪心分母）。"""
        return self.lam.get("token", 0.0) * float(tokens) + self.lam.get("count", 0.0) * 1.0

    def item_cost_share(self, tokens: int, budgets: dict) -> float:
        """成本按**预算份额**计量（02 §5.3 数学适用前提，v2 补归一化）：
        c̃(m) = λ_token·tokens/B_token + λ_count/B_count，使 λ·c̃ 与效用 soft
        同尺度。λ 的意义 =「1 单位预算份额的影子价格」——只有成本无量纲化
        后这个解释才成立（v1 未归一，λ=10 时 cost ~10⁴ 压过 soft ~2，
        装填序退化为长度序）。"""
        b_tok = float(budgets.get("token", 0)) or 1.0
        b_cnt = float(budgets.get("count", 0)) or 1.0
        return (self.lam.get("token", 0.0) * float(tokens) / b_tok
                + self.lam.get("count", 0.0) / b_cnt)

    def any_binding(self) -> bool:
        return any(v > 1e-9 for v in self.lam.values())

    def to_dict(self) -> dict:
        return {"lam": dict(self.lam), "eta": self.eta, "identity": "A-内生量"}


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
                 tier: str = "fast", adaptive: bool = True,
                 dual: Optional[LambdaDual] = None,
                 condense_chars: Optional[int] = None,
                 condense_fn=None,
                 condense_rho: float = 0.5):
        """condense_chars: 压缩披露阈值（渐进式披露 L3.5，2026-11-06）。
        None=旧行为（装不下的长条目直接驱逐丢弃）；int=三形态拉格朗日贪心
        （excluded/condensed/full，见 allocate）。
        condense_rho: 压缩披露效用折价（condensed 效用 = ρ·full 效用）。
        身份 D·建模假设：要点信息有部分参考价值；不调参——扫描 ρ 出
        「覆盖-深度前沿」整体报告（exp_compress），不挑单点。
        condense_fn: 自定义压缩器 (content) -> condensed_text（2026-11-07，
        E7-v2 LLM 摘要缓存钩子）。None = 头部截断 content[:condense_chars]。
        摘要版占位成本 = 摘要实际长度（不是 cc 封顶）——升级成本随之修正。"""
        self.mu = mu
        self.position_aware = position_aware
        self.tier = tier
        self.adaptive = adaptive
        self.condense_chars = condense_chars
        self.condense_fn = condense_fn
        self.condense_rho = condense_rho
        self.dual = dual or LambdaDual()
        self.evictor = Evictor()

    def allocate(self, scored_items: List[Tuple[MemoryItem, float]],
                 budget: int, query_emb=None,
                 budgets: Optional[dict] = None,
                 force_full: Optional[set] = None) -> ScheduleDecision:
        """budgets: 多维预算 {"token": int, "count": int}；None 时退回 {"token": budget}（向后兼容）。
        force_full: 强制全文披露的 mem_id 集合（E7 多轮渐进式披露：上一轮
        压缩占位被使用过的条目，本轮由考场侧传入按需展开——把单轮版的
        ρ 先验折价换成跨轮后验证据，02 §8 M8）。"""
        if not scored_items:
            return ScheduleDecision()
        budgets = budgets or {"token": budget}
        base = [s for _, s in scored_items]
        mu = adaptive_mu(base, self.mu) if self.adaptive else self.mu
        norm = minmax_norm(base)
        soft = [b + mu * n for b, n in zip(base, norm)]

        # 装填序：λ 全 0（无账本紧）→ 纯分数降序；λ 有约束 → 拉格朗日惩罚降序
        # L(m) = soft(m) − λ·c̃(m)（02 §5.3 对偶松弛贪心，影子价格内生化）。
        # v3（2026-11-06）由性价比 soft/c̃ 改线性惩罚：exp_lambda_bandit 实测
        # 除法形式在 c̃→0（短条目）时分母趋零性价比爆炸，cost 差异（40×）碾压
        # 效用差异（1.5×），λ>0 即退化为长度序；拉格朗日松弛的目标是
        # max F(S) − λ(c(S)−B)，F 可分离时贪心即按 soft−λ·c̃ 排序——
        # λ 小平滑退回质量序，λ 大渐进惩罚长条目，无除零奇点。
        costs = [self.dual.item_cost_share(approx_tokens(it.content), budgets)
                 for it, _ in scored_items]
        if self.dual.any_binding():
            order = sorted(range(len(soft)), key=lambda i: -(soft[i] - costs[i]))
        else:
            order = sorted(range(len(soft)), key=lambda i: -soft[i])

        # 位置感知：高置信放首尾，治 lost-in-the-middle
        if self.position_aware:
            order = self._position_aware(order)

        # 预算约束（多维）+ 溢出驱逐 + 压缩披露（L3.5 渐进式披露）
        kept, used, n_kept = [], 0, 0
        overflow = []
        disclosure: dict = {}   # mem_id -> full | condensed（如实标记披露级别）
        B_tok = budgets.get("token", budget)
        if self.condense_chars is not None:
            # 三形态拉格朗日贪心（excluded / condensed / full，渐进式披露的
            # 装填层统一形式，2026-11-06 v3）：每条记忆两个可选形态——
            #   condensed: 成本 min(c, C)，价值 ρ·soft（占位/入口）
            #   full:      成本 c，价值 soft；仅 condensed 已选后可升级，
            #              升级成本 c−min(c,C)，增量价值 (1−ρ)·soft
            # 每步取全局边际效费比 v/c 最高者装填，预算耗尽即止——
            # 覆盖（占位便宜）与深度（升级贵但值）在同一把效费比尺下平衡，
            # ρ 是唯一显式假设（身份 D），扫描出前沿不挑单点。
            cc = self.condense_chars
            rho = self.condense_rho
            force = force_full or set()
            cands = []   # (ratio, i, stage, cost, value)——stage0 入口/1 升级
            for i in order:
                it = scored_items[i][0]
                c_full = approx_tokens(it.content)
                if it.mem_id in force:
                    # 强制全文（跨轮展开证据已判 full 值得）：按 full 成本计价，
                    # 无 ρ 折价——形态决策已被后验证据替代。
                    # E7-long 修复（2026-11-07）：同时保留 condensed 入口候选
                    # 作兜底席位——长文档场景 full（≈4400 tok）常装不进剩余
                    # 预算，原实现 force 条目只给 full 候选 → full 装不进时
                    # 「既没全文又没占位」双输（诊断 r2 m9=None 实锤）。兜底
                    # 占位后预算有余仍可走 stage1 升级为 full，与三形态贪心
                    # 自洽。
                    if c_full > 0:
                        cands.append((soft[i] / c_full, i, 2, c_full, soft[i]))
                        if rho > 0:
                            if self.condense_fn is not None:
                                c_cond = approx_tokens(self.condense_fn(it.content))
                            else:
                                c_cond = min(c_full, cc)
                            if c_cond > 0:
                                cands.append((rho * soft[i] / c_cond, i, 0,
                                              c_cond, rho * soft[i]))
                    continue
                if self.condense_fn is not None:
                    # 自定义压缩器（E7-v2 LLM 摘要缓存）：占位成本 = 摘要实际长度
                    c_cond = approx_tokens(self.condense_fn(it.content))
                else:
                    c_cond = min(c_full, cc)
                if rho > 0 and c_cond > 0:
                    cands.append((rho * soft[i] / c_cond, i, 0, c_cond,
                                  rho * soft[i]))
            n_stage = {i: -1 for i in range(len(scored_items))}
            while cands:
                cands.sort(key=lambda t: -t[0])
                pick = None
                for ci, cand in enumerate(cands):
                    if used + cand[3] <= B_tok:
                        pick = ci
                        break
                if pick is None:
                    break   # 全部候选装不下 → 预算耗尽
                ratio, i, stage, c, v = cands.pop(pick)
                if ("count" in budgets and n_kept >= budgets["count"]):
                    break
                it = scored_items[i][0]
                if stage == 0:
                    kept.append(it)
                    n_kept += 1
                    disclosure[it.mem_id] = "condensed"
                    n_stage[i] = 0
                    c_full = approx_tokens(it.content)
                    c_cond0 = (approx_tokens(self.condense_fn(it.content))
                               if self.condense_fn is not None
                               else min(c_full, cc))
                    extra = c_full - c_cond0
                    if extra > 0 and rho < 1.0:
                        up_v = (1.0 - rho) * soft[i]
                        cands.append((up_v / extra, i, 1, extra, up_v))
                elif stage == 2:
                    kept.append(it)
                    n_kept += 1
                    disclosure[it.mem_id] = "full"
                    n_stage[i] = 1
                else:
                    disclosure[it.mem_id] = "full"
                    n_stage[i] = 1
                used += c
        else:
            for i in order:
                it = scored_items[i][0]
                cost = approx_tokens(it.content)
                if ("count" in budgets and n_kept >= budgets["count"]):
                    overflow.append((it, soft[i]))
                    continue
                if used + cost <= B_tok:
                    kept.append(it)
                    used += cost
                    n_kept += 1
                    disclosure[it.mem_id] = "full"
                else:
                    overflow.append((it, soft[i]))

        evicted_ids, evict_diag = [], {}
        if overflow and not ("count" in budgets and n_kept >= budgets["count"]):
            kept_extra, evicted_ids, evict_diag = self.evictor.evict(overflow, budgets.get("token", budget) - used)
            kept.extend(kept_extra)
            n_kept += len(kept_extra)

        # λ 对偶更新（02 §5.8 方程①）：用「需求量」而非「实际用量」——
        # 账本紧的信号是"想要但装不下"（存在 overflow），实际用量 ≤ 预算时看不出紧。
        # 需求 = 已用量 + 最高优先溢出项成本（对偶梯度的离散化）。
        demand = {"token": used + (min(approx_tokens(it.content) for it, _ in overflow) if overflow else 0),
                  "count": n_kept + (1 if overflow else 0)}
        lam_now = self.dual.update(demand, budgets)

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
                "lambda_dual": lam_now,       # 身份A：内生量，实时值强制暴露（D-067）
                "budget_usage": {"token": used, "count": n_kept},
                "budget_demand": demand,
                "budgets": dict(budgets),
                "disclosure": disclosure,
                "n_condensed": sum(1 for v in disclosure.values() if v == "condensed"),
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
