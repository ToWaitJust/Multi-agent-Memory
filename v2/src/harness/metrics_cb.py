"""C@B 指标体系（M4，02 §4.7 / §5.7 的落地）——主尺从 recall 换为 Completeness@Budget。

主指标：
- completeness_at_budget：预算 B 内披露出的相关记忆比例 = |披露集 ∩ GT| / |GT|
- contamination：干扰混入率 = |披露集 \\ GT| / |披露集|（防"为了全而灌水"）
- conflict_adjudication_correctness：冲突组裁决正确率（H4，long_horizon 用，接口预留）

聚合：
- Pareto 前沿：成本-完整度空间中的非支配点集。我们的 claim = 同成本档曲线压基线
  （02 §5.7：λ 影子价格扫描取代旧 λ 语义扫描）。

纪律：
- 全部为纯函数，无状态无超参（参数出生证明：无需登记）。
- GT 由外部传入（keyword 审计型 / 程序化），本模块不做任何语义判断，
  避免循环论证（评测器自己评自己）。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Set, Tuple


def completeness_at_budget(disclosed: Iterable, gt: Set) -> float:
    """C@B：预算内披露集对 GT 的覆盖比例。|GT|=0 时返回 nan（不可评）。"""
    gt = set(gt)
    if not gt:
        return float("nan")
    disclosed = set(disclosed)
    return len(disclosed & gt) / len(gt)


def contamination(disclosed: Iterable, gt: Set) -> float:
    """干扰混入率：披露出来的东西里不相关的占比。空披露集返回 0.0。"""
    disclosed = set(disclosed)
    if not disclosed:
        return 0.0
    return len(disclosed - set(gt)) / len(disclosed)


def conflict_adjudication_correctness(decisions: Sequence[Dict]) -> float:
    """H4 冲突裁决正确率（接口预留）。

    decisions: [{"group_id": g, "chosen": mem_id, "correct": mem_id}, ...]
    由考场 GT 标注 correct（程序化生成），此处只做对照统计。
    """
    if not decisions:
        return float("nan")
    ok = sum(1 for d in decisions if d.get("chosen") == d.get("correct"))
    return ok / len(decisions)


def evaluate_budget_curve(order: Sequence, gt: Set, budgets: Sequence[int],
                          cost_per_item: float = 1.0) -> List[Dict]:
    """给定一个披露顺序（渐进式披露 = 顺序本身），扫预算档产出 (cost, C@B) 曲线。

    order: 按披露优先级排序的候选 id 序列
    cost_per_item: 每披露一项的成本（默认 1；真实计量由 CostProbe 在外层另记）
    返回 [{"budget", "cost", "completeness", "contamination"}, ...]
    """
    gt = set(gt)
    rows = []
    hit_so_far: Set = set()
    disclosed_so_far: List = []
    oi = 0
    for B in sorted(budgets):
        while oi < min(B, len(order)):
            disclosed_so_far.append(order[oi])
            if order[oi] in gt:
                hit_so_far.add(order[oi])
            oi += 1
        rows.append({
            "budget": B,
            "cost": B * cost_per_item,
            "completeness": completeness_at_budget(disclosed_so_far, gt),
            "contamination": contamination(disclosed_so_far, gt),
        })
    return rows


def pareto_front(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """成本-完整度空间的非支配点集（成本越低越好、完整度越高越好）。

    点 p 被支配 ⇔ 存在 q：q.cost ≤ p.cost 且 q.comp ≥ p.comp 且至少一者严格。
    返回按成本升序的前沿点。同成本同完整度的重复点去重。
    """
    pts = sorted(set((float(c), float(f)) for c, f in points))
    front: List[Tuple[float, float]] = []
    best_comp = float("-inf")
    for cost, comp in pts:  # 成本升序扫；完整度严格超过历史最高才算非支配
        if comp > best_comp:
            front.append((cost, comp))
            best_comp = comp
    return front


def dominates(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """a 是否支配 b（a 是更优或等优解且至少一维严格更优）。"""
    a_cost, a_comp = a
    b_cost, b_comp = b
    return (a_cost <= b_cost and a_comp >= b_comp) and (a_cost, a_comp) != (b_cost, b_comp)


def front_summary(name: str, points: Sequence[Tuple[float, float]]) -> Dict:
    """一个策略的曲线摘要（供对比表输出与落盘）。"""
    front = pareto_front(points)
    return {
        "strategy": name,
        "front": [{"cost": c, "completeness": f} for c, f in front],
        "max_completeness": max((f for _, f in points), default=float("nan")),
        "min_cost_full": min((c for c, f in points if f >= 0.999), default=float("nan")),
    }
