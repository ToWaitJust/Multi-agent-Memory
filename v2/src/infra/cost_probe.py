"""成本计量探针（M4，02 §4.7 成本子指标体系的落地）。

计量三类成本（涂总价值主张「极低成本」的三方定义）：
- LLM 调用成本：调用次数 + token 消耗（L2 层专用）
- 算力成本：语义打分次数（L1 层）/ 图遍历边数（L0 层）/ 装填步数（L3 层）
- 时间成本：端到端时延 ms（perf_counter 实测）

纪律：
- 本模块是**纯计量器**，不含任何超参、不做任何决策（参数出生证明：无需登记，
  它不产生参数只记录事实）。
- 合成成本 total_cost(λ) 的 λ 由调用方传入（拉格朗日影子价格，02 §5.3），
  本模块绝不硬编码 λ——避免 TIER_SPEC λ 硬编码绑架事故（D-067）重演。
- 计量结果 to_dict() 全量落盘 diagnostics（D-067 审计纪律）。
"""
from __future__ import annotations

import time
from typing import Dict, Optional


class CostProbe:
    """一次调度/一次评测 run 的成本账本。可嵌套（每层策略一个实例）。"""

    def __init__(self, name: str = "default"):
        self.name = name
        # LLM 调用成本（L2）
        self.llm_calls = 0
        self.llm_tokens = 0
        # 算力成本（按分层计量，对应渐进式披露 L0-L3）
        self.l0_gate_lookups = 0      # L0 来源闸门查表/图邻域遍历（≈0 成本层）
        self.l1_scored_items = 0      # L1 确定性打分（embedding 余弦次数）
        self.l2_llm_scored_items = 0  # L2 LLM 精评条目数（与 llm_calls 呼应）
        self.l3_fill_steps = 0        # L3 greedy 装填步数
        self.conflict_checks = 0      # 冲突组挖掘的成对相似度计算次数（诚实计量，不混入 L1）
        # 时间成本
        self._t0: Optional[float] = None
        self.elapsed_ms = 0.0

    # ---- 计时 ----
    def start_timer(self) -> None:
        self._t0 = time.perf_counter()

    def stop_timer(self) -> float:
        if self._t0 is not None:
            self.elapsed_ms += (time.perf_counter() - self._t0) * 1000.0
            self._t0 = None
        return self.elapsed_ms

    # ---- 分层计量 ----
    def add_llm(self, calls: int = 1, tokens: int = 0, items: int = 0) -> None:
        self.llm_calls += calls
        self.llm_tokens += tokens
        self.l2_llm_scored_items += items

    def add_gate_lookup(self, n: int = 1) -> None:
        self.l0_gate_lookups += n

    def add_scoring(self, n: int = 1) -> None:
        """L1 确定性打分：每对一个候选做一次余弦/模型打分记 1。"""
        self.l1_scored_items += n

    def add_fill_step(self, n: int = 1) -> None:
        self.l3_fill_steps += n

    def add_conflict_checks(self, n: int = 1) -> None:
        """冲突挖掘的成对余弦计算（独立计量，不与 L1 打分混淆）。"""
        self.conflict_checks += n

    # ---- 汇总 ----
    def total_cost(self, lam: Optional[Dict[str, float]] = None) -> float:
        """拉格朗日合成成本：c = λ_llm·LLM + λ_compute·打分 + λ_time·时延。

        λ 必须由调用方显式传入（影子价格，02 §5.3/§5.8 身份A）；
        不传则返回 None —— 逼迫上层先算 λ，不默默用默认值写死。
        """
        if lam is None:
            return float("nan")
        return (
            lam.get("llm", 0.0) * (self.llm_calls + self.llm_tokens / 1000.0)
            + lam.get("compute", 0.0)
            * (self.l0_gate_lookups + self.l1_scored_items + self.l3_fill_steps)
            + lam.get("time", 0.0) * self.elapsed_ms
        )

    def to_dict(self) -> Dict:
        return {
            "probe": self.name,
            "llm_calls": self.llm_calls,
            "llm_tokens": self.llm_tokens,
            "l0_gate_lookups": self.l0_gate_lookups,
            "l1_scored_items": self.l1_scored_items,
            "l2_llm_scored_items": self.l2_llm_scored_items,
            "l3_fill_steps": self.l3_fill_steps,
            "conflict_checks": self.conflict_checks,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }
