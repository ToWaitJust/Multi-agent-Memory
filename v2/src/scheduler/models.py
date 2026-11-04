"""核心数据结构。

源粒度统一（化解旧工程 §3/§6 矛盾）：
- 源 = agent 稳定逻辑源（配额载体）；
- 选源 = 查询时从 N 个 agent 源中选子集。
diagnostics 为强制审计字段（D-067：退化阈值判据必须暴露到输出）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple


@dataclass
class MemoryItem:
    mem_id: str
    content: str
    owner_agent: str                 # 源 = agent 稳定逻辑源（配额载体）
    type: str                        # observation | subtask_result | qa | fact
    timestamp: float
    importance: float
    privacy_flag: bool = False
    dependencies: List[str] = field(default_factory=list)  # 依赖的 mem_id / 子任务
    embedding: Optional[Any] = None  # np.ndarray，真实 DashScope text-embedding-v4


@dataclass
class QueryContext:
    query: str
    agent_role: str
    task_stage: str
    budget: int                      # 剩余 token 预算
    condition_emb: Optional[Any] = None  # 32 维条件向量（个性化）
    node_id: Optional[str] = None   # 触发查询的当前节点（Thread/Worker），选源锚点


@dataclass
class ScheduleDecision:
    selected_sources: List[str] = field(default_factory=list)   # 入选源 agent id
    injected: List[Tuple[str, float]] = field(default_factory=list)  # [(mem_id, weight)]
    injection_order: List[str] = field(default_factory=list)    # mem_id 有序，首尾放高置信
    evicted: List[str] = field(default_factory=list)           # 预算超限被驱逐的 mem_id
    scores: dict = field(default_factory=dict)                 # 审计：{mem_id: score}
    diagnostics: dict = field(default_factory=dict)            # 审计：rel_var / 退化率 / λ / tier


@dataclass
class GraphNode:
    node_id: str
    topic: str
    owner_agent: str
    embedding: Optional[Any] = None


@dataclass
class GraphEdge:
    src: str
    dst: str
    etype: str      # derives_from / depends_on / references / similar_to
    strength: float
