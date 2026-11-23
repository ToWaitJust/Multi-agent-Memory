"""Topic 图数据模型（§2.1 / §2.2）。

节点 = **一次主题会话**（不是记忆条目 —— 这是与知识图谱的根本区别）；
边 = typed 有向关系，其 `strength` 是**静态**的结构先验（建边时定，不 per-query 重算）。
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

# ---- 常量 ----

MAIN_NODE = "main"

EDGE_TYPES: tuple[str, ...] = ("derives_from", "depends_on", "references", "similar_to")

#: typed 边的**唯一作用** = 默认强度初始化（不是分类学装饰）。
EDGE_DEFAULT_STRENGTH: dict[str, float] = {
    "derives_from": 0.9,
    "depends_on": 0.8,
    "references": 0.5,
    "similar_to": 0.3,
}

#: 相似度分档 → 边类型（无 LLM 时的确定性判定，见决策 D-016）。
SIMILARITY_BANDS: tuple[tuple[float, str], ...] = (
    (0.85, "derives_from"),
    (0.72, "depends_on"),
    (0.58, "references"),
)

#: 边状态：active 参与调度邻域；cycle_rejected 为 P0 环检测降级产物，不参与邻域。
EDGE_STATUS_ACTIVE = "active"
EDGE_STATUS_CYCLE_REJECTED = "cycle_rejected"

#: 建边阶段
STAGE_COARSE = "coarse"
STAGE_REFINED = "refined"


def infer_edge_type(similarity: float) -> str:
    """按相似度分档推断边类型（确定性，可复现；无 LLM 成本）。"""
    for thr, t in SIMILARITY_BANDS:
        if similarity >= thr:
            return t
    return "similar_to"


@dataclass
class TopicNode:
    """topic 会话节点。`emb` 仅用于建边与源打分，**绝不进 retriever**。"""

    node_id: str
    topic: str = ""
    summary: str = ""
    emb: Optional[list[float]] = None      # topic(+summary) 的 embedding，建节点时缓存
    owner_user: str = ""
    session_id: str = ""
    created_at: float = 0.0
    summary_at: float = 0.0                # 0 = 尚未生成 summary
    version: int = 1
    root_id: Optional[str] = None          # 同 root_id 视为同一 topic 的不同版本
    status: str = "active"                 # active / archived
    n_memories: int = 0                    # 该节点已产出记忆条数（summary 重算触发用）

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TopicNode":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in allowed})


@dataclass
class TopicEdge:
    """typed 有向边。`strength` 是静态量：只在建边 / 反馈 / summary 重算三时机变化。"""

    edge_id: str
    src: str
    dst: str
    type: str
    strength: float
    created_at: float = 0.0
    updated_at: float = 0.0
    evidence: str = ""
    stage: str = STAGE_COARSE
    status: str = EDGE_STATUS_ACTIVE
    similarity: float = 0.0                # 建边时的相似度（溯源/复算用）
    #: D-036（F2 多因素边强度）：**行为证据** —— src 节点的记忆在 dst 节点的调度中
    #: 被实际命中（进 kept）的累计次数。这是"内容相似度会说谎、行为不会"的落点：
    #: 两个节点主题上不像，但 A 的记忆反复被 B 用到 → 这条边就该强。
    #: 属于"三时机"里的「用户反馈/使用」时机，不随 query 变化（保持静态性约束）。
    interactions: int = 0
    #: 各因子的最近一次计算结果（溯源 + 论文敏感性分析用）
    factors: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type not in EDGE_DEFAULT_STRENGTH:
            raise ValueError(f"未知边类型: {self.type}（可用 {EDGE_TYPES}）")
        self.strength = _clamp01(self.strength)

    @property
    def in_neighborhood(self) -> bool:
        """是否参与 Stage A 邻域召回（环检测降级的边不参与，仅溯源可见）。"""
        return self.status == EDGE_STATUS_ACTIVE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TopicEdge":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in allowed})


@dataclass
class SourceRef:
    """Stage A 输出的一个源节点（附分项分，便于埋点与论文表格）。"""

    node_id: str
    strength: float = 0.0        # 静态边强度
    relevance: float = 0.0       # 动态 query 相关度
    src_score: float = 0.0       # λ·strength + (1−λ)·relevance
    quota: int = 0               # 硬配额（quota_mode=strength 时有意义）
    weight: float = 0.0          # 软偏置用的归一化权重
    via_edge: str = ""           # 经由哪条边（溯源）

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SourceSelection:
    """Stage A 的完整产物（ScopeSpec 的可解释版本）。"""

    cur_node: str
    sources: list[SourceRef] = field(default_factory=list)
    mode: str = "soft_bias"
    lambda_: float = 0.7
    depth: int = 1
    degraded_static: bool = False     # 是否因 rel 方差过低退化为纯静态
    # ★ D-067：退化判据的两个观测量暴露出来（供审计/复标）。
    #   旧实现 `rel_var_threshold=0.02` 是占位值、从未标定；余弦相关度方差实际量级仅
    #   2.7e-4 ~ 5.9e-3，0.02 **必然**触发退化 → λ 被强行置 1.0（纯静态）→ strength=0 的
    #   语义扩展候选永远排不进 top-k。已在 config.py 用 LoCoMo conv0 实测标定 p10=5e-4
    #   （退化率降到 ~12%，保留"真无区分度才退化"的保护）。live 路径以 config 值为准，
    #   此处默认值同步为 5e-4 以免误导（D-067 收口）。
    rel_var: float = 0.0              # 本次源相关度（cosine）的方差
    rel_var_threshold: float = 5e-4   # 本次实际使用的退化阈值（D-067 标定：原 0.02 退化率 100%）
    rejected_edges: list[str] = field(default_factory=list)   # 环检测拒绝的 edge_id
    folded: dict[str, str] = field(default_factory=dict)      # 版本折叠映射
    semantic_expanded: list[str] = field(default_factory=list)
    # D-051：由「语义源扩展」补进候选池的节点（不在图邻域内，strength=0）。
    # 埋点用：可据此统计"语义扩展救回了多少原本不可达的源"。
    reason: str = ""

    @property
    def node_ids(self) -> list[str]:
        return [s.node_id for s in self.sources]

    def score_of(self, node_id: str) -> float:
        for s in self.sources:
            if s.node_id == node_id:
                return s.src_score
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cur_node": self.cur_node,
            "mode": self.mode,
            "lambda": self.lambda_,
            "depth": self.depth,
            "degraded_static": self.degraded_static,
            "n_sources": len(self.sources),
            "sources": [s.to_dict() for s in self.sources],
            "rejected_edges": list(self.rejected_edges),
            "folded": dict(self.folded),
            "semantic_expanded": list(self.semantic_expanded),
            "reason": self.reason,
            # D-067：退化判据观测量（标定 rel_var_threshold 用）
            "rel_var": self.rel_var,
            "rel_var_threshold": self.rel_var_threshold,
        }


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def cosine(a: Optional[list[float]], b: Optional[list[float]]) -> Optional[float]:
    """纯 Python 余弦相似度（不依赖 numpy，便于单测；节点数少，性能足够）。"""
    if a is None or b is None or len(a) == 0 or len(b) == 0 or len(a) != len(b):
        return None
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return None
    return dot / ((na ** 0.5) * (nb ** 0.5))
