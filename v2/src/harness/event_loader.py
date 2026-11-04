"""Super-agent 领域对象 -> SRTP 共享记忆池的**三层映射**（GT 构造生命线）。

依据：`dsh-superagent-prototype` docs/001-domain.md（VERIFIED_FULLTEXT，官方一手）。
映射契约（02 §4.2 / 03 v1.1）：
    Trigger                  -> MemoryItem   （事件/结论/历史 QA 作记忆条目）
    Thread                   -> GraphNode    （topic 节点）
    Ticket                   -> GraphNode    （授权工作单元节点）
    Subscription (多对多)    -> GraphEdge    （thr->tkt, etype=subscribes）
    Correlation (只加上下文) -> GraphEdge    （thr<->thr, etype=references）
    Ticket 所属 Worker       -> owner_agent  （配额载体）

诚实边界（必须保留）：
- 本模块是**契约层**：输入为领域对象记录（dict），**不假设真实 SQLite 表结构**；
  `from_sqlite()` 待接真实库时按 schema 校准（T1.2 实测项，当前未验证）。
- `importance` 是确定性代理（内容长度 + 是否来自白名单 actor），真实系统应由
  Policy / Mandate strength 映射，待校准。
- **决策 3（Kill，涂总 2026-11-05 确认）**：`owner_agent` / `privacy_flag` 是
  **给定前置条件**（硬约束过滤的输入），不是被优化的输出；本模块不产生任何
  边界划分决策、不新增越界/泄露指标。
- 不做 LLM 调用；GT 由 gt_generator 基于映射结果程序化生成。

运行/测试：见 `v2/scripts/test_t1_2_event_loader.py`
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

_ROOT = Path(__file__).resolve().parents[2]   # v2/
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from scheduler.models import GraphEdge, GraphNode, MemoryItem, QueryContext  # noqa: E402
from scheduler.shared_pool import SharedMemoryPool  # noqa: E402

# 边强度静态（继承旧工程：不在 per-query 重算）
EDGE_STRENGTH = {
    "subscribes": 0.9,     # Ticket 订阅 Thread
    "references": 0.5,     # Correlation：只加上下文、不路由
    "derives_from": 0.9,
    "depends_on": 0.8,
    "similar_to": 0.3,
}


@dataclass
class TriggerRecord:
    """官方概念：一条不可变事件，属于一或多个 Threads，带 actor。"""
    trigger_id: str
    thread_ids: List[str]
    actor: str
    kind: str                      # message | review_comment | ci_result | qa | fact
    content: str
    timestamp: float
    source: str = "github"
    privacy_flag: bool = False     # 给定前置条件（决策 3）
    conflict_group: Optional[str] = None
    allowlisted: bool = True


@dataclass
class ThreadRecord:
    thread_id: str
    topic: str
    source: str
    created_at: float


@dataclass
class TicketRecord:
    ticket_id: str
    worker_id: str                # -> owner_agent
    thread_ids: List[str]
    status: str = "open"          # open | ended
    scope: str = ""


@dataclass
class SubscriptionRecord:
    """官方概念：Ticket <-> Thread 多对多，由 Thread 持有。"""
    ticket_id: str
    thread_id: str


@dataclass
class CorrelationRecord:
    """官方概念：共享一个 Trigger 的 Threads 间关系；只加上下文，不路由。"""
    thread_a: str
    thread_b: str
    via_trigger: str


@dataclass
class MappingResult:
    pool: SharedMemoryPool
    nodes: List[GraphNode] = field(default_factory=list)
    edges: List[GraphEdge] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def node_ids(self) -> Set[str]:
        return {n.node_id for n in self.nodes}


def _importance_proxy(tr: TriggerRecord) -> float:
    """确定性代理：内容长度 + 白名单 actor。真实系统应由 Policy/Mandate 映射。"""
    base = min(1.0, len(tr.content) / 200.0)
    return round(base + (0.2 if tr.allowlisted else 0.0), 4)


def _owner_for_trigger(tr: TriggerRecord, subs: List[SubscriptionRecord],
                       tickets: Dict[str, TicketRecord]) -> Tuple[str, int]:
    """经 Thread -> Subscription -> Ticket 找到该 Trigger 扇出到的 Worker。

    返回 (owner_agent, n_owners)。多 owner 时取第一个 open Ticket 的 worker，
    并在 diagnostics 里如实记录多归属数（不捏造单一归属）。
    """
    th = set(tr.thread_ids)
    owners: List[str] = []
    for s in subs:
        if s.thread_id in th and s.ticket_id in tickets:
            t = tickets[s.ticket_id]
            if t.status == "open":
                owners.append(t.worker_id)
    uniq = list(dict.fromkeys(owners))
    return (uniq[0] if uniq else tr.actor), len(uniq)


def build_mapping(triggers: Iterable[TriggerRecord],
                  threads: Iterable[ThreadRecord],
                  tickets: Iterable[TicketRecord],
                  subscriptions: Iterable[SubscriptionRecord],
                  correlations: Iterable[CorrelationRecord] = ()) -> MappingResult:
    """三层映射主入口。幂等：同一 trigger_id 重复输入只产生一条 MemoryItem
    （对应官方「Accepting a Trigger twice creates one Ticket」的幂等语义）。
    """
    trs, ths, tks, subs, corrs = (list(x) for x in
                                  (triggers, threads, tickets, subscriptions, correlations))
    ticket_by_id = {t.ticket_id: t for t in tks}
    thread_by_id = {t.thread_id: t for t in ths}

    result = MappingResult(pool=SharedMemoryPool())

    # --- Thread / Ticket -> GraphNode ---
    for t in ths:
        result.nodes.append(GraphNode(
            node_id=f"thr:{t.thread_id}", topic=t.topic,
            owner_agent=_primary_worker(t.thread_id, subs, ticket_by_id)))
    for t in tks:
        result.nodes.append(GraphNode(
            node_id=f"tkt:{t.ticket_id}", topic=t.scope or t.ticket_id,
            owner_agent=t.worker_id))

    # --- Subscription / Correlation -> GraphEdge（强度静态）---
    for s in subs:
        result.edges.append(GraphEdge(
            src=f"thr:{s.thread_id}", dst=f"tkt:{s.ticket_id}",
            etype="subscribes", strength=EDGE_STRENGTH["subscribes"]))
    for c in corrs:
        result.edges.append(GraphEdge(
            src=f"thr:{c.thread_a}", dst=f"thr:{c.thread_b}",
            etype="references", strength=EDGE_STRENGTH["references"]))

    # --- Trigger -> MemoryItem ---
    seen: Set[str] = set()
    duplicates = 0
    multi_owner = 0
    for tr in trs:
        if tr.trigger_id in seen:
            duplicates += 1
            continue
        seen.add(tr.trigger_id)
        owner, n_owner = _owner_for_trigger(tr, subs, ticket_by_id)
        if n_owner > 1:
            multi_owner += 1
        deps = [f"thr:{tid}" for tid in tr.thread_ids if tid in thread_by_id]
        result.pool.add(MemoryItem(
            mem_id=f"trg:{tr.trigger_id}",
            content=tr.content,
            owner_agent=owner,
            type=tr.kind,
            timestamp=tr.timestamp,
            importance=_importance_proxy(tr),
            privacy_flag=tr.privacy_flag,
            dependencies=deps,
        ))

    result.diagnostics = {
        "n_triggers_in": len(trs),
        "n_memories": len(result.pool),
        "n_duplicate_triggers": duplicates,
        "n_multi_owner_triggers": multi_owner,
        "n_threads": len(ths),
        "n_tickets": len(tks),
        "n_subscriptions": len(subs),
        "n_correlations": len(corrs),
        "n_edges": len(result.edges),
        "importance_is_proxy": True,
        "owner_is_precondition": True,      # 决策 3
        "sqlite_adapter": "NOT_IMPLEMENTED",  # T1.2 待实测
    }
    return result


def _primary_worker(thread_id: str, subs: List[SubscriptionRecord],
                    ticket_by_id: Dict[str, TicketRecord]) -> str:
    for s in subs:
        if s.thread_id == thread_id and s.ticket_id in ticket_by_id:
            return ticket_by_id[s.ticket_id].worker_id
    return "unassigned"


def hard_filter(memories: Iterable[MemoryItem],
                allow_private: bool = False) -> List[MemoryItem]:
    """决策 3 定稿：边界是**给定前置条件**，走硬约束过滤，不进打分、不作为
    被优化输出。这里只做最朴素的 privacy_flag 过滤示例。
    """
    return [m for m in memories if allow_private or not m.privacy_flag]


def make_long_horizon_episode(seed: int = 42, span_days: float = 90.0,
                              n_relevant: int = 5) -> Dict[str, Any]:
    """决策 2 落地：构造第 6 场景 `long_horizon`（跨月）的一个 episode。

    构造三类干扰（官方 8.1「跨月长程记忆是主要瓶颈」的现实形态）：
      ① 陈旧：同主题但 timestamp 很老；
      ② 冲突：同 conflict_group 但结论相反；
      ③ 淘汰候选：低 importance。
    GT = 当前 query 真正依赖的记忆子集，**程序化生成**（零人工编造）。

    沿用现有指标族（recall@K / MRR / nDCG + eviction_correctness），
    **不新增假设、不新增指标族**（挂 H5 / H3）。
    """
    from infra.rng import fork_rng
    import random as _random

    with fork_rng(seed):
        rnd = _random.Random(seed)
        day = 86400.0
        t_now = span_days * day
        # 真实化 node topic（E6#5）：让节点 embedding 有区分度，
        # 否则 "topic-i" 在真实 embedding 下余弦都趋近、选源信号全丢。
        _TOPICS = [
            "backend service deployment and runtime config",
            "database schema and connection pool tuning",
            "frontend build pipeline and CI",
            "auth service and token rotation",
            "logging and observability setup",
            "incident postmortem and rollback",
        ]
        threads = [ThreadRecord(f"T{i}", _TOPICS[i], "github", i * day)
                   for i in range(6)]
        tickets = [TicketRecord(f"K{i}", f"worker-{i % 3}", [f"T{i}"], "open",
                                f"scope-{i}") for i in range(6)]
        subs = [SubscriptionRecord(f"K{i}", f"T{i}") for i in range(6)]
        # 多对多证据：K0 也订阅 T1
        subs.append(SubscriptionRecord("K0", "T1"))
        corrs = [CorrelationRecord("T0", "T1", "shared-trigger")]
        # 让 query 节点 T0 拥有入边邻居（T1-T4）：修复 e2e「死图」，
        # 使 SourceSelector 的图选源分支真正参与（E6#5）。
        # 注：REL1-4 分别挂在 T1-T4，图路由恰好覆盖 GT 主体（REL0 在 T0 自身，由语义兜底）。
        corrs += [CorrelationRecord(f"T{i}", "T0", f"shared-trigger-{i}")
                  for i in range(1, 5)]

        triggers: List[TriggerRecord] = []
        gt: Set[str] = set()

        # GT：跨月分布的相关记忆（早期 2 条 + 近期 3 条）
        for i in range(n_relevant):
            ts = (2 + 8 * i) * day if i < 2 else (span_days - 10 + i) * day
            tid = f"REL{i}"
            triggers.append(TriggerRecord(
                tid, [f"T{i % 6}"], f"worker-{i % 3}", "fact",
                f"relevant fact {i} for the current query", ts,
                privacy_flag=False, conflict_group="g-rel", allowlisted=True))
            gt.add(f"trg:{tid}")

        # ① 陈旧干扰：同主题、很老、语义近似但已过期
        for i in range(8):
            triggers.append(TriggerRecord(
                f"STALE{i}", [f"T{i % 6}"], "worker-0", "fact",
                f"relevant fact {i} stale version", (1 + i) * day,
                conflict_group="g-rel", allowlisted=True))
        # ② 冲突干扰：同 group 但结论相反
        for i in range(4):
            triggers.append(TriggerRecord(
                f"CONF{i}", [f"T{i % 6}"], "worker-1", "fact",
                f"relevant fact {i} contradictory conclusion", (20 + i) * day,
                conflict_group="g-rel", allowlisted=True))
        # ③ 低重要度淘汰候选
        for i in range(6):
            triggers.append(TriggerRecord(
                f"LOW{i}", [f"T{i % 6}"], "worker-2", "message",
                "ok", (30 + i) * day, allowlisted=False))

        mapping = build_mapping(triggers, threads, tickets, subs, corrs)
        qctx = QueryContext(
            query="what is the current conclusion of topic relevant facts?",
            agent_role="worker-0", task_stage="long_horizon",
            budget=len(gt), node_id="thr:T0")

        return {
            "scene": "long_horizon",
            "mapping": mapping,
            "qctx": qctx,
            "gt": gt,
            "K": len(gt),
            "span_days": span_days,
            "n_distractors": {"stale": 8, "conflict": 4, "low_importance": 6},
            "gt_is_programmatic": True,
            "diagnostics": mapping.diagnostics,
        }
