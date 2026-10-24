"""调度编排（§4.6，FR-5/6/7 总装配）+ 图架构 Stage A（优化方案 §4）。

MemoryCoordinator 持节点私有记忆（resident_pool，per-user 真池）+ 检索插件（retriever）
+ 四维打分器 + 混合权重 + 选择器 + 共享池；按 (user_id, session_id) 隔离。
不持有 ReMeMiddleware（检索由 retriever 在常驻池上接管，D-9）。

V3.0（图架构）新增：
- **Stage A 选源**：`source_selector.select(cur_node, query_emb, K)` → 源集合 + 配额/偏置；
  候选召回被限定在 **邻域源节点的记忆并集**（大池按 `owner_node` 标记过滤，零拷贝）。
- **软偏置**：`final += μ · src_score(owner_node)`（`quota_mode=soft_bias`）。
- **硬配额**：先按每源配额预筛候选（`strength`/`uniform`），再走原选择器。
- **query_emb 透传**：修正既有缺陷 —— 原实现未把 `query_emb` 传给检索器，
  导致 `retriever.vector` 退化为按 `vector_score`（恒为 0）的稳定排序 = 等价于 `retriever.full`。
- `graph_enabled=False` 时**代码路径与改造前一致**（不进入 Stage A，不查 node_index）。
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Optional

from .attention import ALL_DIMS, MemoryCandidate, MultiHeadAttentionMemoryScorer
from .condition import ConditionKey
from .retriever import BaseRetriever
from .selector import ActionSelector
from .shared_pool import SharedMemoryPool
from .weights import HybridWeightCalculator


@dataclass
class ScheduleResult:
    """一次调度决策的结果（供埋点与注入）。"""

    query: str
    query_emb: Any = None
    task_tag: Optional[str] = None
    condition_key: Optional[ConditionKey] = None
    weights: dict[str, float] = field(default_factory=dict)
    candidates: list[MemoryCandidate] = field(default_factory=list)
    scored: list[dict] = field(default_factory=list)
    kept: list[MemoryCandidate] = field(default_factory=list)
    discarded: list[MemoryCandidate] = field(default_factory=list)
    compression_ratio: float = 0.0
    latency_ms: dict[str, float] = field(default_factory=dict)
    enabled_dims: Optional[set[str]] = None
    # ---- 图架构 / 三角均衡 新增字段（附加，不影响既有消费方）----
    graph_enabled: bool = False
    cur_node: str = "main"
    sources: list[dict] = field(default_factory=list)     # Stage A 源明细
    src_scores: dict[str, float] = field(default_factory=dict)
    scope_size: int = 0                                   # 邻域候选池规模
    scope_ratio: float = 0.0                              # kept / scope_size
    quota_dropped: int = 0                                # 被硬配额筛掉的候选条数（D-030）
    # ---- D-084 跨 agent 本体 ----
    cur_agent: str = ""                                   # 当前发起调度的 agent
    n_access_filtered: int = 0                            # 因访问边界被剔除的候选条数
    stage_a: dict = field(default_factory=dict)
    perf_tier: str = ""
    llm_calls: int = 0
    embed_calls_miss: int = 0
    injected_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "task_tag": self.task_tag,
            "condition_key": (
                "|".join(x or "" for x in self.condition_key.to_tuple())
                if self.condition_key else None
            ),
            "weights": self.weights,
            "candidate_count": len(self.candidates),
            "kept_count": len(self.kept),
            "discarded_count": len(self.discarded),
            "compression_ratio": self.compression_ratio,
            "latency_ms": self.latency_ms,
            "enabled_dims": sorted(self.enabled_dims) if self.enabled_dims else None,
            # ---- 图 / 均衡埋点 ----
            "graph_enabled": self.graph_enabled,
            "cur_node": self.cur_node,
            "sources": self.sources,
            "src_scores": self.src_scores,
            "scope_size": self.scope_size,
            "scope_ratio": self.scope_ratio,
            # D-084：判据值暴露出来供审计（否则"边界有没有生效"无法验证）
            "cur_agent": self.cur_agent,
            "n_access_filtered": self.n_access_filtered,
            "stage_a": self.stage_a,
            "perf_tier": self.perf_tier,
            "llm_calls": self.llm_calls,
            "embed_calls_miss": self.embed_calls_miss,
            "injected_tokens": self.injected_tokens,
        }


class MemoryCoordinator:
    def __init__(self, resident_pool, retriever: BaseRetriever,
                 scorer: Optional[MultiHeadAttentionMemoryScorer] = None,
                 weights: Optional[HybridWeightCalculator] = None,
                 selector: Optional[ActionSelector] = None,
                 shared_pool: Optional[SharedMemoryPool] = None,
                 user_id: str = "", session_id: str = "",
                 logger=None,
                 source_selector=None, graph_cfg=None, budget=None):
        self.resident_pool = resident_pool
        self.retriever = retriever
        self.scorer = scorer or MultiHeadAttentionMemoryScorer()
        self.weights = weights or HybridWeightCalculator()
        self.selector = selector or ActionSelector()
        self.shared_pool = shared_pool or SharedMemoryPool()
        self.user_id = user_id
        self.session_id = session_id
        self.logger = logger  # ScheduleLogger（可选）
        # ---- 图架构（可为 None → 完全等价于改造前）----
        self.source_selector = source_selector
        self.graph_cfg = graph_cfg
        self.budget = budget
        self._accepts_query_emb = _accepts_query_emb(self.retriever)
        # 注入上限 K：优先取选择器自己的 max_shared（selector.full），
        # 其次取 top_k（selector.topk 等固定 K 选择器），最后回退 10。
        # 语义：K = "本轮最多注入多少条"，Stage A 的硬配额之和以它为准。
        self.injection_cap = int(
            getattr(self.selector, "max_shared", 0)
            or getattr(self.selector, "top_k", 0)
            or 10)

    @property
    def graph_enabled(self) -> bool:
        return self.source_selector is not None and bool(
            getattr(self.graph_cfg, "enabled", True))

    # ------------------------------------------------------------------

    def schedule(self, query: str, query_emb, task_tag: Optional[str],
                 now: float, enabled_dims: Optional[set[str]] = None,
                 condition: Optional[ConditionKey] = None,
                 top_k: int = 50, cur_node: str = "main",
                 quota_mode: Optional[str] = None,
                 quota_mu: Optional[float] = None,
                 manual_sources=None,
                 lambda_override: Optional[float] = None,
                 cur_agent: Optional[str] = None,
                 enforce_access: bool = False) -> ScheduleResult:
        """① (Stage A 选源) → ② 常驻池召回 → ③ 四维打分 → ④ 选择 → ⑤ 共享池 → ⑥ 埋点。

        D-084：`enforce_access=True` 时在 **② 之后、③ 之前**按访问边界剔除越界记忆 ——
        越界记忆不参与打分排序、不占注入名额、绝不进入注入集。
        这是"跨 agent 记忆分配"区别于普通检索调度的核心约束。
        """
        res = ScheduleResult(query=query, query_emb=query_emb, task_tag=task_tag,
                             condition_key=condition, enabled_dims=enabled_dims,
                             cur_node=cur_node, graph_enabled=self.graph_enabled,
                             cur_agent=cur_agent or "")
        cfg = self.graph_cfg
        gc = getattr(cfg, "graph", cfg) if cfg is not None else None   # 兼容传整配置

        # ---------------- Stage A：选源（图架构特有）----------------
        sel = None
        bonus: dict[str, float] = {}
        mode = quota_mode or (getattr(gc, "quota_mode", "soft_bias") if gc else "soft_bias")
        mu = float(quota_mu if quota_mu is not None
                   else (getattr(gc, "quota_mu", 0.2) if gc else 0.2))
        if self.graph_enabled:
            t0 = _now_ms()
            # D-070：记忆级源 relevance（topic 级 emb 是摘要语义，分辨率不足）
            node_rel = self._memory_level_relevance(gc, query_emb)
            sel = self.source_selector.select(
                cur_node, _to_list(query_emb), K=self.injection_cap,
                mode=mode, lambda_override=lambda_override,
                manual_sources=manual_sources, node_relevance=node_rel,
            )
            res.sources = [s.to_dict() for s in sel.sources]
            res.src_scores = {s.node_id: round(s.src_score, 6) for s in sel.sources}
            res.stage_a = sel.to_dict()
            res.latency_ms["stage_a"] = _now_ms() - t0
            # D-032：**所有配额模式都叠加源软偏置**（原先只有 soft_bias 模式算）。
            # 理由（S-C 实测）：链式依赖场景里相关记忆"字面不相似"（语义分天然低），
            # 仅靠硬配额管带宽救不回来 —— 它们在源内 final 排名就靠后。
            # 源软偏置 μ·src_score 是**图结构先验的直接注入**：来自高价值源的记忆
            # 应获得加成，这才是"多对多选源"对 Stage B 排序的实际贡献。
            # 硬配额管"带宽分配"，软偏置管"结构加成"，两者互补而非互斥。
            bonus = self.source_selector.bonus_map(sel, mu)

        # ---------------- ② 候选召回（限定邻域源，可选）----------------
        t0 = _now_ms()
        scope = self.resident_pool
        scope_nodes: list[str] = []
        if self.graph_enabled and sel is not None and sel.sources:
            scope_nodes = list(sel.node_ids)
            fallback = bool(getattr(gc, "fallback_all", True)) if gc else True
            scope = self.resident_pool.visible_from(scope_nodes, fallback_all=fallback)
        res.scope_size = _safe_len(scope)
        scoped = self.graph_enabled and bool(scope_nodes)
        candidates = self._recall(query, scope, top_k, query_emb, scoped=scoped)
        # D-084 访问边界：越界记忆在**打分前**剔除（不参与排序、不占名额、绝不注入）
        if enforce_access:
            before = len(candidates)
            candidates = [c for c in candidates if _readable_by(c, cur_agent)]
            res.n_access_filtered = before - len(candidates)
        res.candidates = candidates
        res.latency_ms["recall"] = _now_ms() - t0

        # ---------------- ③ 混合权重（先验由中间件提前 set_prior）--------
        t0 = _now_ms()
        cond = condition or ConditionKey()
        weights = self.weights.calculate(query_emb, cond)
        res.weights = weights
        res.latency_ms["weights"] = _now_ms() - t0

        # ---------------- ② 四维打分 + 重算 final ----------------
        t0 = _now_ms()
        if hasattr(self.scorer, "score_batch"):
            # 批级打分器（如 attention.normalized）：final 在批内融合阶段已算好
            # （门控无区分度维 + 权重重分配 + 批内归一化），此处只需叠加源软偏置。
            batch = self.scorer.score_batch(query_emb, candidates, now, task_tag,
                                            weights, enabled_dims=enabled_dims)
            for c, sc in zip(candidates, batch):
                owner = getattr(c, "owner_node", "main") or "main"
                b = bonus.get(owner, 0.0)
                if b:
                    sc["final"] = sc["final"] + b
                sc["src_score"] = res.src_scores.get(owner, 0.0)
                res.scored.append({"memory": c, "score": sc, "via_source": owner})
        else:
            # D-082 修复：coordinator 用 HybridWeightCalculator 权重（weights）重组合成 final，
            # 但原先**未对 weights 按 enabled_dims 掩码**，导致 scorer 内部已置 0 的禁用维
            # 在此被完整权重 × 原始子分重新计入 → 禁用任意维度完全无效（与基线逐位相同）。
            # 修复：重组时只用 enabled_dims 内的维，并对存活维权重重新归一化（与 scorer 内部一致）。
            dims = set(enabled_dims) if enabled_dims else set(ALL_DIMS)
            eff_w = {d: float(weights.get(d, 0.0)) for d in dims}
            wsum = sum(eff_w.values()) or 1.0
            for c in candidates:
                sc = self.scorer.score(query_emb, c, now, task_tag, enabled_dims=enabled_dims)
                total = sum(eff_w[d] * sc[d] for d in eff_w) / wsum
                owner = getattr(c, "owner_node", "main") or "main"
                b = bonus.get(owner, 0.0)
                if b:
                    total += b
                sc["final"] = total
                sc["src_score"] = res.src_scores.get(owner, 0.0)
                res.scored.append({"memory": c, "score": sc, "via_source": owner})
        res.latency_ms["scoring"] = _now_ms() - t0

        # ---------------- ⑤ 源配额 → 写入每条候选（**不截断候选**，D-031）----------------
        # ⚠️ D-031：硬配额原先在候选阶段"每源取前 quota 条"截断，且 Σquota 恰好 = K，
        #    等于**把选择提前做掉了** —— Stage B 的语义排序完全没有作用空间。
        #    实测后果：S-C（链式依赖）里字面不相似的相关记忆（语义分低）在源内排不进
        #    前 quota 就被剔除，候选命中率从"应有的全量"掉到 0.19。
        #    正确语义：**配额是 kept 阶段的带宽约束**（每源最多贡献 quota 条），
        #    候选保持全量让 Stage B 打分排序，再由配额约束型选择器决定最终注入集。
        qmap: dict[str, int] = {}
        if self.graph_enabled and mode in ("strength", "uniform") and sel is not None:
            qmap = {s.node_id: max(1, int(s.quota)) for s in sel.sources}
        for item in res.scored:
            item["score"]["_quota"] = qmap.get(item["via_source"] or "", 0)

        # ---------------- ④ 动作选择 ----------------
        t0 = _now_ms()
        sel_res = self.selector.select(res.scored)
        res.kept = [m["memory"] for m in sel_res["kept"]]
        res.discarded = [m["memory"] for m in sel_res["discarded"]]
        res.compression_ratio = self.selector.compression_ratio(sel_res)
        res.scope_ratio = len(res.kept) / res.scope_size if res.scope_size else 0.0
        res.latency_ms["select"] = _now_ms() - t0

        # ---------------- ⑤ 写入共享池（频率计数同步到常驻池）------------
        final_by_id = {s["memory"].memory_id: s["score"]["final"] for s in res.scored}
        for m in res.kept:
            self.shared_pool.add({
                "memory_id": m.memory_id, "text": m.text, "path": m.path,
                "start_line": m.start_line, "end_line": m.end_line,
                "score": final_by_id.get(m.memory_id, 0.0),
                "timestamp": m.timestamp,
                "owner_node": getattr(m, "owner_node", "main"),   # 图架构附加字段
            })
            self.resident_pool.mark_access(m.memory_id)

        res.latency_ms["total"] = sum(res.latency_ms.values())

        # ---------------- 成本计数 ----------------
        if self.budget is not None:
            res.perf_tier = self.budget.tier
            c = self.budget.counters()
            res.llm_calls, res.embed_calls_miss = c["llm_calls"], c["embed_calls_miss"]
            res.injected_tokens = _estimate_tokens([m.text for m in res.kept])

        # ---------------- ⑥ L3 埋点 ----------------
        if self.logger is not None:
            self.logger.log_schedule(res.to_dict())
        return res

    # ------------------------------------------------------------------

    def _memory_level_relevance(self, gc, query_emb) -> Optional[dict]:
        """D-070：按"节点下**记忆**与 query 的余弦"给节点打分，替代 topic 级 emb。

        topic 级 emb 是会话**摘要**语义，而选源真正要回答的是"这个节点下有没有与
        query 相关的记忆" —— 两者差一层，前者分辨率不足（oracle 0.9029 vs 纯语义 ~0.40
        的缺口里，这部分是**可修复**的表征损失，不是方法上限）。

        返回 `{node_id: rel}`，`source_relevance == "topic"` 或无可算向量时返回 None
        （None 表示"不覆盖"，选源器回落 topic 级 —— 保证默认行为逐位不变）。
        """
        mode = str(getattr(gc, "source_relevance", "topic") or "topic")
        if mode == "topic" or query_emb is None:
            return None
        q = _to_list(query_emb)
        if not q:
            return None
        try:
            import numpy as np
        except Exception:                       # pragma: no cover - numpy 必装，兜底而已
            return None
        try:
            store = self.source_selector.store
            nodes = list(store.nodes())
        except Exception:
            return None

        qv = np.asarray(q, dtype=np.float32)
        qn = float(np.linalg.norm(qv)) or 1.0
        qv = qv / qn
        out: dict[str, float] = {}
        for node in nodes:
            recs = self.resident_pool.by_node(node.node_id)
            embs = [np.asarray(r.embedding, dtype=np.float32)
                    for r in recs if getattr(r, "embedding", None) is not None]
            if not embs:
                continue
            M = np.stack(embs)
            M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
            sims = M @ qv
            if mode == "memory_top3":
                top = np.sort(sims)[::-1][:3]
                out[node.node_id] = float(top.mean())
            else:                                # memory_max
                out[node.node_id] = float(sims.max())
        return out or None

    def _recall(self, query: str, scope, top_k: int, query_emb, scoped: bool = False):
        """召回。

        - **限定范围（图开启且有源）**：走范围内**精确余弦** —— 因为检索器绑定的
          faiss 索引是全池的，用它会静默丢掉范围外排位靠后的范围内条目（实测缺陷）。
        - **不限范围（含 graph.enabled=False 的全部路径）**：对支持 `query_emb` 的
          检索器透传（修正原实现未透传导致 `retriever.vector` 退化为写入序的问题）。
        """
        if scoped:
            from .graph.view import exact_in_scope_recall
            return exact_in_scope_recall(query_emb, scope.all(), top_k)
        if self._accepts_query_emb:
            return self.retriever.recall(query, scope, top_k=top_k, query_emb=query_emb)
        return self.retriever.recall(query, scope, top_k=top_k)

    def dispatch(self, sub_agent, top_k: int = 10) -> list[dict]:
        """共享池 top() 全量（≤10）格式化后交下游节点中间件注入 HintBlock。"""
        return self.shared_pool.top()[:top_k]

    def bookmark(self, memory: MemoryCandidate) -> dict:
        """生成书签：{path, start_line, end_line, snapshot_text, created_at}（FR-8）。"""
        return {
            "path": memory.path,
            "start_line": memory.start_line,
            "end_line": memory.end_line,
            "snapshot_text": memory.text,
            "created_at": _now_ms(),
        }


# ------------------------------------------------------------------ helpers


def _readable_by(mem, agent_id: Optional[str]) -> bool:
    """D-084 访问边界判据：某条记忆对某个 agent 是否可读。

    public     -> 任何 agent 可读
    private    -> 仅该记忆所属 agent（agent_id）可读
    restricted -> 仅 agent_scope 白名单内的 agent 可读

    ★ 缺失字段时一律按 public 处理：旧数据集/旧调用逐位不变（零回归的前提）。
    """
    acc = getattr(mem, "access", "public") or "public"
    if acc == "public":
        return True
    if not agent_id:          # 未知当前 agent → 保守放行（交由上层决定是否开启）
        return True
    if acc == "private":
        return getattr(mem, "agent_id", "") == agent_id
    if acc == "restricted":
        return agent_id in (getattr(mem, "agent_scope", None) or [])
    return True


def _accepts_query_emb(retriever) -> bool:
    try:
        params = inspect.signature(retriever.recall).parameters
    except (TypeError, ValueError):
        return False
    return "query_emb" in params


def _safe_len(scope) -> int:
    try:
        return int(len(scope.all()))
    except Exception:  # noqa: BLE001 - 视图统计失败不影响主链路
        return 0


def _to_list(vec) -> Optional[list[float]]:
    if vec is None:
        return None
    if isinstance(vec, list):
        return vec
    tolist = getattr(vec, "tolist", None)
    if callable(tolist):
        try:
            return list(tolist())
        except Exception:  # noqa: BLE001
            return None
    try:
        return [float(x) for x in vec]
    except Exception:  # noqa: BLE001
        return None


def _apply_hard_quota(scored: list[dict], sel) -> list[dict]:
    """硬配额筛选（**在打分之后**执行，按 `final` 而非原始召回序分配带宽）。

    D-030 修正：原实现在打分前按"源内召回序（纯语义）"取前 quota 条，
    使配额无法感知 time/task 等维度的信息 —— S-B（口径隔离）里某个源内
    唯一匹配口径的记忆因纯语义序靠后而被提前剔除，导致该组完全失手。
    现在改为：**源内按 final 降序取前 quota 条**，再按源顺序拼回
    （保持"先选源再选记忆"的可解释性：源顺序 = src_score 降序）。
    """
    by_node: dict[str, list[dict]] = {}
    for item in scored:
        by_node.setdefault(item.get("via_source") or "main", []).append(item)
    out: list[dict] = []
    seen: set[str] = set()
    for s in sel.sources:
        pool = by_node.get(s.node_id, [])
        pool.sort(key=lambda x: x["score"].get("final", 0.0), reverse=True)
        for item in pool[: max(1, int(s.quota))]:
            mid = item["memory"].memory_id
            if mid not in seen:
                seen.add(mid)
                out.append(item)
    return out


def _estimate_tokens(texts: list[str]) -> int:
    """粗略 token 估算（中文 ~1.5 字/token）。仅用于成本埋点，不作计费依据。"""
    n = sum(len(t or "") for t in texts)
    return int(n / 1.5)


def _now_ms() -> float:
    import time
    return time.time() * 1000.0
