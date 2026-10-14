"""Stage A：选源（§4.1）—— 图相对主下游节点**唯一新增的算法含量**。

管线：
    邻域展开(depth) → 版本折叠 → 环降级边排除 → 源打分 → 源裁剪(topk) → 配额/偏置

源打分（**strength 静态 + relevance 动态**，2026-09-07 定案）：
    src_score = λ · strength(edge(n_cur → s_i)) + (1 − λ) · cos(emb(topic_i), emb(q))
- `strength` 建边时一次算好，**本模块只读不写**（不 per-query 重算）。
- `emb(q)` 复用 Stage B 语义头本来要算的那一份 → 增量只有 m 次内积，亚毫秒，**零 LLM 成本**。
- 退化保护：各源 relevance 方差 < 阈值 → λ 置 1，退回纯静态。
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

from .graph_store import GraphStore
from .models import SourceRef, SourceSelection, cosine

QUOTA_MODES = ("none", "uniform", "strength", "soft_bias")


class SourceSelector:
    """Stage A 选源器。纯 CPU、可单测、零 LLM。"""

    def __init__(self, store: GraphStore, cfg=None):
        self.store = store
        self.cfg = cfg or _DefaultCfg()

    # ------------------------------------------------------------------

    def select(self, cur_node: str, query_emb: Optional[list[float]],
               K: int = 10, mode: Optional[str] = None,
               lambda_override: Optional[float] = None,
               manual_sources: Optional[Iterable[str]] = None,
               node_relevance: Optional[dict] = None) -> SourceSelection:
        """产出源集合与配额/权重。

        - `manual_sources` 非空 → `source_mode=manual`：用户直接指定源（上限仍是 source_topk）
        - `mode` 覆盖配置的 `quota_mode`
        - `lambda_override` 供均衡档 B3「纯静态」使用
        - `node_relevance`（D-070）：外部算好的**记忆级**源相关度 `{node_id: rel}`。
          提供时优先用它替代 `cos(emb(topic), emb(q))`；未覆盖的节点仍回落 topic 级。
        """
        c = self.cfg
        mode = mode or getattr(c, "quota_mode", "soft_bias")
        if mode not in QUOTA_MODES:
            raise ValueError(f"未知 quota_mode: {mode}（可用 {QUOTA_MODES}）")

        folded = self.store.fold_versions()
        cur = folded.get(cur_node, cur_node)

        sel = SourceSelection(cur_node=cur_node, mode=mode, depth=int(getattr(c, "depth", 1)))
        sel.folded = {k: v for k, v in folded.items() if k != v}

        # ① 邻域展开（沿**入边**取上游源节点；排除环降级边；strength_min 过滤弱边）
        #   邻域**不**包含 cur 自身 —— 自身记忆由 Stage B 直接可见，
        #   若把自身当源会与"多源"语义混淆（G2 单源时就成了"只看自己"，失去对照意义）。
        neigh = self.store.predecessors(
            cur, depth=int(getattr(c, "depth", 1)),
            strength_min=float(getattr(c, "strength_min", 0.0)),
            edge_types=getattr(c, "edge_types", None),
        )
        # 记录被 P0 环检测降级的边（溯源可见，不入邻域）
        sel.rejected_edges = [
            e.edge_id for e in self.store.edges()
            if not e.in_neighborhood and (e.src == cur or e.dst == cur)
        ]

        # D-070：relevance 统一入口 —— 优先记忆级（外部算好），未覆盖则回落 topic 级
        def _rel_for(nid: str):
            if node_relevance is not None:
                v = node_relevance.get(nid)
                if v is not None:
                    return float(v)
            node = self.store.get_node(nid)
            return cosine(node.emb if node else None, query_emb)

        # ② 源集合确定：manual 优先
        if manual_sources:
            wanted = list(dict.fromkeys(manual_sources))
            pool = {nid: e for nid, e in neigh}
            pairs = []
            for nid in wanted:
                real = folded.get(nid, nid)
                if real in pool:
                    pairs.append((real, pool[real]))
                elif self.store.get_node(real) is not None:
                    # 手动指定的源即使没有 active 边也允许（视为 strength=0 的弱源）
                    pairs.append((real, None))
        else:
            # D-069：use_graph_neighbors=False → 只留语义近邻（决定性对照用）
            pairs = list(neigh) if getattr(c, "use_graph_neighbors", True) else []
            # ①′ 语义源扩展（D-051）：图邻域之外的语义近邻也纳入候选源池。
            #   动机：LoCoMo 实测「入边邻居恒为 3」（建边 top-3 所致），source_topk=3 等于全选
            #   → src_score 从未参与选择（λ/topk/方差阈值调遍，src_hit 恒 0.2744）。
            #   oracle 选源 recall 0.9029 vs 实际 0.2303，瓶颈压倒性地在**选源可达性**。
            #   实测上界：语义 top-3 覆盖 67.7%、top-5 覆盖 80.6%（Jaccard 建边 top-3 仅 32.3%）。
            #   语义扩展**不取代图**：邻域节点仍带 typed 边强度（derives_from 等硬关系），
            #   语义近邻 strength=0，只靠 relevance 进入候选，两者在 src_score 里公平竞争。
            sem_k = int(getattr(c, "semantic_source_topk", 0) or 0)
            if sem_k > 0 and query_emb is not None:
                have = {nid for nid, _ in pairs} | {cur}
                scored = []
                for node in self.store.nodes():
                    nid = folded.get(node.node_id, node.node_id)
                    if nid in have or nid == cur:
                        continue
                    r = _rel_for(nid)          # D-070：记忆级优先
                    if r is None:
                        continue
                    scored.append((r, nid))
                scored.sort(key=lambda x: -x[0])
                for _r, nid in scored[:sem_k]:
                    pairs.append((nid, None))      # None = 无图边，strength 视为 0
                sel.semantic_expanded = [nid for _r, nid in scored[:sem_k]]

        if not pairs:
            sel.reason = "邻域为空（无 active 上游边）"
            return sel

        # ③ 源打分
        lam = float(lambda_override if lambda_override is not None
                    else getattr(c, "quota_lambda", 0.7))
        rels: list[float] = []
        for nid, _e in pairs:
            r = _rel_for(nid)                  # D-070：记忆级优先
            rels.append(r if r is not None else 0.0)
        var = _variance(rels)
        degraded = False
        thr = float(getattr(c, "rel_var_threshold", 5e-4))   # D-067 标定值，原 0.02 退化率 100%
        if var < thr:
            lam, degraded = 1.0, True          # 区分度不足 → 纯静态
        sel.lambda_ = lam
        sel.degraded_static = degraded
        sel.rel_var = var            # D-067：暴露判据观测量，供阈值标定
        sel.rel_var_threshold = thr

        refs: list[SourceRef] = []
        fill = str(getattr(c, "semantic_strength_fill", "zero") or "zero")
        for (nid, e), rel in zip(pairs, rels):
            if e is not None:
                st = float(e.strength)
            elif fill == "relevance":
                # D-069：无结构证据 → 用内容证据填补，而非判 0（判 0 是未检验的强先验）
                st = float(rel)
            else:
                st = 0.0
            refs.append(SourceRef(
                node_id=nid, strength=st, relevance=rel,
                src_score=lam * st + (1.0 - lam) * rel,
                via_edge=(e.edge_id if e is not None else ""),
            ))

        # ④ 源裁剪（top-k）
        #    注：`source_topk_full_cover` 为 D-028 遗留开关，默认 0（关闭）——
        #    F1 实测证明"小图不裁剪"对 G3/G4 零收益且会破坏 G2 的单源对照，已废弃。
        refs.sort(key=lambda r: r.src_score, reverse=True)
        topk = int(getattr(c, "source_topk", 3))
        full_cover = int(getattr(c, "source_topk_full_cover", 0) or 0)
        if topk > 0 and len(refs) > max(topk, full_cover):
            refs = refs[:topk]
        if not refs:
            sel.reason = "源裁剪后为空"
            return sel

        # ⑤ 权重 / 配额
        tau = float(getattr(c, "quota_tau", 0.5)) or 0.5
        w = _softmax([r.src_score / tau for r in refs])
        for r, wi in zip(refs, w):
            r.weight = wi
        min_q = int(getattr(c, "min_quota", 1))
        if mode == "strength":
            _assign_hard_quota(refs, w, K, min_q)
        elif mode == "uniform":
            _assign_hard_quota(refs, [1.0 / len(refs)] * len(refs), K, min_q)
        # `none`（G0/G1：邻域全量、不做源偏向）与 `soft_bias` 均不设硬配额：
        #   - none      → 无配额、无 bonus（源集合只用于限定检索范围）
        #   - soft_bias → 无配额，改用 μ·src_score 加性偏置（由 coordinator 施加）

        nb = _hist([self.store.get_edge(r.via_edge).type for r in refs if r.via_edge])
        sel.sources = refs
        sel.reason = (
            f"邻域 {len(neigh)} 源 → top{topk} 取 {len(refs)}；"
            f"λ={lam:.2f}{'(退化纯静态)' if degraded else ''}；"
            f"rel_var={var:.4f}；边型 {nb}"
        )
        return sel

    # ------------------------------------------------------------------

    def bonus_map(self, sel: SourceSelection, mu: float) -> dict[str, float]:
        """软偏置：源分 → 加到记忆 total 上的加性 bonus（按 owner_node 查表）。

        `μ=0` 时返回空 dict（等价于不做源偏向）。
        """
        if mu <= 0.0 or not sel.sources:
            return {}
        return {s.node_id: mu * s.src_score for s in sel.sources}


# ------------------------------------------------------------------ helpers


class _DefaultCfg:
    """未传配置时的默认值（与 config/srtp.yaml 的 graph 段保持一致）。"""

    depth = 1
    source_topk = 3
    source_topk_full_cover = 0        # D-028 已撤销（默认关闭）：见 config 注释
    quota_mode = "soft_bias"
    quota_tau = 0.5
    quota_lambda = 0.7
    quota_mu = 0.2
    min_quota = 1
    strength_min = 0.0
    edge_types = None
    rel_var_threshold = 5e-4   # D-067 标定值


def _softmax(xs: list[float]) -> list[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _variance(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _assign_hard_quota(refs: list[SourceRef], weights: list[float], K: int,
                       min_q: int) -> None:
    """硬配额：`max(min_q, round(K·w))` 后按比例归一回 Σquota=K。

    ⚠️ 已知（POC 第一轮实测）：当 Σquota=K 且每个源池 ≥ quota 时，
    "填充式"与"封顶式"**数学等价** —— 即硬配额只有一种有效语义。
    这正是默认改用 `soft_bias` 的原因（见优化方案 §4.3）。
    """
    n = len(refs)
    if n == 0:
        return
    K = max(K, n * min_q)
    q = [max(min_q, int(round(K * w))) for w in weights]
    # 归一化到 Σ=K
    for _ in range(64):
        s = sum(q)
        if s == K:
            break
        if s > K:
            order = sorted(range(n), key=lambda i: q[i], reverse=True)
            for i in order:
                if s == K:
                    break
                if q[i] > min_q:
                    q[i] -= 1
                    s -= 1
            if all(x <= min_q for x in q):
                break
        else:
            order = sorted(range(n), key=lambda i: q[i], reverse=True)
            for i in order:
                if s == K:
                    break
                q[i] += 1
                s += 1
    for r, qi in zip(refs, q):
        r.quota = qi


def _hist(xs: list[str]) -> dict[str, int]:
    h: dict[str, int] = {}
    for x in xs:
        h[x] = h.get(x, 0) + 1
    return h
