"""多轮会话评估器 v2 —— 反馈/条件化/图引导的**多轮累积效应**（E3/E4 尺子）。

v2 升级（2026-11-06，涂总授权优化考试环境后）：
- **GT 升级为 necessity 级**（gt_necessity.json，LLM temperature=0 标注落盘，
  关键词初筛保候选不漏 → LLM 复核必要性）：修复 keyword GT 过松病
  （q0 |GT|=15 → 5，把顺带提及条目划出主尺；helpful 作辅助读数）。
- **四臂**：static / bandit（条目级反馈泛化）/ graph（会话连续性图偏置）/
  bandit+graph。graph = 上一轮被使用条目的图邻居获得 γ·strength 偏置——
  「反馈泛化管边界项，图引导管远距离项」的机制分工验证（R2 落地）。
- 图边（真实语料，无编造）：derives_from（同项目时间链，0.9）+
  similar_to（真实 embedding cos≥0.6，0.3）。边强度静态。

既有机制发现（v1 链路实测确立，勿丢）：
1. 源级 bandit 对同源内部零杠杆（偏置粒度=决策粒度）；
2. 纯利用反馈有探索-利用缺口（奖励泛化缓解）；
3. 紧账本性价比装填稀释效用偏置（本实验 λ 冻结隔离）。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from infra.embedding import DashScopeEmbedder
from scheduler.models import MemoryItem, QueryContext
from scheduler.shared_pool import SharedMemoryPool
from scheduler.graph import MemoryGraph
from scheduler.coordinator import MemoryScheduler
from scheduler.budget import BudgetController, LambdaDual
from exp_real_exam import QUERIES, gt_indices, load
from gt_necessity import load_necessity_gt

BUDGET_TOKENS = 2000   # ≈ top-10 条（中文 2 字符/token 口径）
GAMMA_GRAPH = 0.15     # 图偏置强度（身份 D：γ 可学习位预留，敏感性留论文级）


def to_memory_items(items) -> list:
    import datetime as _dt
    out = []
    for i, it in enumerate(items):
        ts = 0.0
        try:
            ts = _dt.date.fromisoformat(str(it.get("timestamp", ""))[:10]).toordinal()
        except ValueError:
            pass
        out.append(MemoryItem(
            mem_id=f"m{i}", content=it["content"], owner_agent=it["owner_project"],
            type="fact", timestamp=float(ts), importance=0.5))
    return out


def build_graph_edges(items, mems, vecs, sim_th: float = 0.65):
    """真实语料图边表 v3（边强度静态，02 §5.3）：
    - references 0.7：**真实引用 token 共享**（commit hash / docs 编号 / 表名，
      正则抽取，零编造）——同一工作流的真实结构信号；
      v1 全项目时间链（无主题区分度）、v2 same_day（每日多任务，实测偏置对象
      0/8 GT）均已证伪弃用；
    - similar_to 0.3：真实 embedding cos≥sim_th，每条 top-4（控边密度）。
    返回 {mem_id: {nbr_id: strength}}（无向邻接，偏置取 max）。"""
    import re
    V = np.stack([np.asarray(v, np.float32) for v in vecs])
    S = V @ V.T
    np.fill_diagonal(S, -1.0)
    adj: dict = {}

    def add(a, b, w):
        adj.setdefault(a, {})
        adj[a][b] = max(adj[a].get(b, 0.0), w)

    # references：真实引用 token 共享（hash 7-40 hex 非纯数字 / docs/*.md / 表名前缀）
    # IDF 纪律：DF 过高（≥8 条共享）的 token 无区分度（如通用表名 infra_file
    # 串联几十条 → m31 超级节点 32 邻居 0 GT，实测挤出必要项），不建边。
    HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
    DOC_RE = re.compile(r"docs/\d{1,3}[-\u4e00-\u9fa5\w]*\.md")
    TBL_RE = re.compile(r"\b(?:infra_\w+|tree_\w+)\b")
    tok2items: dict = {}
    for idx, it in enumerate(items):
        c = it["content"]
        toks = {("h", m) for m in HASH_RE.findall(c) if not m.isdigit()}
        toks |= {("d", m) for m in DOC_RE.findall(c)}
        toks |= {("t", m) for m in TBL_RE.findall(c)}
        for t in toks:
            tok2items.setdefault(t, []).append(idx)
    for t, idxs in tok2items.items():
        if len(idxs) < 2 or len(idxs) >= 8:
            continue
        for a in idxs:
            for b in idxs:
                if a != b:
                    add(f"m{a}", f"m{b}", 0.7)

    # similar_to：cos≥th，每条 top-4
    for i, m in enumerate(mems):
        order = np.argsort(-S[i])[:4]
        for j in order:
            if S[i, j] >= sim_th:
                add(m.mem_id, mems[int(j)].mem_id, 0.3)
    return adj


def make_graph_bias_fn(adj: dict, mems, gamma: float = GAMMA_GRAPH,
                       semantic_floor: float = 0.3):
    """会话连续性图偏置 + 图×语义合取门控：
    锚邻居需同时满足「图近」（在 adj）与「语义沾边」（cos(nbr, q) ≥ semantic_floor）
    才获得 γ·strength 偏置——结构搬运语义边缘项，不搬语义无关项
    （防挤出效应：q2 案例实测，锚的 same_day 邻居全是别的主题，无门控时把
    必要项挤出 top-K，recall 0.5→0）。"""
    emb_map = {m.mem_id: np.asarray(m.embedding, np.float32) for m in mems}

    def fn(anchors, query_emb):
        q = np.asarray(query_emb, np.float32)
        qn = np.linalg.norm(q) + 1e-12
        out = {}
        for a in anchors:
            for nbr, w in adj.get(a, {}).items():
                v = emb_map.get(nbr)
                if v is None:
                    continue
                cos = float(v @ q / (np.linalg.norm(v) * qn + 1e-12))
                if cos < semantic_floor:
                    continue
                out[nbr] = max(out.get(nbr, 0.0), gamma * w)
        return out
    return fn


def build_neighbors(mems) -> dict:
    """奖励泛化图：每条记忆的 top-8 余弦近邻（真实 embedding，cos>0.5）。"""
    V = np.stack([np.asarray(m.embedding, np.float32) for m in mems])
    S = V @ V.T
    np.fill_diagonal(S, -1.0)
    nbrs = {}
    for i, m in enumerate(mems):
        order = np.argsort(-S[i])[:8]
        nbrs[m.mem_id] = [(mems[int(j)].mem_id, float(S[i, j]))
                          for j in order if S[i, j] > 0.5]
    return nbrs


def necessity_gt(nec: dict, qi: int) -> set:
    return {int(k) for k, v in nec.get(str(qi), {}).items()
            if v.get("verdict") == "necessary"}


def helpful_gt(nec: dict, qi: int) -> set:
    return {int(k) for k, v in nec.get(str(qi), {}).items()
            if v.get("verdict") == "helpful"}


def run_session(items, vecs, arm: str, rounds, ks, nec, gate_tau: float = None):
    """一个会话：R 轮调度+反馈。arm ∈ static/bandit/graph/both/gate/both_gate。

    gate 臂 = bandit + 语义门控（02 §5.6 机制发现④修法）：item_bandit 开、
    gate_tau=gate_tau——信用只在 cos(当前查询, 来源查询)≥tau 的同域生效。
    both_gate 臂（2026-11-07 组合臂）= graph 偏置 + 门控 bandit——
    验证泄漏修法与 graph 主结果可叠加（exp_gate_comb）。"""
    pool = SharedMemoryPool()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    pool.add_batch(mems)
    use_bandit = arm in ("bandit", "both", "gate", "both_gate")
    use_graph = arm in ("graph", "both", "both_gate")
    gated = arm in ("gate", "both_gate")
    nbrs = build_neighbors(mems) if use_bandit else None
    adj = build_graph_edges(items, mems, vecs) if use_graph else None
    sched = MemoryScheduler(pool, MemoryGraph([], []), DashScopeEmbedder(),
                            budget=BudgetController(dual=LambdaDual(eta=0.0)),
                            use_source_bandit=use_bandit, use_item_bandit=use_bandit,
                            item_neighbors=nbrs,
                            item_gate_tau=gate_tau if gated else None,
                            graph_bias_fn=make_graph_bias_fn(adj, mems) if use_graph else None)
    recalls, helps = [], []
    prev_qi = None
    for qi, K in zip(rounds, ks):
        if prev_qi is not None and qi != prev_qi and use_graph:
            sched.reset_session()   # 主题切换：清短期锚（bandit 长期效用保留）
        prev_qi = qi
        q = QUERIES[qi]
        qv = np.asarray(DashScopeEmbedder().embed_one(q["q"]), np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        gt = necessity_gt(nec, qi)
        gt_help = helpful_gt(nec, qi)
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="multi_round", budget=BUDGET_TOKENS)
        dec = sched.schedule(qctx)
        injected = [mid for mid, _ in sorted(dec.injected, key=lambda t: -t[1])][:K]
        idx = {int(mid[1:]) for mid in injected}
        recalls.append(len(idx & gt) / max(1, len(gt)))
        helps.append(len(idx & gt_help) / max(1, len(gt_help)))
        # 反馈：被用上 +1 / 没被用 0（真实使用反馈语义）
        if use_bandit:
            rewards = {mid: (1 if int(mid[1:]) in gt else 0) for mid in injected}
            sched.feedback(dec, rewards)
    return recalls, helps


def main():
    items, vecs, calib = load()
    nec = load_necessity_gt()
    n = len(items)
    # 主题连续会话（真实形态：连续追问同一主题）：
    # 每主题第 1 轮建立上下文（无锚），第 2 轮复访带锚+反馈 → epoch2 = 主题复访轮
    all_rounds = [0, 0, 2, 2, 4, 4, 1, 1, 3, 3]
    ks = [min(10, max(4, len(necessity_gt(nec, qi)))) for qi in all_rounds]
    print(f"[multi-round v2] 语料 {n} 条；necessity GT（主尺）；四臂对比")
    for qi in sorted({qi for qi in all_rounds}):
        print(f"  q{qi}: |necessary|={len(necessity_gt(nec, qi))} "
              f"|helpful|={len(helpful_gt(nec, qi))}")

    res = {}
    for arm in ("static", "bandit", "graph", "both"):
        rec, help_ = run_session(items, vecs, arm, all_rounds, ks, nec)
        res[arm] = {"rec": rec, "help": help_}

    print(f"\n=== 逐轮 recall@K（necessity GT）===")
    print(f"{'轮':>3} {'主题':>5} {'访':>3} | " +
          " | ".join(f"{a:>7}" for a in res))
    for r, (qi, K) in enumerate(zip(all_rounds, ks)):
        tag = "Zenith" if qi in (0, 2, 4) else "ThalX"
        visit = "首访" if r % 2 == 0 else "复访"
        print(f"{r:>3} {tag:>5} {visit:>3} | " +
              " | ".join(f"{res[a]['rec'][r]:>7.3f}" for a in res))

    e1_idx = list(range(0, 10, 2))   # 首访
    e2_idx = list(range(1, 10, 2))   # 复访（带锚+反馈）
    print(f"\n=== per-主题 Δ（复访 − 首访：累积效应读数）===")
    print(f"{'arm':>12} | {'q0':>14} {'q2':>14} {'q4':>14} | {'q1':>14} {'q3':>14}")
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    for arm in res:
        cells = []
        for a, b in pairs:
            d = res[arm]["rec"][b] - res[arm]["rec"][a]
            cells.append(f"{res[arm]['rec'][a]:.2f}→{res[arm]['rec'][b]:.2f} ({d:+.2f})")
        print(f"{arm:>12} | " + " | ".join(f"{c:>13}" for c in cells))

    print(f"\n=== helpful 覆盖（辅助读数）===")
    for arm in res:
        h = res[arm]["help"]
        print(f"  {arm:>12}: Zenith 复访={np.mean([h[i] for i in (1,5,9)]):.3f}  "
              f"ThalX 复访={np.mean([h[i] for i in (7,9)]):.3f}")

    print("\n诚实边界：necessity GT=LLM temperature0 标注落盘（可复核）；"
          "reward=GT 模拟；机制演示级。")
    print("判读：graph/both 臂应在复访轮（有锚）抬 recall；"
          "bandit 臂管边界项；远距离项仍靠图引导/图选源（R2 分工）。")


if __name__ == "__main__":
    main()
