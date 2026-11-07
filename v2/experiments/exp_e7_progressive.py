"""E7 多轮渐进式披露：压缩占位 → 跨轮按需展开（02 §8 M8 立项）。

背景：单轮压缩披露判死（exp_compress_honest 32 配置全灭）——死因是 ρ
先验折价模型（retain 0/1 双峰无法先验表达）。E7 的赌注：**把 ρ 从先验
标量换成跨轮后验证据**——轮 t 的压缩占位被使用（reward>0）= 「全文
值得展开」的后验信号，轮 t+1 对它 force_full 展开。展开决策不再靠猜，
靠数据。

机制（budget.allocate force_full / coordinator.schedule force_full_ids）：
被展开条目按 full 成本计价、无 ρ 折价——形态决策由后验证据替代。

臂（同 budget 紧档，唯一自变量 = 披露策略）：
- static:    旧行为（装不下丢弃）
- cond_fixed: 压缩占位无展开（判死形态，对照）
- e7:        占位 + 跨轮展开（本轮展开 = 历史所有「占位被用过」条目）
- oracle:    每轮全全文（成本天花板）

考场：10 主题 × 3 轮/主题（r1 初问 → r2 追问 → r3 复访）× S=5 种子置换，
紧预算档（压缩有意义的前提）。诚实口径用 evidence-v3 qaw240 retain。

证伪条件（事先写死）：e7 诚实 C@B(全程均值) ≤ cond_fixed，或 e7 总成本
≥ oracle 的 95% → E7 失败，如实记录负结果。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import exp_real_exam
from exp_multi_round import (to_memory_items, build_graph_edges,
                             necessity_gt, make_graph_bias_fn)
from exp_real_exam import load
from gt_necessity import load_necessity_gt
from gt_necessity_ext import load_necessity_ext
from gen_queries import load_queries_ext
from scheduler.models import QueryContext
from scheduler.shared_pool import SharedMemoryPool
from scheduler.graph import MemoryGraph
from scheduler.coordinator import MemoryScheduler
from scheduler.budget import BudgetController, LambdaDual
from infra.embedding import DashScopeEmbedder

BUDGET_TOKENS = 4000
CC = 240            # 压缩占位档（与 gt_evidence qaw240 配对）
RHO = 0.5           # cond 固定折价（对照臂；e7 臂只影响占位初装）
S_SEEDS = 5
EVID_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                         "data", "real_exam", "gt_evidence.json"))


def load_evidence() -> dict:
    with open(EVID_PATH, encoding="utf-8") as f:
        return json.load(f)["verdicts"]


def run_e7_session(items, vecs, nec, evid, rounds, ks, mode: str):
    """mode ∈ static / cond_fixed / e7 / oracle。返回 (recalls_full, recalls_disc,
    recalls_evid, total_tokens, n_expands)。"""
    pool = SharedMemoryPool()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    pool.add_batch(mems)
    adj = build_graph_edges(items, mems, vecs)
    use_graph = True
    condense_fn = None
    if mode == "e7sum":
        # LLM 摘要占位（离线缓存 sha1(content)->摘要，在线零 LLM 成本）：
        # 缓存 miss 退回头部截断（诚实降级）
        import hashlib
        _p = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                          "data", "real_corpus", "summaries.json"))
        _scache = json.load(open(_p, encoding="utf-8"))
        condense_fn = lambda c: _scache.get(  # noqa: E731
            hashlib.sha1(c.encode("utf-8")).hexdigest()[:16]) or c[:CC]
    sched = MemoryScheduler(pool, MemoryGraph([], []), DashScopeEmbedder(),
                            budget=BudgetController(dual=LambdaDual(eta=0.0),
                                                    condense_chars=(None if mode in ("static", "oracle")
                                                                   else CC),
                                                    condense_fn=condense_fn),
                            graph_bias_fn=make_graph_bias_fn(adj, mems) if use_graph else None)
    rf, rd, re_, toks, expands = [], [], [], 0, 0
    expanded: set = set()   # 已展开（E7 跨轮累积：展开过的不再回退）
    used_evidence: set = set()   # 占位被使用过的条目（后验展开信号）
    prev_qi = None
    from exp_real_exam import QUERIES
    for qi, K in zip(rounds, ks):
        if prev_qi is not None and qi != prev_qi:
            sched.reset_session()
            used_evidence.clear()      # 换主题：展开信号不跨主题（泄漏教训）
            expanded.clear()
        prev_qi = qi
        q = QUERIES[qi]
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="e7", budget=BUDGET_TOKENS)
        force = set(expanded) if mode in ("e7", "e7sum") else None
        dec = sched.schedule(qctx, force_full_ids=force)
        disclosure = dec.diagnostics.get("disclosure", {})
        injected = [mid for mid, _ in dec.injected]
        toks += int(dec.diagnostics.get("budget_usage", {}).get("token", 0))
        if mode in ("e7", "e7sum"):
            expands += sum(1 for mid in injected
                           if disclosure.get(mid) == "full" and mid in force)
        idx = {int(mid[1:]) for mid in injected}
        gt = necessity_gt(nec, qi)
        # 三本账：full / 全披露 / 诚实（qaw240 retain）
        gt_full = {g for g in gt if disclosure.get(f"m{g}") == "full"}
        rf.append(len(idx & gt_full) / max(1, len(gt)))
        rd.append(len(idx & gt) / max(1, len(gt)))
        ev_q = evid.get(str(qi), {})
        honest_hits = 0
        for g in gt:
            d = disclosure.get(f"m{g}")
            if d == "full":
                honest_hits += 1
            elif d == "condensed":
                if ev_q.get(str(g), {}).get("qaw240", {}).get("retain", False):
                    honest_hits += 1
        re_.append(honest_hits / max(1, len(gt)))
        # 反馈：GT 命中 +1（模拟使用）；E7 记录占位被用的条目
        for mid in injected:
            if int(mid[1:]) in gt and disclosure.get(mid) == "condensed":
                used_evidence.add(mid)
        if mode in ("e7", "e7sum"):
            expanded |= used_evidence
    return rf, rd, re_, toks, expands


def main():
    items, vecs, calib = load()
    ext_q = load_queries_ext()
    ext_nec = load_necessity_ext()
    nec = {**load_necessity_gt()}
    for qi_s, vs in ext_nec.items():
        nec[str(qi_s)] = vs
    exp_real_exam.QUERIES.extend(ext_q)
    n_total = len(exp_real_exam.QUERIES)
    evid = load_evidence()
    themes = list(range(n_total))
    ks_map = {qi: min(12, max(4, len(necessity_gt(nec, qi)))) for qi in themes}

    rng = np.random.default_rng(2026)
    perms = [rng.permutation(themes) for _ in range(S_SEEDS)]

    arms = ("static", "cond_fixed", "e7", "e7sum")
    for BT in (4000, 3000, 2500, 2000, 1500):
        globals()["BUDGET_TOKENS"] = BT
        agg = {a: {"rf": [], "rd": [], "re": [], "tok": 0, "exp": 0} for a in arms}
        for perm in perms:
            rounds, ks = [], []
            for qi in perm:
                rounds += [qi, qi, qi]
                ks += [ks_map[qi]] * 3
            for arm in arms:
                rf, rd, re_, tk, ex = run_e7_session(items, vecs, nec, evid,
                                                     rounds, ks, arm)
                agg[arm]["rf"] += rf
                agg[arm]["rd"] += rd
                agg[arm]["re"] += re_
                agg[arm]["tok"] += tk
                agg[arm]["exp"] += ex
        n_rounds = len(agg["static"]["rf"])
        print(f"\n--- 预算 {BT} tok ---")
        print(f"{'臂':>11} | {'C@B全披露':>9} {'C@B诚实':>8} {'总tok':>7} {'展开':>5}")
        for arm in arms:
            a = agg[arm]
            print(f"{arm:>11} | {np.mean(a['rd']):>9.3f} {np.mean(a['re']):>8.3f} "
                  f"{a['tok']:>7d} {a['exp']:>5d}")
        r = np.asarray(agg["e7"]["re"])[: n_rounds // 3 * 3].reshape(-1, 3)
        rcf = np.asarray(agg["cond_fixed"]["re"])[: n_rounds // 3 * 3].reshape(-1, 3)
        rst = np.asarray(agg["static"]["re"])[: n_rounds // 3 * 3].reshape(-1, 3)
        print(f"  轨迹(诚实): static {rst.mean(0).round(3)} | cond {rcf.mean(0).round(3)} "
              f"| e7 {r.mean(0).round(3)}")

    print("\n诚实边界：reward=GT 模拟；evidence GT 仅覆盖 q0-q4（q5-q9 cond 按 0 保守计）；"
          "机制级验证非论文级样本量。")


if __name__ == "__main__":
    main()
