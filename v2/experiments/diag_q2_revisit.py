"""q2 复访衰减诊断：单主题会话 q2×2 轮，逐层打印 injected/GT/锚/偏置邻居。

背景（2026-11-06）：四臂实测 q2 both 臂复访 -0.50，假设为结构孤岛；
v3 references 边后 m31 已有 6 条邻居，需重测并定位挤出环节。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from exp_real_exam import QUERIES, load
from exp_multi_round import (
    BUDGET_TOKENS, build_graph_edges, build_neighbors, make_graph_bias_fn,
    necessity_gt, helpful_gt, to_memory_items,
)
from gt_necessity import load_necessity_gt
from infra.embedding import DashScopeEmbedder
from scheduler.budget import BudgetController, LambdaDual
from scheduler.coordinator import MemoryScheduler
from scheduler.graph import MemoryGraph
from scheduler.models import QueryContext
from scheduler.shared_pool import SharedMemoryPool


def diag_one(arm: str):
    items, vecs, calib = load()
    nec = load_necessity_gt()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    pool = SharedMemoryPool()
    pool.add_batch(mems)
    use_bandit = arm in ("bandit", "both")
    use_graph = arm in ("graph", "both")
    nbrs = build_neighbors(mems) if use_bandit else None
    adj = build_graph_edges(items, mems, vecs) if use_graph else None
    sched = MemoryScheduler(pool, MemoryGraph([], []), DashScopeEmbedder(),
                            budget=BudgetController(dual=LambdaDual(eta=0.0)),
                            use_source_bandit=use_bandit, use_item_bandit=use_bandit,
                            item_neighbors=nbrs,
                            graph_bias_fn=make_graph_bias_fn(adj, mems) if use_graph else None)
    gt = necessity_gt(nec, 2)
    gt_help = helpful_gt(nec, 2)
    print(f"arm={arm}  q2 GT(necessary)={sorted(gt)}  helpful={sorted(gt_help)}")

    emb = DashScopeEmbedder()
    for rnd in range(2):
        q = QUERIES[2]
        qv = np.asarray(emb.embed_one(q["q"]), np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="diag_q2", budget=BUDGET_TOKENS)
        dec = sched.schedule(qctx)
        scored = sorted(dec.injected, key=lambda t: -t[1])
        K = min(10, max(4, len(gt)))
        top = scored[:K]
        idx = {int(mid[1:]) for mid, _ in top}
        hit = idx & gt
        print(f"\n--- 轮{rnd+1}  K={K}  hit={sorted(hit)}  recall={len(hit)/len(gt):.3f}")
        anchors = getattr(dec, "diagnostics", {}).get("session_anchors", None)
        bias_map = {}
        if use_graph:
            fb = sched.feedback  # noqa: F841
        for rank, (mid, sc) in enumerate(top, 1):
            tag = ""
            if int(mid[1:]) in gt:
                tag = " <== GT"
            elif int(mid[1:]) in gt_help:
                tag = " (helpful)"
            print(f"  {rank:>2}. {mid:>5} score={sc:.4f}{tag}")
        if use_graph:
            print(f"  [anchors after round] {sched._anchors}")
        if use_bandit:
            rewards = {mid: (1 if int(mid[1:]) in gt else 0) for mid, _ in scored}
            sched.feedback(dec, rewards)


if __name__ == "__main__":
    for arm in ("graph", "both"):
        print("=" * 70)
        diag_one(arm)
