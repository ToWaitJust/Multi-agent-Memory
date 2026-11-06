"""可达性逐层诊断：GT(necessary) 项到底卡在管线哪一层。

对每个 query 逐条 GT 检查：
- L0：owner 是否进优先源（选源成功=1）
- L1：语义排名（全池）/ 候选内排名
- L3：是否被注入；未注入时的卡点（分数序 vs 预算装不下）
输出逐条 + 汇总归因分布。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from exp_real_exam import QUERIES, load
from exp_multi_round import to_memory_items, necessity_gt
from gt_necessity import load_necessity_gt
from infra.embedding import DashScopeEmbedder
from scheduler.coordinator import MemoryScheduler
from scheduler.graph import MemoryGraph
from scheduler.models import QueryContext
from scheduler.shared_pool import SharedMemoryPool

BUDGET_TOKENS = 4000


def main():
    items, vecs, calib = load()
    nec = load_necessity_gt()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    emb = DashScopeEmbedder()
    V = np.stack([np.asarray(v, np.float32) for v in vecs])

    reason_cnt = {}
    for qi, q in enumerate(QUERIES):
        gt = necessity_gt(nec, qi)
        qv = np.asarray(emb.embed_one(q["q"]), np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        pool = SharedMemoryPool()
        pool.add_batch(mems)
        sched = MemoryScheduler(pool, MemoryGraph([], []), emb, budget=None)
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="reach_diag", budget=BUDGET_TOKENS)
        dec = sched.schedule(qctx)
        injected = [int(mid[1:]) for mid, _ in sorted(dec.injected, key=lambda t: -t[1])]
        # L0 候选（诊断用复算）：owner 源 + 语义 top15
        sem_rank_all = np.argsort(-(V @ qv))   # 全池语义排名
        sem_rank = {int(j): r for r, j in enumerate(sem_rank_all)}
        owners = {m.mem_id: m.owner_agent for m in mems}
        print(f"\n=== q{qi}  GT={sorted(gt)}  注入 {len(injected)} 条 ===")
        for g in sorted(gt):
            own = owners[f"m{g}"]
            in_inj = g in injected
            rank_sem = sem_rank[g]
            src_hint = QUERIES[qi]["source_hint"]
            owner_ok = (own == src_hint)
            if in_inj:
                why = "✓ 已注入"
                cnt = reason_cnt["✓"] = reason_cnt.get("✓", 0) + 1
            elif not owner_ok:
                why = f"L0 选源未覆盖 owner={own}"
                reason_cnt["L0选源"] = reason_cnt.get("L0选源", 0) + 1
            elif rank_sem > 40:
                why = f"语义太远(全池排名{rank_sem})"
                reason_cnt["语义远"] = reason_cnt.get("语义远", 0) + 1
            else:
                why = f"分数够但没装下(语义排名{rank_sem})"
                reason_cnt["预算装不下"] = reason_cnt.get("预算装不下", 0) + 1
            print(f"  m{g:>4} [{own:<6}] hint={src_hint:<6} 语义rank={rank_sem:>3}  {why}")

    print("\n=== 归因汇总 ===")
    for k, v in sorted(reason_cnt.items(), key=lambda p: -p[1]):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
