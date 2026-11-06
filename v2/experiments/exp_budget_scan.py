"""预算扫描：token 预算 4000/8000/16000/32000 下的 C@B——
验证「装不下」归因（若 C@B 随预算单调涨到接近 1，则排序无罪、密度有罪），
同时给压缩披露层定收益上限（压缩 = 用更少 token 装同样多条）。"""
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

BUDGETS = [2000, 4000, 8000, 16000, 32000]


def main():
    items, vecs, calib = load()
    nec = load_necessity_gt()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    emb = DashScopeEmbedder()

    print(f"{'预算':>7} | " + " | ".join(f"q{qi}" for qi in range(5)) + " |  均值")
    for bt in BUDGETS:
        recs = []
        for qi, q in enumerate(QUERIES):
            gt = necessity_gt(nec, qi)
            qv = np.asarray(emb.embed_one(q["q"]), np.float32)
            qv /= np.linalg.norm(qv) + 1e-9
            pool = SharedMemoryPool()
            pool.add_batch(mems)
            sched = MemoryScheduler(pool, MemoryGraph([], []), emb, budget=None)
            qctx = QueryContext(query=q["q"], agent_role="worker-0",
                                task_stage="budget_scan", budget=bt)
            dec = sched.schedule(qctx)
            idx = {int(mid[1:]) for mid, _ in dec.injected}
            recs.append(len(idx & gt) / max(1, len(gt)))
        print(f"{bt:>7} | " + " | ".join(f"{r:.3f}" for r in recs) +
              f" | {np.mean(recs):.3f}")

    print("\n读法：C@B 随预算单调逼近 1 → 「装不下」归因成立；")
    print("压缩披露层的收益上限 = 在低预算档拿到高预算档的 C@B。")


if __name__ == "__main__":
    main()
