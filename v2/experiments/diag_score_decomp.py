"""被压 GT 的分数分解探针：注入集非 GT 项 vs 被压 GT 项，逐项拆
owner / cos / source_conf / score，找排序错配的真凶。"""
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

    for qi in (3, 4):
        q = QUERIES[qi]
        gt = necessity_gt(nec, qi)
        qv = np.asarray(emb.embed_one(q["q"]), np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        pool = SharedMemoryPool()
        pool.add_batch(mems)
        sched = MemoryScheduler(pool, MemoryGraph([], []), emb, budget=None)
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="probe", budget=BUDGET_TOKENS)
        dec = sched.schedule(qctx)
        cos_map = {i: float(V[i] @ qv) for i in range(len(items))}
        scored = sorted(dec.injected, key=lambda t: -t[1])
        injected = [int(mid[1:]) for mid, _ in scored]
        src_conf = sched.scorer._source_conf
        print(f"\n=== q{qi}  source_conf={ {k: round(v,3) for k,v in src_conf.items()} } ===")
        print(f"-- 注入集（前 14）:")
        for mid, sc in scored[:14]:
            i = int(mid[1:])
            own = mems[i].owner_agent
            conf = src_conf.get(own, 0.0)
            comp = 0.6 * cos_map[i] + 0.4 * conf * max(cos_map[i], 0.0)
            tag = " <== GT" if i in gt else ""
            print(f"  m{i:>4} [{own:<6}] cos={cos_map[i]:.3f} conf={conf:.3f} "
                  f"score={sc:.3f} α·cos+β·conf·cos={comp:.3f}{tag}")
        print(f"-- 被压 GT:")
        for g in sorted(gt):
            if g in injected:
                continue
            own = mems[g].owner_agent
            conf = src_conf.get(own, 0.0)
            comp = 0.6 * cos_map[g] + 0.4 * conf * max(cos_map[g], 0.0)
            print(f"  m{g:>4} [{own:<6}] cos={cos_map[g]:.3f} conf={conf:.3f} "
                  f"α·cos+β·conf·cos={comp:.3f}")


if __name__ == "__main__":
    main()
