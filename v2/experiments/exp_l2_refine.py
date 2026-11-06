"""L2 LLM 精评成本-收益实验——「极低成本筛选×信息完整度」主轴的 L2 层证据。

问题：L2 调 LLM 精评（贵）换来的 top-k 内重排，能否在低预算档换来 C@B 提升？
- 臂：L1-only（确定性打分直达装填） / L1+L2（top-10 送 DeepSeek 精评重排）
- 主尺：C@B（necessity GT v2）；成本：CostProbe 分层计量 + LLM 真实 token
- 预算档 B ∈ {5,10,15,20,30}（披露条数）

诚实边界：LLM=deepseek-flash t=0（与 GT 标注同款）；5 query 机制演示级。
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from exp_real_exam import QUERIES, load
from gt_necessity import load_necessity_gt
from infra.cost_probe import CostProbe
from infra.embedding import DashScopeEmbedder
from scheduler.coordinator import MemoryScheduler
from scheduler.graph import MemoryGraph
from scheduler.models import QueryContext
from scheduler.shared_pool import SharedMemoryPool
from scheduler.llm_refine import make_llm_refiner
from exp_multi_round import to_memory_items, necessity_gt, helpful_gt

BUDGET_TOKENS = 4000
L2_TOPK = 10
BUDGETS_B = [5, 10, 15, 20, 30]


def run_arm(arm: str):
    items, vecs, calib = load()
    nec = load_necessity_gt()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    emb = DashScopeEmbedder()
    llm = None
    refiner = None
    if arm == "l1_l2":
        from infra.llm import DeepSeekLLM
        llm = DeepSeekLLM()
        refiner = make_llm_refiner(llm)

    cb_curve = {B: [] for B in BUDGETS_B}
    help_curve = {B: [] for B in BUDGETS_B}
    probes = CostProbe()
    latencies = []
    l2_diags = []
    for qi, q in enumerate(QUERIES):
        pool = SharedMemoryPool()
        pool.add_batch(mems)
        sched = MemoryScheduler(pool, MemoryGraph([], []), emb,
                                budget=None, cost_probe=probes,
                                llm_refine_fn=refiner, l2_topk=L2_TOPK)
        qv = np.asarray(emb.embed_one(q["q"]), np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="l2_eval", budget=BUDGET_TOKENS)
        t0 = time.perf_counter()
        dec = sched.schedule(qctx)
        latencies.append((time.perf_counter() - t0) * 1000)
        dg = dec.diagnostics.get("l2", {})
        l2_diags.append(dg)
        order = [mid for mid, _ in dec.injected]   # 已按分数降序
        idx_ord = [int(m[1:]) for m in order]
        gt = necessity_gt(nec, qi)
        gt_help = helpful_gt(nec, qi)
        for B in BUDGETS_B:
            top = set(idx_ord[:B])
            cb_curve[B].append(len(top & gt) / max(1, len(gt)))
            help_curve[B].append(len(top & gt_help) / max(1, len(gt_help)))
    return cb_curve, help_curve, probes, llm, latencies, l2_diags


def main():
    print(f"=== L2 LLM 精评 成本-收益（5 query，L2_topk={L2_TOPK}，necessity GT v2）===")
    res = {}
    for arm in ("l1_only", "l1_l2"):
        cb, hlp, probe, llm, lat, l2d = run_arm(arm)
        res[arm] = cb
        print(f"\n--- {arm}")
        print(f"{'B':>4} | {'C@B 均值':>9} | {'helpful@B':>9}")
        for B in BUDGETS_B:
            print(f"{B:>4} | {np.mean(cb[B]):>9.3f} | {np.mean(hlp[B]):>9.3f}")
        if llm is not None:
            st = llm.stats()
            print(f"  LLM 成本: {st['n_calls']} 次调用, "
                  f"prompt={st['prompt_tokens']} tok, completion={st['completion_tokens']} tok")
        print(f"  时延(调度端到端): 均值 {np.mean(lat):.0f} ms")
        for qi, d in enumerate(l2d):
            print(f"  q{qi} l2_diag: {d}")

    print(f"\n=== ΔC@B（L1+L2 − L1-only）===")
    print(f"{'B':>4} | {'ΔC@B':>7}")
    for B in BUDGETS_B:
        d = np.mean(res["l1_l2"][B]) - np.mean(res["l1_only"][B])
        print(f"{B:>4} | {d:>+7.3f}")
    print("\n读法：L2 成本=每 query 1 次 LLM 调用（只送 top-10）；"
          "若低预算档 ΔC@B>0 且成本可控，则「渐进式披露」的 L2 层价值成立。")


if __name__ == "__main__":
    main()
