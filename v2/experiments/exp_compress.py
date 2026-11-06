"""压缩披露（L3.5 三形态拉格朗日贪心）覆盖-深度前沿实验。

机制（budget.py condense_chars + condense_rho）：每条记忆可选
excluded / condensed(成本 min(c,240)，价值 ρ·soft) / full(升级)，
按边际效费比统一贪心。ρ = 压缩披露效用折价（身份 D 建模假设），
不调参——扫描 ρ 出「覆盖-深度前沿」整体报告。

读数：C@B(全部披露)、C@B(仅全文)、全文率、注入条数。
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
from scheduler.budget import BudgetController
from scheduler.coordinator import MemoryScheduler
from scheduler.graph import MemoryGraph
from scheduler.models import QueryContext
from scheduler.shared_pool import SharedMemoryPool


def run(condense, rho, bt):
    items, vecs, calib = load()
    nec = load_necessity_gt()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    emb = DashScopeEmbedder()
    cb_all, cb_full, n_inj, n_cond, n_full = [], [], [], [], []
    for qi, q in enumerate(QUERIES):
        gt = necessity_gt(nec, qi)
        qv = np.asarray(emb.embed_one(q["q"]), np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        pool = SharedMemoryPool()
        pool.add_batch(mems)
        budget = BudgetController(dual=None, condense_chars=condense,
                                  condense_rho=rho)
        sched = MemoryScheduler(pool, MemoryGraph([], []), emb, budget=budget)
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="compress", budget=bt)
        dec = sched.schedule(qctx)
        disc = dec.diagnostics.get("disclosure", {})
        injected = [mid for mid, _ in sorted(dec.injected, key=lambda t: -t[1])]
        idx = {int(m[1:]) for m in injected}
        idx_full = {int(m[1:]) for m in injected if disc.get(m) == "full"}
        cb_all.append(len(idx & gt) / max(1, len(gt)))
        cb_full.append(len(idx_full & gt) / max(1, len(gt)))
        n_inj.append(len(idx))
        n_cond.append(sum(1 for v in disc.values() if v == "condensed"))
        n_full.append(sum(1 for v in disc.values() if v == "full"))
    return cb_all, cb_full, n_inj, n_cond, n_full


def main():
    print("=== 压缩披露 L3.5 三形态贪心：覆盖-深度前沿（necessity GT v2）===")
    for bt in (4000, 8000):
        print(f"\n--- 预算={bt}")
        print(f"{'设置':>16} | {'C@B全部':>7} {'C@B仅全文':>9} {'全文率':>6} {'条数':>5}")
        for condense, rho in ((None, 0), (240, 0.3), (240, 0.5), (240, 0.7), (240, 0.9)):
            cb_all, cb_full, n_inj, n_cond, n_full = run(condense, rho, bt)
            name = "off(旧行为)" if condense is None else f"ρ={rho}"
            fr = np.mean(n_full) / np.maximum(1, np.array(n_full) + np.array(n_cond))
            print(f"{name:>16} | {np.mean(cb_all):>7.3f} {np.mean(cb_full):>9.3f} "
                  f"{np.mean(fr):>6.2f} {np.mean(n_inj):>5.1f}")
    print("\n读法：前沿 = 同预算下 C@B(全部) 与 C@B(仅全文) 的 trade-off 曲线；")
    print("ρ 低 → 偏深度（更多全文），ρ 高 → 偏覆盖（更多压缩占位）。")
    print("理想形态：C@B(全部) 接近高预算档上限，同时全文率不塌方。")


if __name__ == "__main__":
    main()
