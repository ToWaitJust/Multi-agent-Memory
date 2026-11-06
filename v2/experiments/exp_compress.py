"""压缩披露（L3.5 渐进式披露）成本-收益实验。

背景（2026-11-06 预算扫描）：C@B 卡 0.573 纯因 token 预算装不下
（8000→0.860, 16000→0.983），排序无罪。压缩披露 = 装不下的长条目
截断到 240 字符重试装填（渐进式披露的落地形式：部分信息先送达）。

臂：off（旧行为：装不下即驱逐）/ on（condense=240）
预算：4000 / 8000
读数：C@B(全部披露)、C@B(仅全文披露——压缩命中单独看，诚实分账)、
注入条数、压缩条数。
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


def run(condense, bt):
    items, vecs, calib = load()
    nec = load_necessity_gt()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    emb = DashScopeEmbedder()
    cb_all, cb_full, n_inj, n_cond = [], [], [], []
    for qi, q in enumerate(QUERIES):
        gt = necessity_gt(nec, qi)
        qv = np.asarray(emb.embed_one(q["q"]), np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        pool = SharedMemoryPool()
        pool.add_batch(mems)
        budget = BudgetController(dual=None, condense_chars=condense)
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
        n_cond.append(dec.diagnostics.get("n_condensed", 0))
    return cb_all, cb_full, n_inj, n_cond


def main():
    print("=== 压缩披露（L3.5）成本-收益（necessity GT v2）===")
    for bt in (4000, 8000):
        for condense in (None, 240):
            cb_all, cb_full, n_inj, n_cond = run(condense, bt)
            arm = "off " if condense is None else f"240 "
            print(f"\n--- 预算={bt}  condense={arm}")
            print(f"  C@B(全部披露)  = {np.mean(cb_all):.3f}   逐q: "
                  + " ".join(f"{r:.2f}" for r in cb_all))
            print(f"  C@B(仅全文)    = {np.mean(cb_full):.3f}")
            print(f"  注入条数均值={np.mean(n_inj):.1f}  压缩条数均值={np.mean(n_cond):.1f}")
    print("\n读法：on 臂 C@B(全部披露) 应显著高于 off；C@B(仅全文) 与 off 同级"
          "→ 压缩是纯增量（不挤掉全文项）才叫渐进式披露，否则是挤占。")


if __name__ == "__main__":
    main()
