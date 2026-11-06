"""λ×bandit 交互实验——机制发现③的专门验证（2026-11-06）。

背景：v1 多轮实测发现「紧账本性价比装填稀释效用偏置」，当时冻结 λ（eta=0）
隔离观察。本实验放开对偶更新（eta>0），量化：
  1. 稀释现象：紧账本（预算小→超支→λ 涨→性价比装填）下，bandit 学到的
     偏置还能不能转化为 top-K 入选？
  2. λ 轨迹：对偶更新在会话内是否真的把 λ 顶起来（紧账本）/压回 0（松账本）；
  3. 缓解方向观察：偏置条目 vs 成本条目在性价比序中的相对位置。

设计（真实语料 232 条，q2 主题会话 3 轮，GT v2 necessity）：
- 2 账本：紧（BUDGET=700 字符 ≈ top-3，超支驱动 λ 上涨）/ 松（BUDGET=4000，λ≈0）
- 2 bandit：on / off
- 反馈 = GT 模拟（necessary 命中 +1），bandit 奖励泛化同 exp_multi_round。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from exp_real_exam import QUERIES, load
from exp_multi_round import build_neighbors, necessity_gt, helpful_gt, to_memory_items
from gt_necessity import load_necessity_gt
from infra.embedding import DashScopeEmbedder
from scheduler.budget import BudgetController, LambdaDual
from scheduler.coordinator import MemoryScheduler
from scheduler.graph import MemoryGraph
from scheduler.models import QueryContext
from scheduler.shared_pool import SharedMemoryPool

ROUNDS = 3          # q2 同主题连问 3 轮（bandit 累积空间）
LAM_TRACE = []      # 全局记录 λ 轨迹（诊断输出用）


def run(arm: str, budget_tokens: int):
    items, vecs, calib = load()
    nec = load_necessity_gt()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    pool = SharedMemoryPool()
    pool.add_batch(mems)
    use_bandit = arm == "bandit"
    nbrs = build_neighbors(mems) if use_bandit else None
    dual = LambdaDual(eta=0.3, lam_max=10.0)   # 放开对偶更新
    sched = MemoryScheduler(pool, MemoryGraph([], []), DashScopeEmbedder(),
                            budget=BudgetController(dual=dual),
                            use_source_bandit=use_bandit, use_item_bandit=use_bandit,
                            item_neighbors=nbrs)
    gt = necessity_gt(nec, 2)
    gt_help = helpful_gt(nec, 2)
    emb = DashScopeEmbedder()
    lam_hist, rec_hist, top_hist = [], [], []
    for rnd in range(ROUNDS):
        q = QUERIES[2]
        qv = np.asarray(emb.embed_one(q["q"]), np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="lam_bandit", budget=budget_tokens)
        dec = sched.schedule(qctx)
        scored = sorted(dec.injected, key=lambda t: -t[1])
        K = max(3, min(10, len(gt)))
        idx = {int(mid[1:]) for mid, _ in scored[:K]}
        lam_hist.append({k: round(v, 3) for k, v in dec.diagnostics["lambda_dual"].items()
                         if isinstance(v, (int, float))})
        rec_hist.append(len(idx & gt) / len(gt))
        top_hist.append([int(m[1:]) for m, _ in scored[:K]])
        if use_bandit:
            rewards = {mid: (1 if int(mid[1:]) in gt else 0) for mid, _ in scored}
            sched.feedback(dec, rewards)
    return lam_hist, rec_hist, top_hist


def main():
    print(f"=== λ×bandit 交互（q2 会话 {ROUNDS} 轮，eta=0.3，GT v2 necessity）===")
    for name, bt in (("紧", 700), ("松", 4000)):
        for arm in ("static", "bandit"):
            lam_hist, rec_hist, top_hist = run(arm, bt)
            print(f"\n--- 账本={name}(B={bt}/轮)  arm={arm}")
            for r, (lam, rec, top) in enumerate(zip(lam_hist, rec_hist, top_hist), 1):
                print(f"  轮{r}: λ={lam}  recall@{len(top)}={rec:.3f}  top={top}")


if __name__ == "__main__":
    main()
