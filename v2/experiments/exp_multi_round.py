"""多轮会话评估器（M3）—— 验证反馈/条件化的**多轮累积效应**。

背景（旧实证 D-048）：条件化/反馈是多轮累积效应，单轮评估原理上测不出 →
E3/E4 场景级端到端无差异不是机制失效，是尺子不对。本实验补上对的尺。

设计：
- 真实语料 232 条（虫卵+学工），同一会话 R=10 轮（5 条审计 query × 2 epoch）。
- 两臂（同语料同 embedding，确定性可复现）：
  - static：无反馈（bandit off）——等价纯语义 α·cos 排序；
  - bandit：每轮披露后按 GT 给逐条 reward ±1 → 按源聚合 EMA 更新源效用
    → 喂回 source_conf 偏置（scheduler.feedback 链路）。
- 主尺：每轮 recall@8（B≈|GT|，继承 D-051 约束真实纪律）；关键读数 =
  **epoch2（第6-10轮）相对 epoch1 的提升**：bandit 学到了"哪个源对当前会话有用"，
  应在复访轮次上领先 static；static 两 epoch 应无系统差异。
- 诚实边界：reward 用 GT 模拟（真实系统=使用反馈）；机制演示级，不进论文 Results。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from infra.embedding import DashScopeEmbedder
from scheduler.models import MemoryItem, QueryContext
from scheduler.shared_pool import SharedMemoryPool
from scheduler.graph import MemoryGraph
from scheduler.coordinator import MemoryScheduler
from scheduler.budget import BudgetController, LambdaDual
from exp_real_exam import QUERIES, gt_indices, load  # 复用真实 query+GT

BUDGET_TOKENS = 2000  # ≈ top-10 条（中文 2 字符/token 口径，approx_tokens）
K = 8                 # recall@8（约束真实：GT 平均 ≈3-6 条）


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
            type=it.get("kind", "fact"), timestamp=float(ts), importance=0.5))
    return out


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


def run_session(items, vecs, use_bandit: bool, rounds, ks):
    """一个会话：R 轮调度+反馈。返回每轮 recall@K(按查询约束真实) 与源命中。"""
    pool = SharedMemoryPool()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    pool.add_batch(mems)
    nbrs = build_neighbors(mems) if use_bandit else None
    # λ 冻结（eta=0）：本实验隔离验证「反馈累积效应」；λ 动态与效用偏置存在
    # 真实交互（紧账本→性价比装填→长项被成本稀释偏置，2026-11-06 链路实测确立），
    # 该交互作为独立发现记录，留 λ×bandit 交互实验专门验证。
    sched = MemoryScheduler(pool, MemoryGraph([], []), DashScopeEmbedder(),
                            budget=BudgetController(dual=LambdaDual(eta=0.0)),
                            use_source_bandit=use_bandit, use_item_bandit=use_bandit,
                            item_neighbors=nbrs)
    recalls, src_hits = [], []
    for qi, K in zip(rounds, ks):
        q = QUERIES[qi]
        qv = np.asarray(DashScopeEmbedder().embed_one(q["q"]), np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        gt = gt_indices(items, q)
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="multi_round", budget=BUDGET_TOKENS)
        dec = sched.schedule(qctx)
        # 按 scores（soft 分）取 top-K——injection_order 被 position_aware 打散，不能直接切片
        injected = [mid for mid, _ in sorted(dec.injected, key=lambda t: -t[1])][:K]
        idx = [int(mid[1:]) for mid in injected]
        rec = len(set(idx) & gt) / max(1, len(gt))
        # 该轮 GT 源是否出现在披露集 owner 里（源级命中；selector 无锚点时 selected_sources 为空）
        owners = {items[i]["owner_project"] for i in gt}
        inj_owners = {items[int(mid[1:])]["owner_project"] for mid in injected}
        hit = 1.0 if owners & inj_owners else 0.0
        recalls.append(rec)
        src_hits.append(hit)
        # 反馈：被用上 +1 / 没被用 0（真实使用反馈语义；±1 会把双 owner 的 u 一起打负，
        # 淹没判别信号——链路实测发现后修正）
        if use_bandit:
            rewards = {mid: (1 if int(mid[1:]) in gt else 0) for mid in injected}
            sched.feedback(dec, rewards)
    return recalls, src_hits


def main():
    items, vecs, calib = load()
    n = len(items)
    # 主题聚焦会话（真实形态：一个 worker 连续干一个项目的活）：
    # Zenith 场 = query{0,2,4} × 2 epoch；ThalX 场 = query{1,3} × 2 epoch（对照，防项目特异性）
    zenith_rounds = [0, 2, 4, 0, 2, 4]
    thalx_rounds = [1, 3, 1, 3]
    all_rounds = zenith_rounds + thalx_rounds
    ks = [min(10, max(3, len(gt_indices(items, QUERIES[qi])))) for qi in all_rounds]
    print(f"[multi-round] 语料 {n} 条；Zenith 场 R={len(zenith_rounds)} + ThalX 场 R={len(thalx_rounds)}"
          f"（各 2 epoch）；K=按查询 min(10,|GT|) 约束真实")

    res = {}
    for arm, flag in (("static", False), ("bandit", True)):
        rec, hit = run_session(items, vecs, flag, all_rounds, ks)
        res[arm] = {"rec": rec, "hit": hit}

    print(f"\n=== 逐轮 recall@K ===")
    print(f"{'轮':>3} {'场':>7} {'query':>26} | {'static':>7} | {'bandit':>7}")
    for r, (qi, K) in enumerate(zip(all_rounds, ks)):
        tag = "Zenith" if qi in (0, 2, 4) else "ThalX"
        q = QUERIES[qi]["q"]
        print(f"{r:>3} {tag:>7} {q[:24]:>26} | {res['static']['rec'][r]:>7.3f} | {res['bandit']['rec'][r]:>7.3f}")

    def epoch_mean(arm, rounds_seg, seg):
        vals = [res[arm]["rec"][i] for i in seg]
        return float(np.mean(vals))

    print(f"\n=== epoch 汇总（累积效应读数：epoch2 − epoch1）===")
    for name, seg in (("Zenith场", list(range(3)) + list(range(6, 9))),):
        pass
    z_e1, z_e2 = list(range(0, 3)), list(range(3, 6))
    t_e1, t_e2 = list(range(6, 8)), list(range(8, 10))
    print(f"{'arm':>7} | {'Zenith e1':>9} {'e2':>6} {'Δ':>7} | {'ThalX e1':>8} {'e2':>6} {'Δ':>7}")
    for arm in ("static", "bandit"):
        z1 = np.mean([res[arm]["rec"][i] for i in z_e1])
        z2 = np.mean([res[arm]["rec"][i] for i in z_e2])
        t1 = np.mean([res[arm]["rec"][i] for i in t_e1])
        t2 = np.mean([res[arm]["rec"][i] for i in t_e2])
        print(f"{arm:>7} | {z1:>9.3f} {z2:>6.3f} {z2-z1:>+7.3f} | {t1:>8.3f} {t2:>6.3f} {t2-t1:>+7.3f}")

    print("\n诚实边界：reward=GT 模拟（真实系统=使用反馈）；确定性可复现；机制演示级。")
    print("判读：bandit 的 Δ > static 的 Δ ⇒ 源级反馈的多轮累积效应成立（E3/E4 尺子补齐）。")


if __name__ == "__main__":
    main()
