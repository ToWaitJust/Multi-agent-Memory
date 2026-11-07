"""压缩披露 L3.5 诚实口径前沿：evidence-v3 GT × 三形态（贪心 vs MCKP DP 精确解）。

诚实分账（防翻车链收口，2026-11-07）：
- C@B(披露)：0/1 披露口径（旧）——compressed 也算命中，预期虚高（对照）；
- C@B(证据,截断)：condensed 命中 = evidence GT trunc240 retain=True；
- C@B(证据,结构)：condensed 命中 = evidence GT struct240 retain=True；
- C@B(严格)：仅 full 算命中。
→ 截断 vs 结构化两种压缩器在同一把诚实尺下对比——这是论文要的结论。

第二轴（2026-11-06 深夜发现：贪心占位碎片化）：
- greedy = budget.py 三形态贪心（shipped 机制）；
- dp = MCKP 精确解：每条记忆互斥选项 {skip, condensed(ρ·v), full(v)}，
  背包 DP（成本粒度=token，B≤8000）→ 消除 covering 挤占 packing 的碎片化。
DP 与贪心共用同一组 soft 分数（dec.scores 全候选集），差异纯归因于求解器。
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
from gt_evidence import load_evidence_gt
from infra.embedding import DashScopeEmbedder
from scheduler.budget import BudgetController, approx_tokens
from scheduler.coordinator import MemoryScheduler
from scheduler.graph import MemoryGraph
from scheduler.models import QueryContext
from scheduler.shared_pool import SharedMemoryPool

CC = 240   # 压缩形态字符预算（与 budget.py 实验口径一致）


def mckp_dp(costs_full, values, cc, rho, B):
    """MCKP 精确解：每条互斥选 {skip, cond, full}，max Σvalue s.t. Σcost≤B。
    返回 (stage_list, used)：stage -1=skip / 0=cond / 1=full。"""
    n = len(values)
    opts = []
    for i in range(n):
        c = costs_full[i]
        cc_i = min(c, cc)
        o = [(0, 0.0, -1)]
        if c <= B:
            if cc_i < c and rho > 0 and rho * values[i] > 0:
                o.append((cc_i, rho * values[i], 0))
            o.append((c, values[i], 1))
        opts.append(o)
    NEG = -1e18
    dp = [0.0] * (B + 1)
    choice = []
    for i in range(n):
        ndp = [NEG] * (B + 1)
        ch = [0] * (B + 1)
        oi_list = opts[i]
        for b in range(B + 1):
            best = NEG
            bo = 0
            for oi, (c, v, _s) in enumerate(oi_list):
                if c <= b:
                    cand = dp[b - c] + v
                    if cand > best:
                        best = cand
                        bo = oi
            ndp[b] = best
            ch[b] = bo
        dp = ndp
        choice.append(ch)
    # 回溯（从 b=B 满容量开始）
    stages = [-1] * n
    used = 0
    b = B
    for i in range(n - 1, -1, -1):
        oi = choice[i][b]
        c, v, s = opts[i][oi]
        if s >= 0:
            stages[i] = s
            used += c
        b -= c
    return stages, used


def honest_cb(injected_idx, disclosure, gt, ev_q, cvar="qaw240"):
    """单 query 诚实 C@B 分账。ev_q: {idx_str: {variant: {"retain": bool}}}。
    cvar = condensed 形态对应的 evidence 变体名（压缩器与判定变体一一对应）。
    返回 (C@B披露, C@B诚实(qaw), C@B严格)。"""
    n_gt = max(1, len(gt))
    disc = evid = strict = 0
    for g in gt:
        d = disclosure.get(f"m{g}")
        if d == "full":
            disc += 1
            evid += 1
            strict += 1
        elif d == "condensed":
            disc += 1
            if ev_q.get(str(g), {}).get(cvar, {}).get("retain", False):
                evid += 1
    return (disc / n_gt, evid / n_gt, strict / n_gt)


def main():
    items, vecs, calib = load()
    nec = load_necessity_gt()
    ev = load_evidence_gt()
    mems = to_memory_items(items)
    for m, v in zip(mems, vecs):
        m.embedding = v
    emb = DashScopeEmbedder()

    RHOS = (0.3, 0.5, 0.7, 0.9)
    print("=== 压缩披露诚实口径前沿（evidence-v3 GT，压缩器=qaw query感知）===")
    for cc in (240, 480):
        cvar = f"qaw{cc}"
        for bt in (4000, 8000):
            print(f"\n--- CC={cc} 预算={bt}")
            print(f"{'设置':>14} | {'C@B披露':>7} {'C@B诚实':>7} "
                  f"{'C@B严格':>7} {'全文率':>6} {'条数':>5}")

            # 基线 off（全部全文披露）
            acc = {k: [] for k in ("disc", "ev", "strict", "fr", "n")}
            for qi, q in enumerate(QUERIES):
                gt = necessity_gt(nec, qi)
                ev_q = ev.get(str(qi), {})
                pool = SharedMemoryPool()
                pool.add_batch(mems)
                sched = MemoryScheduler(pool, MemoryGraph([], []), emb,
                                        budget=BudgetController(dual=None))
                qctx = QueryContext(query=q["q"], agent_role="worker-0",
                                    task_stage="honest", budget=bt)
                dec = sched.schedule(qctx)
                injected = [mid for mid, _ in dec.injected]
                idx = {int(m[1:]) for m in injected}
                d, e, sr = honest_cb(idx, {m: "full" for m in injected}, gt, ev_q, cvar)
                acc["disc"].append(d); acc["ev"].append(e)
                acc["strict"].append(sr); acc["fr"].append(1.0); acc["n"].append(len(idx))
            print(f"{'off(旧行为)':>14} | {np.mean(acc['disc']):>7.3f} {np.mean(acc['ev']):>7.3f} "
                  f"{np.mean(acc['strict']):>7.3f} "
                  f"{np.mean(acc['fr']):>6.2f} {np.mean(acc['n']):>5.1f}")

            # 每条 query 的 soft 分数与全文成本（一次获取，贪心/DP 共用）
            per_q = []
            for qi, q in enumerate(QUERIES):
                pool = SharedMemoryPool()
                pool.add_batch(mems)
                sched = MemoryScheduler(pool, MemoryGraph([], []), emb,
                                        budget=BudgetController(dual=None))
                qctx = QueryContext(query=q["q"], agent_role="worker-0",
                                    task_stage="scores", budget=bt)
                dec = sched.schedule(qctx)
                ids = sorted(dec.scores.keys(), key=lambda s: int(s[1:]))
                vals = [dec.scores[m] for m in ids]
                cf = [approx_tokens(items[int(m[1:])]["content"]) for m in ids]
                per_q.append((qi, ids, vals, cf))

            for rho in RHOS:
                # --- greedy（shipped 机制）
                acc = {k: [] for k in ("disc", "ev", "strict", "fr", "n")}
                for qi, q in enumerate(QUERIES):
                    gt = necessity_gt(nec, qi)
                    ev_q = ev.get(str(qi), {})
                    pool = SharedMemoryPool()
                    pool.add_batch(mems)
                    bc = BudgetController(dual=None, condense_chars=cc, condense_rho=rho)
                    sched = MemoryScheduler(pool, MemoryGraph([], []), emb, budget=bc)
                    qctx = QueryContext(query=q["q"], agent_role="worker-0",
                                        task_stage="greedy", budget=bt)
                    dec = sched.schedule(qctx)
                    injected = [mid for mid, _ in dec.injected]
                    idx = {int(m[1:]) for m in injected}
                    d, e, sr = honest_cb(idx, dec.diagnostics.get("disclosure", {}), gt, ev_q, cvar)
                    dd = dec.diagnostics["disclosure"]
                    n_cond = sum(1 for v in dd.values() if v == "condensed")
                    n_full = sum(1 for v in dd.values() if v == "full")
                    acc["disc"].append(d); acc["ev"].append(e)
                    acc["strict"].append(sr)
                    acc["fr"].append(n_full / max(1, n_full + n_cond))
                    acc["n"].append(len(injected))
                print(f"{f'greedy ρ={rho}':>14} | {np.mean(acc['disc']):>7.3f} {np.mean(acc['ev']):>7.3f} "
                      f"{np.mean(acc['strict']):>7.3f} "
                      f"{np.mean(acc['fr']):>6.2f} {np.mean(acc['n']):>5.1f}")

                # --- MCKP DP（精确解，同分数同成本）
                acc = {k: [] for k in ("disc", "ev", "strict", "fr", "n")}
                for qi, ids, vals, cf in per_q:
                    gt = necessity_gt(nec, qi)
                    ev_q = ev.get(str(qi), {})
                    stages, _used = mckp_dp(cf, vals, cc, rho, bt)
                    disclosure = {}
                    for j, m in enumerate(ids):
                        if stages[j] == 0:
                            disclosure[m] = "condensed"
                        elif stages[j] == 1:
                            disclosure[m] = "full"
                    idx = {int(m[1:]) for m, s in disclosure.items()}
                    d, e, sr = honest_cb(idx, disclosure, gt, ev_q, cvar)
                    n_cond = sum(1 for s in stages if s == 0)
                    n_full = sum(1 for s in stages if s == 1)
                    acc["disc"].append(d); acc["ev"].append(e)
                    acc["strict"].append(sr)
                    acc["fr"].append(n_full / max(1, n_full + n_cond))
                    acc["n"].append(len(idx))
                print(f"{f'dp     ρ={rho}':>14} | {np.mean(acc['disc']):>7.3f} {np.mean(acc['ev']):>7.3f} "
                      f"{np.mean(acc['strict']):>7.3f} "
                      f"{np.mean(acc['fr']):>6.2f} {np.mean(acc['n']):>5.1f}")

    print("\n读法：C@B诚实 = condensed 命中按 evidence-v3 qaw 变体 retain 判定；")
    print("论文结论点 = ①off vs 压缩披露在诚实尺下的真实关系；②greedy vs dp 的模型误差；")
    print("③CC（压缩预算）×ρ 的前沿形态。")


if __name__ == "__main__":
    main()
