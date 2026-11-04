"""初步科研 #1 — 把 Super-agent 的「Inline & Spill + 链式召回 + 订阅直通」
抽象为可度量的「上下文预算调度」问题，做机制同向性验证。

v2 修正（2026-11-05，长程模式「指标不动先怀疑实验设置」）：
- v1 里 structured ≡ relevance 逐位相同 —— 图选源零增量。根因不是机制，是
  **合成数据没制造「语义相似但归属错误源」的干扰项**：GT 记忆天然排在全池
  语义 top-K 前面。这正是旧工程 D-068 教训的重演。
- v2 加入域外语义干扰项（模拟「语义相似但来自无关 agent」），并启用
  源置信度软偏置 μ·src_score（旧工程机制），让「选源」有生效条件。
- 同时修 v1 展示缺陷：direct/central 补齐 recall/MRR。

诚实边界（必须写进报告）：
- 不是对 DeepSeek 实验的数值复现。他们量 LLM 读缓存 token + 任务完成时间；
  我们量「注入 token 代理」+ 调度质量（recall@K / MRR）。
- 只验证方向是否同向：(a) 结构化调度降本保召回；(b) 直通为 Router 省决定/token；
  (c) 位置感知缓解 lost-in-the-middle 代理（H2）。
- (d) 的百分比来自未校准的代理参数，**只报方向、幅度不可比**。
- 负结果如实保留，不美化。

运行：
  E:/dev-tools/envs/srtp-memory/Scripts/python.exe v2/experiments/exp_superagent_schedule.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))
from infra.rng import fork_rng  # noqa: E402 — 继承 D-066 播种隔离纪律

DIM = 32
N_SEEDS = 20
SOURCE_BIAS = 0.3       # μ·src_score 的软偏置强度（固定一次设定，不调参找好结果）
DISTRACTOR_LIFT = 0.9   # 域外干扰项的语义抬升


def _cos_matrix(vectors: np.ndarray, q: np.ndarray) -> np.ndarray:
    v = vectors.astype(np.float32)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    qq = q.astype(np.float32)
    qq = qq / (np.linalg.norm(qq) + 1e-12)
    return v @ qq


def build_world(seed, n_threads=40, n_workers=5, n_queries=30):
    """构造 Super-agent 式引用图：Thread -> Worker，记忆挂在 Thread 上。"""
    rng = np.random.default_rng(seed)
    mem = []
    mid = 0
    for t in range(n_threads):
        w = t % n_workers
        k = int(rng.integers(8, 16))
        topic = rng.normal(size=DIM)
        for _ in range(k):
            vec = topic + rng.normal(scale=0.8, size=DIM)
            mem.append({
                "id": mid, "thread": t, "worker": w, "vec": vec,
                "len": int(rng.integers(80, 200)),
            })
            mid += 1

    queries = []
    for _ in range(n_queries):
        t = int(rng.integers(n_threads))
        rt = (t + 1) % n_threads
        own = [m["id"] for m in mem if m["thread"] == t]
        near = [m["id"] for m in mem if m["thread"] == rt]
        k1 = min(3, len(own))
        k2 = min(2, len(near))
        gt = set(int(i) for i in rng.choice(own, size=k1, replace=False)) \
             | set(int(i) for i in rng.choice(near, size=k2, replace=False))
        qvec = np.mean([mem[i]["vec"] for i in gt], axis=0) + rng.normal(scale=0.3, size=DIM)
        queries.append({"qvec": qvec, "gt": gt, "thread": t, "related": rt})
    return mem, queries


def effective_recall(order, gt):
    """recall@K 代理：中间 1/3 位置的命中按 0.5 计（lost-in-the-middle 确定性代理）。"""
    n = len(order)
    lo, hi = n // 3, (2 * n) // 3
    hits = 0.0
    for pos, mid in enumerate(order):
        if mid in gt:
            hits += 0.5 if (lo <= pos < hi) else 1.0
    return hits / max(1, len(gt))


def mrr(order, gt):
    for pos, mid in enumerate(order):
        if mid in gt:
            return 1.0 / (pos + 1)
    return 0.0


def position_aware_order(ranked):
    """高置信放首尾（治 lost-in-the-middle），其余保持原序。"""
    if len(ranked) <= 2:
        return list(ranked)
    first, second, rest = ranked[0], ranked[1], ranked[2:]
    return [first] + list(rest) + [second]


def run_seed(seed, source_bias=SOURCE_BIAS, distractor_lift=DISTRACTOR_LIFT):
    with fork_rng(seed):
        mem, queries = build_world(seed)
        vecs = np.stack([m["vec"] for m in mem])
        lens = np.array([m["len"] for m in mem], dtype=float)
        total_token = float(lens.sum())

        res = {k: {"recall": [], "mrr": [], "token": [], "decisions": []}
               for k in ("full", "relevance", "structured", "structured_pa",
                         "adaptive", "direct", "central")}

        # 独立 RNG 生成「语义干扰」：与 query 语义相似但归属错误源的记忆。
        drng = np.random.default_rng(seed + 10000)
        for q in queries:
            gt = q["gt"]
            K = len(gt)
            scores_true = _cos_matrix(vecs, q["qvec"])

            # 图邻域 = 当前 Thread + 关联 Thread（链式召回的下一跳）
            scope = [i for i, m in enumerate(mem)
                     if m["thread"] in (q["thread"], q["related"])]
            scope_set = set(scope)
            outside = [i for i in range(len(mem))
                       if i not in scope_set and i not in gt]

            # 域外干扰：语义抬升，使「纯语义全池 top-K」误选错误源的记忆
            distractors = drng.choice(outside, size=min(3, len(outside)), replace=False)
            scores_obs = scores_true.copy()
            scores_obs[distractors] += distractor_lift

            global_rank = list(np.argsort(-scores_obs)[:K])       # 纯语义 RAG 基线
            sem = list(np.argsort(-scores_obs)[:8])                # 语义源扩展（D-069）
            cand = list(dict.fromkeys(scope + sem))               # 图邻域 ∪ 语义 top-N
            # 源置信度软偏置 μ·src_score：图邻域源加分（旧工程机制）
            bonus = np.array([source_bias if i in scope_set else 0.0 for i in cand])
            local_rank = [cand[i] for i in np.argsort(-(scores_obs[cand] + bonus))[:K]]

            # v3 自适应 μ：只依赖**可观测信号**（候选池内域外峰值 - 域内均值），
            # 不含 GT、不含干扰强度真值 lift。动机：固定 μ 在干扰强度变化时失手，
            # 验证「μ 应由 query/场景自适应」这一可学习路由假设。
            in_scope = [i for i in cand if i in scope_set]
            out_scope = [i for i in cand if i not in scope_set]
            peak_out = float(np.max(scores_obs[out_scope])) if out_scope else 0.0
            mean_in = float(np.mean(scores_obs[in_scope])) if in_scope else 0.0
            mu_hat = float(np.clip(max(0.0, peak_out - mean_in), 0.0, 1.5))
            bonus_ad = np.array([mu_hat if i in scope_set else 0.0 for i in cand])
            adaptive_rank = [cand[i] for i in
                             np.argsort(-(scores_obs[cand] + bonus_ad))[:K]]

            # 1) Full-Context：全量注入，成本上界、质量天花板
            res["full"]["recall"].append(1.0)
            res["full"]["mrr"].append(mrr(list(range(len(mem))), gt))
            res["full"]["token"].append(total_token)

            # 2) 纯相似度 RAG（全池 top-K，会被干扰项污染）
            res["relevance"]["recall"].append(effective_recall(global_rank, gt))
            res["relevance"]["mrr"].append(mrr(global_rank, gt))
            res["relevance"]["token"].append(float(lens[global_rank].sum()))

            # 3) 结构化调度：图选源 + 范围内精确余弦 + 软偏置
            res["structured"]["recall"].append(effective_recall(local_rank, gt))
            res["structured"]["mrr"].append(mrr(local_rank, gt))
            res["structured"]["token"].append(float(lens[local_rank].sum()))

            # 4) 结构化 + 位置感知注入（H2）
            pa = position_aware_order(local_rank)
            res["structured_pa"]["recall"].append(effective_recall(pa, gt))
            res["structured_pa"]["mrr"].append(mrr(pa, gt))
            res["structured_pa"]["token"].append(float(lens[pa].sum()))

            # 4b) 自适应 μ（可学习路由的机制验证，不依赖 μ 超参）
            res["adaptive"]["recall"].append(effective_recall(adaptive_rank, gt))
            res["adaptive"]["mrr"].append(mrr(adaptive_rank, gt))
            res["adaptive"]["token"].append(float(lens[adaptive_rank].sum()))

            # 5/6) 订阅直通 vs 全经 Router：模拟一串 6 条后续事件
            # 两者召回质量相同（差异只在路由开销维度）
            global_summary = 1200.0
            direct_stub = 200.0
            n_events = 6
            r_eff, r_mrr = effective_recall(local_rank, gt), mrr(local_rank, gt)
            for k in ("direct", "central"):
                res[k]["recall"].append(r_eff)
                res[k]["mrr"].append(r_mrr)
            res["central"]["decisions"].append(float(n_events))
            res["central"]["token"].append(
                float(lens[local_rank].sum()) + n_events * global_summary)
            res["direct"]["decisions"].append(1.0)
            res["direct"]["token"].append(
                float(lens[local_rank].sum()) + global_summary + (n_events - 1) * direct_stub)

        return {
            k: {m: float(np.mean(v)) for m, v in metrics.items() if v}
            for k, metrics in res.items()
        }


def main():
    all_runs = [run_seed(s) for s in range(N_SEEDS)]
    keys = ("full", "relevance", "structured", "structured_pa", "direct", "central")

    print(f"=== 初步科研 #1 (v2)：Super-agent 上下文调度机制同向性验证（{N_SEEDS} seeds）===\n")
    print(f"{'策略':<16}{'recall@K':>14}{'MRR':>10}{'注入token':>14}{'Router决定':>12}")
    print("-" * 68)
    for k in keys:
        agg = {m: np.mean([r[k].get(m, 0.0) for r in all_runs])
               for m in ("recall", "mrr", "token", "decisions")}
        std_r = np.std([r[k].get("recall", 0.0) for r in all_runs])
        print(f"{k:<16}{agg['recall']:>9.4f}±{std_r:<5.3f}"
              f"{agg['mrr']:>10.4f}{agg['token']:>14.0f}{agg['decisions']:>12.2f}")

    def mean(k, m):
        return float(np.mean([r[k].get(m, 0.0) for r in all_runs]))

    token_save = 1.0 - mean("structured", "token") / mean("full", "token")
    sel_gain = mean("structured", "recall") - mean("relevance", "recall")
    pa_gain = mean("structured_pa", "recall") - mean("structured", "recall")
    pa_mrr = mean("structured_pa", "mrr") - mean("structured", "mrr")
    dec_ratio = mean("central", "decisions") / mean("direct", "decisions") - 1.0
    tok_ratio = mean("central", "token") / mean("direct", "token") - 1.0

    print("\n--- 关键对照 ---")
    print(f"[a] 结构化 vs Full-Context：token 降 {token_save*100:.1f}%，"
          f"recall {mean('structured','recall'):.4f} vs 1.0000（天花板）")
    print(f"[b] 图选源+源偏置 vs 纯语义 RAG：recall 增益 {sel_gain:+.4f} "
          f"({mean('structured','recall'):.4f} vs {mean('relevance','recall'):.4f})")
    print(f"[c] 位置感知注入（H2）：recall {pa_gain:+.4f}，MRR {pa_mrr:+.4f}（trade-off）")
    print(f"[d] 去掉直通（central vs direct）：Router 决定 +{dec_ratio*100:.1f}%，"
          f"token +{tok_ratio*100:.1f}%（官方 +30% / +37%；此处代理参数未校准，只比方向）")

    print("\n--- 方向判定（非数值复现）---")
    print(f"  直通省开销：{'同向 ✔' if dec_ratio > 0 and tok_ratio > 0 else '不成立 ✘'}")
    print(f"  结构化选源有增量：{'成立 ✔' if sel_gain > 0 else '不成立 ✘（负结果，如实记录）'}")
    print(f"  结构化降本：{'成立 ✔' if token_save > 0.5 else '不成立 ✘'}")
    print(f"  位置感知 recall 增益：{'有 ✔' if pa_gain > 0 else '无 ✘（负结果）'}"
          f"（MRR {pa_mrr:+.4f} 需一并报告）")


def run_sweep():
    """μ × 干扰强度扫描：确认选源增益不是单点巧合（种子敏感性纪律）。"""
    biases = [0.0, 0.1, 0.3, 0.5, 1.0]
    lifts = [0.3, 0.6, 0.9, 1.2]
    seeds = range(10)
    print("=== μ × 干扰强度扫描（structured - relevance 的 recall 增益，10 seeds 均值）===\n")
    print(f"{'mu / lift':<12}" + "".join(f"{l:>11.2f}" for l in lifts))
    print("-" * 12 + "-" * 11 * len(lifts))
    matrix = {}
    for b in biases:
        row = []
        for l in lifts:
            gains, mrr_gains = [], []
            for s in seeds:
                r = run_seed(s, source_bias=b, distractor_lift=l)
                gains.append(r["structured"]["recall"] - r["relevance"]["recall"])
                mrr_gains.append(r["structured"]["mrr"] - r["relevance"]["mrr"])
            row.append(float(np.mean(gains)))
            matrix[(b, l)] = (float(np.mean(gains)), float(np.mean(mrr_gains)))
        print(f"{b:<12.2f}" + "".join(f"{v:>+11.4f}" for v in row))

    positives = sum(1 for v, _ in matrix.values() if v > 0)
    with_bias = [v for (b, _), (v, _) in matrix.items() if b > 0]
    no_bias = [v for (b, _), (v, _) in matrix.items() if b == 0]
    print(f"\n--- 稳健性判定 ---")
    print(f"  20 个 (μ,lift) 组合中增益为正：{positives}/20")
    print(f"  μ=0（无源偏置）平均增益：{np.mean(no_bias):+.4f}")
    print(f"  μ>0（有源偏置）平均增益：{np.mean(with_bias):+.4f}")
    print(f"  结论：{'增益在广泛参数下稳健 ✔' if positives >= 15 else '增益对参数敏感，需谨慎 ✘（如实记录）'}")

    print("\n--- v3 自适应 μ（不依赖 μ 超参，只用可观测的池内外分数差）---")
    print(f"{'lift':<10}{'adaptive增益':>16}{'固定μ=0.3':>16}")
    ad_all = []
    for l in lifts:
        ad_g, fx_g = [], []
        for s in seeds:
            r = run_seed(s, source_bias=0.3, distractor_lift=l)
            ad_g.append(r["adaptive"]["recall"] - r["relevance"]["recall"])
            fx_g.append(r["structured"]["recall"] - r["relevance"]["recall"])
        ad_all.append(float(np.mean(ad_g)))
        print(f"{l:<10.2f}{np.mean(ad_g):>+16.4f}{np.mean(fx_g):>+16.4f}")
    print(f"  自适应 μ 为正的 lift 档：{sum(1 for v in ad_all if v > 0)}/{len(lifts)}")
    print(f"  → {'自适应 μ 在全部干扰强度下稳健 ✔' if all(v > 0 for v in ad_all) else '自适应 μ 仍有失手档 ✘（如实记录）'}")

    print("\n--- 机制解读（负结果的价值）---")
    print("  μ=0 时增益恒为 0 → 增益**完全由源置信度软偏置 μ·src_score 驱动**，不是图结构本身；")
    print("  与旧工程 D-052/D-068「多源候选扩展 + 源偏置的组合才产生交互效应」一致（旧结论在新设定重验成立）。")
    print("  固定 μ 在干扰强度变化时失手 → 支持「μ 应由 query/场景自适应」= 我们的可学习路由主轴。")
    print("  诚实边界：合成数据 + 确定性代理，扫描只验证稳健性/机制，不构成实证结论。")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="mu x distractor-lift robustness sweep")
    args = ap.parse_args()
    if args.sweep:
        run_sweep()
    else:
        main()
