"""E7-long：渐进式披露在合成的长语料上的重审（2026-11-07 涂总拍板合成）。

背景链：
1. E7（原语料）：占位+跨轮展开 > cond_fixed（轨迹 0.28→0.41 回升），机制成立；
2. E7-v2（原语料+LLM 摘要）：全档胜 e7 但全档输 static——原语料条目中位
   726 字符，预算装 11 条，「条目长 >> 预算/|GT|」前提不成立 → 渐进披露线
   以"场景适配问题"关闭；
3. 涂总判定：真实语料残缺（实测 124/232 条非句末收尾），**必须合成**——
   把考场修到机制前提成立的地方，验证的合成方式 = 拼接（零幻觉，
   事实 100% 来自真实条目，corpus-long-v1）。

证据基座（evidence-long-v1，33 对 LLM 判定，t=0）：
- full 1.0 / qaw960 0.545 / qaw480 0.424 / sum480 0.182 / sum960 0.212 /
  sum1920 0.152 / trunc960 0.091
- **排序反转**：原语料 LLM 摘要最强（0.444），长语料上崩（query 无关摘要
  稀释证据细节）；query 感知压缩反而最强——压缩必须以查询为参照，
  语料越长越成立。

臂（占位主档 qaw960，evidence retain 最高档；ρ=0.5 默认）：
- static:   装不下丢弃
- qaw_fixed: qaw960 占位，无展开（单轮压缩披露，判死形态对照）
- e7:       qaw960 占位 + 跨轮后验展开（上轮占位被用 → 本轮 force_full）
- oracle:   每轮全全文（成本天花板；长文档下预算也常装不下——如实计）

预算档 {10000, 6000, 3000}（文档中位 ≈4400 tok：3000 档全文装不下、
6000 档展开单篇可行、10000 档展开两篇）。

证伪条件（事先写死）：
- e7 诚实 C@B(全程均值) ≤ qaw_fixed（同占位无展开）→ 展开机制在长语料失败；
- e7 成本 ≥ 0.95 × oracle → 无成本优势，负结果；
- e7 在 10000 档 ≤ static → 展开也救不回，机制关闭（此时结论可外推）。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import exp_real_exam
from exp_multi_round import to_memory_items, build_graph_edges, make_graph_bias_fn
from gen_queries import load_queries_ext
from scheduler.models import QueryContext
from scheduler.shared_pool import SharedMemoryPool
from scheduler.graph import MemoryGraph
from scheduler.coordinator import MemoryScheduler
from scheduler.budget import BudgetController, LambdaDual
from infra.embedding import DashScopeEmbedder

exp_real_exam.QUERIES.extend(load_queries_ext())

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORPUS_L = os.path.join(ROOT, "data", "real_corpus", "corpus_long.jsonl")
META = os.path.join(ROOT, "data", "real_corpus", "corpus_long_meta.json")
EVID_L = os.path.join(ROOT, "data", "real_exam", "gt_evidence_long.json")

BUDGET_TOKENS = 6000
CC = 960            # 占位字符档（qaw960，retain 0.545）
S_SEEDS = 5


def gt_docs_for(meta, qi: int) -> dict:
    """{doc_idx: [原必要条目 idx]}"""
    return {int(d): ids for d, ids in meta["gt_docs"].get(str(qi), {}).items()}


def run_e7_long_session(docs, vecs, meta, evid, rounds, ks, mode: str):
    """mode ∈ static / qaw_fixed / e7 / e7v3 / oracle。文档级三本账。

    e7v3（缺口驱动展开，2026-11-09 立项）：上轮以 condensed 注入但未命中
    （qaw960 retain 失败 = reward<0.5 的条目级代理）→ 本轮 force 展开；
    单轮最多 1 篇（注入序首位 = 调度分数序，零 embedding 成本的相关性代理）。
    与旧 e7（正反馈：被用上才展开）方向相反——§5 已证旧信号亮的地方不需要展开。
    """
    pool = SharedMemoryPool()
    mems = to_memory_items(docs)
    for m, v in zip(mems, vecs):
        m.embedding = v
    pool.add_batch(mems)
    adj = build_graph_edges(docs, mems, vecs)
    condense_chars = None if mode in ("static", "oracle") else CC
    sched = MemoryScheduler(pool, MemoryGraph([], []), DashScopeEmbedder(),
                            budget=BudgetController(dual=LambdaDual(eta=0.0),
                                                    condense_chars=condense_chars),
                            graph_bias_fn=make_graph_bias_fn(adj, mems))
    from exp_real_exam import QUERIES
    rf, rd, re_, toks = [], [], [], 0
    expanded: set = set()
    used_evidence: set = set()
    prev_qi = None
    prev_gaps_ranked: list = []   # e7v3: 上轮缺口条目（按注入序 = 分数序）
    n_force = 0                   # e7v3: 实际触发展开的轮数
    for qi, K in zip(rounds, ks):
        if prev_qi is not None and qi != prev_qi:
            sched.reset_session()
            used_evidence.clear()
            expanded.clear()
            prev_gaps_ranked.clear()
        prev_qi = qi
        q = QUERIES[qi]
        qctx = QueryContext(query=q["q"], agent_role="worker-0",
                            task_stage="e7long", budget=BUDGET_TOKENS)
        force = set(expanded) if mode == "e7" else None
        if mode == "e7v3" and prev_gaps_ranked:
            force = {f"m{prev_gaps_ranked[0]}"}  # 单轮最多 1 篇（mid 字符串，与 e7 一致）
            n_force += 1
        dec = sched.schedule(qctx, force_full_ids=force)
        disclosure = dec.diagnostics.get("disclosure", {})
        injected = [mid for mid, _ in dec.injected]
        toks += int(dec.diagnostics.get("budget_usage", {}).get("token", 0))
        idx = {int(mid[1:]) for mid in injected}
        gtd = gt_docs_for(meta, qi)
        # 诚实账：doc full → 命中；doc condensed → qaw960 retain
        hits = 0
        hit_docs = set()
        for d, src_ids in gtd.items():
            d_state = disclosure.get(f"m{d}")
            if d_state == "full":
                hits += 1
                hit_docs.add(d)
            elif d_state == "condensed":
                if evid.get(str(qi), {}).get(str(d), {}).get("qaw960", {}).get("retain", False):
                    hits += 1
                    hit_docs.add(d)
        re_.append(hits / max(1, len(gtd)))
        # 披露账 / 全文账（对照，不改判）
        rd.append(len([d for d in gtd if disclosure.get(f"m{d}") in ("full", "condensed")])
                  / max(1, len(gtd)))
        rf.append(len([d for d in gtd if disclosure.get(f"m{d}") == "full"])
                  / max(1, len(gtd)))
        # 反馈：GT doc 占位被用 → 下轮展开（旧 e7：正反馈）
        for d in gtd:
            if f"m{d}" in injected and disclosure.get(f"m{d}") == "condensed":
                if d in hit_docs:
                    used_evidence.add(f"m{d}")
        if mode == "e7":
            expanded |= used_evidence
        # e7v3（缺口驱动）：condensed 注入但未命中 → 记入下轮展开候选。
        # 按注入顺序过滤 = 调度分数序作相关性代理（不调 embedding）。
        if mode == "e7v3":
            inj_order = [int(mid[1:]) for mid, _ in dec.injected]
            prev_gaps_ranked = [d for d in inj_order
                                if d in gtd
                                and disclosure.get(f"m{d}") == "condensed"
                                and d not in hit_docs]
    return rf, rd, re_, toks, n_force


def main():
    docs = [json.loads(l) for l in open(CORPUS_L, encoding="utf-8") if l.strip()]
    meta = json.load(open(META, encoding="utf-8"))
    evid = json.load(open(EVID_L, encoding="utf-8"))["verdicts"]
    emb = DashScopeEmbedder()
    vecs = emb.embed([d["content"] for d in docs])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9

    n_total = len(exp_real_exam.QUERIES)
    themes = list(range(n_total))
    ks_map = {qi: min(12, max(4, len(gt_docs_for(meta, qi)))) for qi in themes}
    rng = np.random.default_rng(2026)
    perms = [rng.permutation(themes) for _ in range(S_SEEDS)]

    arms = ("static", "qaw_fixed", "e7", "e7v3", "oracle")
    for BT in (16000, 10000, 6000, 3000):
        globals()["BUDGET_TOKENS"] = BT
        agg = {a: {"rf": [], "rd": [], "re": [], "tok": 0, "expand": 0} for a in arms}
        for perm in perms:
            rounds, ks = [], []
            for qi in perm:
                rounds += [qi, qi, qi]
                ks += [ks_map[qi]] * 3
            for arm in arms:
                rf, rd, re_, tk, nf = run_e7_long_session(docs, vecs, meta, evid,
                                                          rounds, ks, arm)
                agg[arm]["rf"] += rf
                agg[arm]["rd"] += rd
                agg[arm]["re"] += re_
                agg[arm]["tok"] += tk
                agg[arm]["expand"] += nf
        print(f"\n--- 预算 {BT} tok（文档中位 ≈4400 tok）---")
        print(f"{'臂':>10} | {'full账':>7} {'披露账':>7} {'诚实账':>7} {'总tok':>8} {'触发轮':>6}")
        for arm in arms:
            a = agg[arm]
            print(f"{arm:>10} | {np.mean(a['rf']):>7.3f} {np.mean(a['rd']):>7.3f} "
                  f"{np.mean(a['re']):>7.3f} {a['tok']:>8d} {a['expand']:>6d}")
        n3 = len(agg["e7"]["re"]) // 3 * 3
        rst = np.asarray(agg["static"]["re"][:n3]).reshape(-1, 3)
        rqf = np.asarray(agg["qaw_fixed"]["re"][:n3]).reshape(-1, 3)
        re7 = np.asarray(agg["e7"]["re"][:n3]).reshape(-1, 3)
        rv3 = np.asarray(agg["e7v3"]["re"][:n3]).reshape(-1, 3)
        print(f"  轨迹(诚实): static {rst.mean(0).round(3)} | qaw_fixed "
              f"{rqf.mean(0).round(3)} | e7 {re7.mean(0).round(3)} | "
              f"e7v3 {rv3.mean(0).round(3)}")

    # 显著性：e7v3 − qaw_fixed 逐轮配对 bootstrap（e7v3 立项主判据，事先写死）
    print("\n=== 显著性：e7v3 − qaw_fixed（逐轮配对，paired bootstrap B=10000）===")
    print("判据：Δ>0 且 p<0.05（机制成立）；预算占用 e7v3_tok / qaw_fixed_tok ≤ 1.15")
    for BT in (16000, 10000, 6000, 3000):
        globals()["BUDGET_TOKENS"] = BT
        diffs, tok_v3, tok_q = [], 0, 0
        for perm in perms:
            rounds, ks = [], []
            for qi in perm:
                rounds += [qi, qi, qi]
                ks += [ks_map[qi]] * 3
            _, _, re_v3, tk3, nf = run_e7_long_session(docs, vecs, meta, evid,
                                                       rounds, ks, "e7v3")
            _, _, re_q, tkq, _ = run_e7_long_session(docs, vecs, meta, evid,
                                                     rounds, ks, "qaw_fixed")
            diffs.extend(v - s for v, s in zip(re_v3, re_q))
            tok_v3 += tk3
            tok_q += tkq
        d = np.asarray(diffs)
        rng2 = np.random.default_rng(0)
        idx = rng2.integers(0, len(d), size=(10000, len(d)))
        boots = d[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = float((boots <= 0).mean() if d.mean() > 0 else (boots >= 0).mean())
        ratio = tok_v3 / max(1, tok_q)
        cost_ok = "≤1.15✓" if ratio <= 1.15 else f"{ratio:.2f}✗"
        print(f"  预算 {BT:>5}: Δ={d.mean():+.3f} CI[{lo:+.3f},{hi:+.3f}] "
              f"p{'<0.001' if p < 0.001 else f'={p:.4f}'} "
              f"{'PASS' if (d.mean() > 0 and lo > 0 and p < 0.05) else 'FAIL'} "
              f"| 预算比 {cost_ok}")

    print("\n判据（事先写死）：e7v3>qaw_fixed 且 p<0.05 且预算比≤1.15 = 缺口驱动"
          "展开成立；若触发轮数≈0 = 信号在 GT 模拟下不可观测，副线关闭留真机再验。")


if __name__ == "__main__":
    main()
