"""E6#2 难例考场：陈旧/冲突场景（H4 的机制级验证，2026-11-06）。

动机（诚实记录）：exp_real_exam 的 keyword GT 下纯语义已最优（C@B 曲线与 gate 完全相同），
「同成本更高完整度」显不出来 —— E5#1 场景太易。本实验构造**纯语义必然为难的考题**：
同主题多版本项组（新旧结论 cos≈0.9，语义几乎不可分），GT = 最新版本。
纯语义 RAG 在新旧之间接近抛硬币；只有 time 判定依据（02 v3.0 §5.5 冲突组新鲜优先）
能确定性裁决 —— 这正是 H4 的证伪现场。

材料：真实语料（零编造）中程序化挖掘的同项目高相似项组（cos>=0.85，L0 挖掘阈值，
输出供审计）。

策略对比：
- base：纯语义 RAG（全池打分，无预算感知、无冲突感知）
- gate_nofresh：来源闸门 + 渐进披露，但**无**冲突裁决（隔离新鲜度的净增量）
- gate_fresh：来源闸门 + 渐进披露 + 冲突组硬过滤 |S∩g|≤1、组内新鲜优先（H4 硬规则版）

指标：C@B（GT=最新版）、**陈旧混入率**（披露集里的旧版本占比——防灌水尺的冲突特化）、
裁决正确率（H4 主判据）、CostProbe 分层成本。

诚实边界：机制演示级；source gate 沿用 source_hint（oracle 源提示，与 exp_real_exam
同口径）；query 由新旧版本共享关键词程序化生成（审计型，生成规则落盘）。
"""
from __future__ import annotations

import difflib
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
from infra.embedding import DashScopeEmbedder
from infra.cost_probe import CostProbe
from harness.metrics_cb import completeness_at_budget, front_summary

CORPUS = os.path.join(os.path.dirname(__file__), "..", "data", "real_corpus", "corpus.jsonl")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "real_exam", "hard_exam_results.json")
MINE_COS = 0.85        # 冲突组挖掘阈值（L1 标定量：实测语料多版本对集中在 0.85+，见 README 注）
MAX_QUERIES = 15       # 取相似度最高的前 N 组（防长尾稀释）


def load():
    items = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    emb = DashScopeEmbedder()
    vecs = emb.embed([it["content"] for it in items])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    return items, vecs


def ts_key(it):
    """时间排序键：日期字符串 + 语料内序号（同日按追加序，诚实 tie-break）。"""
    return (str(it.get("timestamp", "")), it.get("_idx", 0))


def shared_keywords(a: str, b: str, min_len: int = 4, top: int = 2):
    """新旧版本内容的最长公共块 → 审计型 query 关键词（确定性、可复核）。"""
    sm = difflib.SequenceMatcher(None, a, b)
    blocks = [a[m.a:m.a + m.size] for m in sm.get_matching_blocks() if m.size >= min_len]
    blocks = [b_ for b_ in blocks if any(c.isalnum() or ord(c) > 127 for c in b_)]
    blocks.sort(key=len, reverse=True)
    # 去重叠：保留互不为子串的前 top 个
    picked = []
    for blk in blocks:
        if not any(blk in p or p in blk for p in picked):
            picked.append(blk)
        if len(picked) >= top:
            break
    return picked


def mine_groups(items, vecs):
    """同项目 cos>=MINE_COS 的项 → 连通分量 → 冲突组（含新旧排序）。"""
    n = len(items)
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -1)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pair_sims = []
    for i in range(n):
        for j in range(i + 1, n):
            if items[i]["owner_project"] == items[j]["owner_project"] and sim[i, j] >= MINE_COS:
                pair_sims.append((float(sim[i, j]), i, j))
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda k: ts_key(items[k]))  # 旧→新
        gsim = max(s for s, i, j in pair_sims if i in members and j in members)
        out.append({"members": members, "max_sim": gsim,
                    "newest": members[-1], "older": members[:-1]})
    out.sort(key=lambda g: -g["max_sim"])
    return out, len(pair_sims)


def main():
    items, vecs = load()
    for i, it in enumerate(items):
        it["_idx"] = i
    n = len(items)
    groups, n_pairs = mine_groups(items, vecs)
    print(f"[mine] 语料 {n} 条；同项目 cos>={MINE_COS} 对 {n_pairs} 个；"
          f"冲突组 {len(groups)} 组；取 top {min(MAX_QUERIES, len(groups))} 组作难例")

    queries = []
    for g in groups[:MAX_QUERIES]:
        newest, older = items[g["newest"]], items[g["older"][0]]
        kws = shared_keywords(newest["content"], older["content"])
        if not kws:
            continue
        queries.append({
            "q": f"关于{'、'.join(kws[:2])}，当前最新的结论/口径是什么？",
            "kws": kws[:2],
            "gt": [g["newest"]],
            "stale": g["older"],
            "project": newest["owner_project"],
            "max_sim": g["max_sim"],
        })
    print(f"[query] 有效难例 {len(queries)} 条（共享关键词≥1 的组）")
    for qi, q in enumerate(queries):
        print(f"  Q{qi} cos={q['max_sim']:.3f} [{q['project']}] kw={q['kws']}")

    if not queries:
        print("[abort] 无有效难例")
        return

    qvecs = DashScopeEmbedder().embed([q["q"] for q in queries])
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-9

    budgets = [3, 5, 8, 12, 20, n]
    strategies = ["base", "gate_nofresh", "gate_fresh"]
    curves = {s: {B: [] for B in budgets} for s in strategies}
    stale_contam = {s: {B: [] for B in budgets} for s in strategies}
    adjud = {s: [] for s in strategies}          # 裁决正确率（B=8 档，H4 主判据）
    probes = {s: CostProbe(s) for s in strategies}

    for qi, q in enumerate(queries):
        gt = set(q["gt"])
        stale = set(q["stale"])
        qv = qvecs[qi]

        # --- base：纯语义全池 ---
        p = probes["base"]
        p.start_timer()
        sim = vecs @ qv
        p.stop_timer()
        p.add_scoring(n)
        base_order = np.argsort(-sim)

        # --- gate：来源闸门 + 渐进披露（源提示与 exp_real_exam 同口径，诚实标注）---
        p = probes["gate_nofresh"]
        p.start_timer()
        src_mask = np.array([1 if it["owner_project"] == q["project"] else 0 for it in items])
        p.stop_timer()
        p.add_gate_lookup(1)
        hint_idx = np.where(src_mask == 1)[0]
        other_idx = np.where(src_mask == 0)[0]
        p.start_timer()
        sim_hint = vecs[hint_idx] @ qv
        p.stop_timer()
        p.add_scoring(len(hint_idx))
        p.add_gate_lookup(1)  # 非优先源粗排（每源代表，归 L0 档）
        # gate_fresh 与 gate_nofresh 共享同一筛选过程（fresh 只多一步≈0成本的组过滤），
        # 成本如实双记，避免"零成本假象"
        pf = probes["gate_fresh"]
        pf.l0_gate_lookups = p.l0_gate_lookups
        pf.l1_scored_items = p.l1_scored_items
        pf.elapsed_ms = p.elapsed_ms
        gate_order = np.concatenate([hint_idx[np.argsort(-sim_hint)], other_idx])

        # --- gate_fresh：在 gate 基础上加冲突组硬过滤（组内新鲜优先，L3 过滤）---
        allowed = set(range(n)) - stale          # 旧版本一律不放行（|S∩g|≤1 且新鲜胜出）
        fresh_order = np.array([i for i in gate_order if i in allowed])

        orders = {"base": base_order, "gate_nofresh": gate_order, "gate_fresh": fresh_order}
        for s in strategies:
            disclosed = []
            hit = set()
            oi = 0
            for B in budgets:
                while oi < min(B, len(orders[s])):
                    m = int(orders[s][oi])
                    disclosed.append(m)
                    if m in gt:
                        hit.add(m)
                    oi += 1
                curves[s][B].append(len(hit) / len(gt))
                stale_contam[s][B].append(
                    len(set(disclosed) & stale) / max(1, len(disclosed)))
            # H4 裁决正确率：B=8 时组内被披露的是不是最新版
            d8 = set(int(x) for x in orders[s][:8]) & (gt | stale)
            adjud[s].append(1.0 if (d8 and gt.issubset(d8) and not (d8 & stale)) else 0.0)

    # ---- 输出 ----
    print(f"\n=== 难例预算曲线（{len(queries)} 条冲突难例，GT=最新版）===")
    print(f"{'B':>5} | " + " | ".join(f"{s:>12}" for s in strategies) + " | 旧版混入(base/gate_fresh)")
    print("-" * 80)
    for B in budgets:
        vals = [np.nanmean(curves[s][B]) for s in strategies]
        sc = (np.nanmean(stale_contam["base"][B]), np.nanmean(stale_contam["gate_fresh"][B]))
        print(f"{B:>5} | " + " | ".join(f"{v:>12.3f}" for v in vals) + f" | {sc[0]:.3f} / {sc[1]:.3f}")

    print("\n=== H4 裁决正确率（B=8，披露到的是最新版且未混旧版）===")
    for s in strategies:
        print(f"  {s:>12}: {np.nanmean(adjud[s]):.3f}")

    print("\n=== 分层成本（累计）===")
    for s in strategies:
        d = probes[s].to_dict()
        print(f"  {s:>12}: L1打分={d['l1_scored_items']:>5}  L0闸门={d['l0_gate_lookups']:>3}"
              f"  时延={d['elapsed_ms']:.2f}ms")

    # Pareto（x=每查询打分成本, y=各预算档 C@B）
    print("\n=== Pareto 前沿 ===")
    from harness.metrics_cb import pareto_front
    for s in strategies:
        cost_q = probes[s].l1_scored_items / len(queries)
        pts = [(cost_q, float(np.nanmean(curves[s][B]))) for B in budgets]
        fr = "  ".join(f"({c:.0f},{f:.2f})" for c, f in pareto_front(pts))
        print(f"  {s:>12}: {fr}")

    # 审计落盘
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({
        "mine": {"cos_threshold": MINE_COS, "n_pairs": n_pairs, "n_groups": len(groups),
                 "n_queries": len(queries)},
        "queries": [{**q, "gt": list(gt)} for q in queries for gt in [q["gt"]]],
        "adjudication@8": {s: float(np.nanmean(adjud[s])) for s in strategies},
        "curves": {s: {str(B): float(np.nanmean(curves[s][B])) for B in budgets} for s in strategies},
        "cost": {s: probes[s].to_dict() for s in strategies},
    }, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[audit] 结果落盘 {OUT}")

    print("\n诚实边界：机制演示级；source gate 用 oracle 源提示；裁决=硬规则新鲜优先（非可学习）。")
    print("判读：base 在新旧 cos≈0.9 间接近抛硬币；gate_fresh 靠 time 裁决确定性选新版 ——")
    print("若裁决正确率与旧版混入显著改善，H4 硬规则版机制成立（论文级验证还需严谨消融）。")


if __name__ == "__main__":
    main()
