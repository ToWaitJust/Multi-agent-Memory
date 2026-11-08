# -*- coding: utf-8 -*-
"""E5-conflict 四臂实验（07 §6.3，预检 v3 GO 后实施）。

考场：4 条件角色 × 10 题 = 40 格；每格从 20 条中性预筛池中选 top-5；
GT = LLM 角色视角选择（cond_conflict_topk.json，oracle）。

四臂：
- oracle     GT 自身（上限；噪声参考=repeat 稳定性 0.944）；
- static     绝对分 top-5（无角色信息——预筛排序前 5）；
- cond_fixed cos(mem_emb, role_emb) 排序（条件信息、未学习）；
- cond_learned  _ConditionedMLP([mem_emb, cond32]) 蒸馏 T'=6-rank，
  **leave-one-query-out 10 折**（每折训练 36 格预测留出 4 格，防背题）。

判据（事先写死 07 §6.3）：cond_learned − cond_fixed > 0 且 p<0.05
（40 格配对 bootstrap B=1e4）。播种纪律：初始化+训练全程
fork_rng(DEFAULT_MLP_SEED)（D-066）。
"""
from __future__ import annotations

import itertools
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import torch
import exp_real_exam
from exp_real_exam import load
from gen_queries import load_queries_ext
from infra.embedding import DashScopeEmbedder
from infra.rng import DEFAULT_MLP_SEED, fork_rng
from scheduler.scorer import _ConditionedMLP
from diag_cond_conflict import ROLES, POOL, K

exp_real_exam.QUERIES.extend(load_queries_ext())

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "real_exam"))
TOPK = os.path.join(BASE, "cond_conflict_topk.json")
SCORES = os.path.join(BASE, "cond_llm_scores.json")
ROLE_EMB_CACHE = os.path.join(BASE, "role_emb_cache.json")
BIG_Q = os.path.join(BASE, "queries_big.json")


def build_exam_queries():
    """全量考题构造 + 去重（big 内部撞车的后现题剔除，防 LOQO 泄漏）。

    j 对齐契约：diag_cond_conflict 跑时 j0-9 = QUERIES(5)+ext(5)；
    gen_queries_big 的 select 阶段 j10+k = big[k]。此处重建同序。
    返回 (allq_text[j], kept_j_set)。
    """
    raw = list(exp_real_exam.QUERIES)[:5] + load_queries_ext()
    big = json.load(open(BIG_Q, encoding="utf-8"))["queries"] if os.path.isfile(BIG_Q) else []
    texts = [qd["q"].strip() for qd in raw] + [qd["q"].strip() for qd in big]
    # big 内部去重：后现位置剔除（j0-9 是 diag 跑过的旧格，不动）
    seen = set(texts[:10])
    dup_j = set()
    for j in range(10, len(texts)):
        if texts[j] in seen:
            dup_j.add(j)
        else:
            seen.add(texts[j])
    kept = {j for j in range(len(texts)) if j < 10 or j not in dup_j}
    return texts, kept


def jacc(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a and b else 0.0


def main():
    items, vecs, _ = load()
    n = len(items)
    content_by_idx = {i: items[i]["content"] for i in range(n)}
    X = np.asarray(vecs, np.float32)

    topk_all = {(int(k.split("|")[0]), k.split("|")[1]): v
                for k, v in json.load(open(TOPK, encoding="utf-8")).items()}
    abs_scores = json.load(open(SCORES, encoding="utf-8"))
    texts, kept_j = build_exam_queries()
    qs = texts
    topk = {k: v for k, v in topk_all.items() if k[0] in kept_j}
    print(f"[exam] 全量题 {len(texts)}，去重后 {len(kept_j)} 题，"
          f"格数 {len(topk)}（旧 40 格完整保留）")

    def akey(i, q):
        return hashlib_sha(f"{q}|{content_by_idx[i]}")

    pools = {}
    for j, q in enumerate(qs):
        scored = [(i, abs_scores.get(akey(i, q), 0.0)) for i in range(n)]
        scored.sort(key=lambda x: -x[1])
        pools[j] = [i for i, _ in scored[:POOL]]

    # 条件向量：角色描述 embedding（落盘缓存）+ 播种随机投影 1024->32
    emb = DashScopeEmbedder()
    if os.path.isfile(ROLE_EMB_CACHE):
        role_raw = {r: np.array(v, np.float32)
                    for r, v in json.load(open(ROLE_EMB_CACHE, encoding="utf-8")).items()}
    else:
        raw = emb.embed([rd for _, rd in ROLES])
        role_raw = {r: np.asarray(v, np.float32) for (r, _), v in zip(ROLES, raw)}
        json.dump({r: v.tolist() for r, v in role_raw.items()},
                  open(ROLE_EMB_CACHE, "w", encoding="utf-8"))
    with fork_rng(DEFAULT_MLP_SEED):
        proj = torch.randn(1024, 32) / np.sqrt(1024)
    cond32 = {r: (torch.as_tensor(v).unsqueeze(0) @ proj).squeeze(0).numpy()
              for r, v in role_raw.items()}

    # ---- 臂 1/2：oracle 与 static ----
    jac_static, jac_oracle = [], []
    for (j, r), gt in topk.items():
        pool = pools[j]
        static5 = sorted(pool, key=lambda i: -abs_scores.get(akey(i, qs[j]), 0.0))[:K]
        jac_static.append(jacc(static5, gt))
        jac_oracle.append(jacc(gt, gt))
    # ---- 臂 3：cond_fixed（cos(mem, role) 池内排序）----
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    Xn = X / norms
    jac_fixed = []
    for (j, r), gt in topk.items():
        role_vec = role_raw[r] / (np.linalg.norm(role_raw[r]) + 1e-9)
        sims = Xn[pools[j]] @ role_vec
        order = np.argsort(-sims)[:K]
        fixed5 = [pools[j][t] for t in order]
        jac_fixed.append(jacc(fixed5, gt))

    # ---- 臂 4：cond_learned（LOQO 10 折蒸馏）----
    # target 矩阵 T[i, c]：c 为格索引
    keys = sorted(topk.keys(), key=lambda x: (x[0], x[1]))
    grid = {(j, r): c for c, (j, r) in enumerate(keys)}
    T = np.zeros((n, len(keys)), np.float32)
    for (j, r), ids in topk.items():
        for rank, i in enumerate(ids, start=1):
            T[i, grid[(j, r)]] = K + 1 - rank
    q_idx = np.array([j for j, _ in keys])

    def cond_vec(r):
        return cond32[r]

    learned_pred = {}
    mlp_out = {}   # (j,r) -> σ(MLP) 全量输出（β 扫描复用，零重训）
    train_self = []
    # 池内中性名次（绝对分 0..19 → [0,1]，1=最好）：混合臂的 α 项
    neutral = {}
    for j in range(len(qs)):
        ranked = sorted(pools[j], key=lambda i: -abs_scores.get(akey(i, qs[j]), 0.0))
        for rk, i in enumerate(ranked):
            neutral[(i, j)] = 1.0 - rk / POOL
    held_qs = sorted(set(j for j, _ in keys))
    for held in held_qs:
        train_cols = [c for c in range(len(keys)) if q_idx[c] != held]
        with fork_rng(DEFAULT_MLP_SEED):
            model = _ConditionedMLP()
            opt = torch.optim.Adam(model.parameters(), lr=1e-3,
                                   weight_decay=1e-3)
            # 二次修正（过拟合 + MLP 硬啃绝对质量）：MLP 只学**角色偏移**——
            # target=该格 oracle top-5 的二元归属（BCE, pos_weight=3），
            # 推理走混合臂 score = 0.6·中性名次 + 0.4·σ(MLP)（v2 既有
            # α·prior+β·MLP 架构），绝对质量由 α 项承担。
            conds = np.stack([cond_vec(keys[c][1]) for c in train_cols])
            rows_l, conds_l, y_l = [], [], []
            for ci, c in enumerate(train_cols):
                j, r = keys[c]
                pos = set(topk[(j, r)])
                for i in pools[j]:
                    rows_l.append(i)
                    conds_l.append(ci)
                    y_l.append(1.0 if i in pos else 0.0)
            rows_l = np.array(rows_l)
            conds_l = np.array(conds_l)
            y_l = np.array(y_l, np.float32)
            conds_t = torch.as_tensor(conds)
            pw = torch.tensor(3.0)
            for _ in range(200):
                opt.zero_grad()
                xp = torch.as_tensor(np.concatenate(
                    [X[rows_l], conds[conds_l]], axis=1))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model(xp), torch.as_tensor(y_l), pos_weight=pw)
                loss.backward()
                opt.step()
            model.eval()

            def hybrid_score(j, r):
                cv = cond_vec(r)
                with torch.no_grad():
                    mlp = torch.sigmoid(model(torch.as_tensor(
                        np.concatenate([X, np.tile(cv, (n, 1))], axis=1)))).numpy()
                mlp_out[(j, r)] = mlp
                return np.array([0.6 * neutral[(i, j)] + 0.4 * mlp[i]
                                 for i in pools[j]])

            for (j, r) in keys:
                if j != held:
                    continue
                s = hybrid_score(j, r)
                pool = pools[j]
                order = np.argsort(-s)[:K]
                learned_pred[(j, r)] = [pool[t] for t in order]
                tr_cols_same_role = [c for c in train_cols if keys[c][1] == r]
                if tr_cols_same_role:
                    c0 = tr_cols_same_role[0]
                    j0, r0 = keys[c0]
                    s0 = hybrid_score(j0, r0)
                    pool0 = pools[j0]
                    order0 = np.argsort(-s0)[:K]
                    train_self.append(jacc([pool0[t] for t in order0],
                                           topk[(j0, r0)]))
    jac_learned = [jacc(learned_pred[k], topk[k]) for k in keys]
    print(f"  [训练格自检] 同角色训练格 Jaccard mean={np.mean(train_self):.4f}"
          f"（低=没学会；高但留出低=过拟合）")

    # ---- 分析性实验（非主判据）：β 权重扫描 ----
    # 问题：角色偏移信号本身净贡献是正还是负？score=(1-β)·neutral+β·σ(MLP)。
    # β=0 退化为 static；曲线若在某 β>0 超过 β=0 → 偏移有正贡献。
    # 复用训练循环缓存的 mlp_out，零重训。
    print("\n[β 扫描·分析性] score=(1-β)·中性名次 + β·σ(MLP)：")
    for beta in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0):
        jac_b = []
        for (j, r) in keys:
            mlp = mlp_out[(j, r)]
            s = np.array([(1 - beta) * neutral[(i, j)] + beta * mlp[i]
                          for i in pools[j]])
            order = np.argsort(-s)[:K]
            jac_b.append(jacc([pools[j][t] for t in order], topk[(j, r)]))
        print(f"  β={beta:.1f}  Jaccard={np.mean(jac_b):.4f}")

    # ---- 汇总 + 配对 bootstrap ----
    print("=== E5-conflict 四臂（主指标：top-5 与 oracle 的 Jaccard，40 格）===")
    for name, v in [("static(绝对分)", jac_static), ("cond_fixed(角色余弦)", jac_fixed),
                    ("cond_learned(MLP蒸馏)", jac_learned)]:
        print(f"  {name:26s} mean={np.mean(v):.4f}")

    def paired_boot(a, b, B=10000, seed=2026):
        rng = np.random.default_rng(seed)
        d = np.asarray(a) - np.asarray(b)
        idx = rng.integers(0, len(d), size=(B, len(d)))
        means = d[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        p = float((means <= 0).mean())
        return float(d.mean()), float(lo), float(hi), p

    print("\n=== 判据（事先写死 07 §6.3）：cond_learned − cond_fixed > 0 且 p<0.05 ===")
    for name, v in [("learned−static", jac_learned), ("learned−fixed", jac_learned),
                    ("fixed−static", jac_fixed)]:
        base = {"learned−static": jac_static, "learned−fixed": jac_fixed,
                "fixed−static": jac_static}[name]
        m, lo, hi, p = paired_boot(v, base)
        sig = "PASS" if (m > 0 and p < 0.05) else "FAIL"
        print(f"  {name:16s} +{m:.4f} CI[{lo:+.4f},{hi:+.4f}] p={p:.4f} {sig}")
    print(f"\noracle 噪声参考：repeat 稳定性 Jaccard=0.944（diag_cond_conflict_noise）")
    print("oracle 自身 Jaccard=1.0（定义）；四臂上限解读以 0.944 为实际天花板。")


def hashlib_sha(s: str) -> str:
    import hashlib
    return hashlib.sha1(s.encode()).hexdigest()[:16]


if __name__ == "__main__":
    main()
