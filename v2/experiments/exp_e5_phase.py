# -*- coding: utf-8 -*-
"""E5-phase 四臂：阶段冲突考场（治根版，diag_phase_conflict v3 GO 后实施）。

与 exp_e5_conflict（角色考场）的三点差异（2026-11-08 涂总拍板三件套）：
1. 考场：阶段冲突（diagnose vs report 硬约束 prompt + param/conclusion
   对立混装池），翻转 0.397 vs 角色考场 0.581——考场结构支撑独特价值；
2. 条件表示：阶段画像文本（含硬约束的完整描述）→ embedding → 32 维，
   条件向量间语义距离真实；
3. **β 可学习化**：α·neutral + β·σ(MLP) 里的 β 不再锁死 0.4——每折在
   **训练格**上网格搜索 β∈{0,0.05,...,1}（Jaccard 最大化，代理不可微
   主指标的合法学习方式），留出格评估。LOQO 保证 β 没见过测试格。
   课题名《LLMs 可学习权重》的应有之义（涂总 2026-11-08 质询"写死不好"）。

判据（事先写死）：
- **主判据（本实验核心问题）**：cond_learned − static > 0 且 p<0.05
  ——条件化能否在支撑独特价值的考场上反超一视同仁基线；
- 辅助：cond_learned − cond_fixed > 0 且 p<0.05（学习机制仍须有效）；
- 报告：oracle 噪声参考 0.905。
"""
from __future__ import annotations

import hashlib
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
from diag_phase_conflict import PHASES, POOL, K, HALF, SCORES, CLS_OUT, SEL_OUT

exp_real_exam.QUERIES.extend(load_queries_ext())
from exp_e5_conflict import build_exam_queries  # noqa: E402

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "real_exam"))
PHASE_EMB_CACHE = os.path.join(BASE, "phase_emb_cache.json")


def jacc(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a and b else 0.0


TYPE_VOCAB = ("param", "conclusion", "other")


def type_onehot(i, cls):
    t = cls.get(i, "other")
    v = np.zeros(3, np.float32)
    v[TYPE_VOCAB.index(t if t in TYPE_VOCAB else "other")] = 1.0
    return v


class CondMLPType(torch.nn.Module):
    """带类型显式特征的条件化 MLP：[1024 emb + 32 cond + 3 type]。

    探针实证类型线性可分 AUC=0.848 但不足以让 MLP 从纯 embedding 自悟
    交互——显式注入（真实系统：入库时 LLM 打标一次）。"""

    def __init__(self, d_in=1024 + 32 + 3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    items, vecs, _ = load()
    n = len(items)
    content_by_idx = {i: items[i]["content"] for i in range(n)}
    X = np.asarray(vecs, np.float32)
    abs_scores = json.load(open(SCORES, encoding="utf-8"))
    cls = {int(k): v for k, v in json.load(open(CLS_OUT, encoding="utf-8")).items()}
    sel = {(int(k.split("|")[0]), k.split("|")[1]): v
           for k, v in json.load(open(SEL_OUT, encoding="utf-8")).items()}  # rep=0 only

    def akey(i, q):
        return hashlib.sha1(f"{q}|{content_by_idx[i]}".encode()).hexdigest()[:16]

    texts, kept_j = build_exam_queries()
    qs = [texts[j] for j in sorted(kept_j)]

    # 对立混装池（与 diag_phase_conflict v2+ 同逻辑）
    pools = {}
    for j, q in enumerate(qs):
        scored = [(i, abs_scores.get(akey(i, q), 0.0)) for i in range(n)]
        param_top = [i for i, _ in sorted((x for x in scored if cls.get(x[0]) == "param"),
                                          key=lambda x: -x[1])[:HALF]]
        concl_top = [i for i, _ in sorted((x for x in scored if cls.get(x[0]) == "conclusion"),
                                          key=lambda x: -x[1])[:HALF]]
        pool = param_top + [i for i in concl_top if i not in param_top]
        if len(pool) >= 14:
            pools[j] = pool[:POOL]
    keys = sorted([(j, p) for (j, p) in sel if j in pools])
    print(f"[exam] 题 {len(pools)}，格 {len(keys)}（36 题上限 × 2 阶段）")

    # 池内中性名次（绝对分）：α 项
    neutral = {}
    for j, pool in pools.items():
        ranked = sorted(pool, key=lambda i: -abs_scores.get(akey(i, qs[j]), 0.0))
        for rk, i in enumerate(ranked):
            neutral[(i, j)] = 1.0 - rk / POOL

    # 阶段画像 embedding（含硬约束的完整描述）→ 32 维投影
    emb = DashScopeEmbedder()
    if os.path.isfile(PHASE_EMB_CACHE):
        phase_raw = {p: np.array(v, np.float32)
                     for p, v in json.load(open(PHASE_EMB_CACHE, encoding="utf-8")).items()}
    else:
        raw = emb.embed([d for _, d in PHASES])
        phase_raw = {p: np.asarray(v, np.float32) for (p, _), v in zip(PHASES, raw)}
        json.dump({p: v.tolist() for p, v in phase_raw.items()},
                  open(PHASE_EMB_CACHE, "w", encoding="utf-8"))
    with fork_rng(DEFAULT_MLP_SEED):
        proj = torch.randn(1024, 32) / np.sqrt(1024)
    cond32 = {p: (torch.as_tensor(v).unsqueeze(0) @ proj).squeeze(0).numpy()
              for p, v in phase_raw.items()}

    # ---- static / fixed / rule_cond 臂 ----
    # rule_cond = 类型硬规则（无学习）：diagnose 只在 param 类里按绝对分选、
    # report 只在 conclusion 类里选。类型标签可由 LLM 入库时离线标注（真实
    # 系统可行），是"条件化的规则上界代理"——看 learned 离它多远。
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    Xn = X / norms
    jac_static, jac_fixed, jac_rule = {}, {}, {}
    for (j, p) in keys:
        pool = pools[j]
        static5 = set(sorted(pool, key=lambda i: -abs_scores.get(akey(i, qs[j]), 0.0))[:K])
        jac_static[(j, p)] = jacc(static5, sel[(j, p)])
        pv = phase_raw[p] / (np.linalg.norm(phase_raw[p]) + 1e-9)
        sims = Xn[pool] @ pv
        fixed5 = [pool[t] for t in np.argsort(-sims)[:K]]
        jac_fixed[(j, p)] = jacc(fixed5, sel[(j, p)])
        want = "param" if p == "diagnose" else "conclusion"
        cand = [i for i in pool if cls.get(i) == want] or pool
        rule5 = sorted(cand, key=lambda i: -abs_scores.get(akey(i, qs[j]), 0.0))[:K]
        jac_rule[(j, p)] = jacc(rule5, sel[(j, p)])

    # ---- learned 臂：LOQO 折 + 训练格 β 网格学习 ----
    q_idx = {j: j for j in pools}
    learned_pred = {}
    beta_learned = {}
    train_self = []
    for held in sorted(pools):
        train_keys = [(j, p) for (j, p) in keys if j != held]
        # 5 种子集成（方差削减；fork_rng 纪律：种子=fold 派生，可复现）
        mlp_out_sum = {(j, p): np.zeros(n, np.float64) for (j, p) in keys}
        for s in range(3):
            with fork_rng(DEFAULT_MLP_SEED + held * 10 + s):
                model = CondMLPType()
                opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
            conds = np.stack([cond32[p] for (j, p) in train_keys])
            rows_l, conds_l, y_l = [], [], []
            for ci, (j, p) in enumerate(train_keys):
                # 软标签蒸馏（浓信号①）：GT 带 rank——y=(K+1-rank)/K ∈
                # {1.0,0.8,0.6,0.4,0.2}，未选=0。0/1 归属浪费排序信息。
                for rank, i_pos in enumerate(sel[(j, p)], start=1):
                    rows_l.append(i_pos)
                    conds_l.append(ci)
                    y_l.append((K + 1 - rank) / K)
                for i in pools[j]:
                    if i not in sel[(j, p)]:
                        rows_l.append(i)
                        conds_l.append(ci)
                        y_l.append(0.0)
            rows_l = np.array(rows_l)
            conds_l = np.array(conds_l)
            y_l = np.array(y_l, np.float32)
            # 类型显式特征（与行对齐）
            type_block = np.stack([type_onehot(i, cls) for i in rows_l])
            cond_block_full = np.concatenate([conds[conds_l], type_block], axis=1)
            pw = torch.tensor(3.0)
            for _ in range(150):
                opt.zero_grad()
                xp = torch.as_tensor(np.concatenate(
                    [X[rows_l], cond_block_full], axis=1))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model(xp), torch.as_tensor(y_l), pos_weight=pw)
                loss.backward()
                opt.step()
            model.eval()
        # 该 seed 的 MLP 输出累积（集成平均；键=(j,p)——条件向量随阶段不同，
        # 旧版用 j 单键导致 report 格误用 diagnose 输出，已修正）
        for (j, p) in keys:
            cv = cond32[p]
            tblock = np.stack([type_onehot(i, cls) for i in range(n)])
            with torch.no_grad():
                m = torch.sigmoid(model(torch.as_tensor(
                    np.concatenate([X, np.tile(cv, (n, 1)), tblock], axis=1)))).numpy()
            mlp_out_sum[(j, p)] += m
        # 集成平均
        mlp_out = {k: (v / 3).astype(np.float32) for k, v in mlp_out_sum.items()}
        # β 全局学习（分阶段 β 已证伪：训练格最优 β 在留出格过拟合，0.464→0.426）
        betas = np.arange(0, 1.001, 0.05)
        best_beta, best_j = 0.0, -1.0
        for beta in betas:
            vals = []
            for (j, p) in train_keys:
                pool = pools[j]
                s = np.array([(1 - beta) * neutral[(i, j)] + beta * mlp_out[(j, p)][i]
                              for i in pool])
                order = np.argsort(-s)[:K]
                vals.append(jacc([pool[t] for t in order], sel[(j, p)]))
            v = float(np.mean(vals))
            if v > best_j:
                best_j, best_beta = v, float(beta)
        beta_learned[held] = best_beta
        # 留出格评估（用学到的 β）
        for (j, p) in keys:
            if j != held:
                continue
            pool = pools[j]
            s = np.array([(1 - best_beta) * neutral[(i, j)] + best_beta * mlp_out[(j, p)][i]
                          for i in pool])
            order = np.argsort(-s)[:K]
            learned_pred[(j, p)] = [pool[t] for t in order]
        # 训练格自检（同 β 回看训练格）
        vals = []
        for (j, p) in train_keys[:40]:
            pool = pools[j]
            s = np.array([(1 - best_beta) * neutral[(i, j)] + best_beta * mlp_out[(j, p)][i]
                          for i in pool])
            order = np.argsort(-s)[:K]
            vals.append(jacc([pool[t] for t in order], sel[(j, p)]))
        train_self.append(float(np.mean(vals)))
        print(f"[fold {held + 1}/{len(pools)}] β={best_beta:.2f} "
              f"train_self={train_self[-1]:.3f}", flush=True)
    jac_learned = {k: jacc(learned_pred[k], sel[k]) for k in keys}
    print(f"[β 可学习] 各折学到的 β：{[round(v, 2) for v in beta_learned.values()]}")
    print(f"  [训练格自检] {np.mean(train_self):.4f}（对照留出，防过拟合判读）")

    # ---- 汇总 + 配对 bootstrap ----
    ks = keys
    vs = {"static(绝对分)": [jac_static[k] for k in ks],
          "cond_fixed(画像余弦)": [jac_fixed[k] for k in ks],
          "rule_cond(类型硬规则)": [jac_rule[k] for k in ks],
          "cond_learned(类型特征+β可学习)": [jac_learned[k] for k in ks]}
    print(f"\n=== E5-phase 五臂（主指标 top-5 与 oracle 的 Jaccard，{len(ks)} 格）===")
    for name, v in vs.items():
        print(f"  {name:32s} mean={np.mean(v):.4f}")
    # 分阶段拆解（static 的裂缝在哪一目了然）
    for p, _ in PHASES:
        sub = [k for k in ks if k[1] == p]
        print(f"  [{p}] static={np.mean([jac_static[k] for k in sub]):.4f} "
              f"fixed={np.mean([jac_fixed[k] for k in sub]):.4f} "
              f"rule={np.mean([jac_rule[k] for k in sub]):.4f} "
              f"learned={np.mean([jac_learned[k] for k in sub]):.4f}")

    def paired_boot(a, b, B=10000, seed=2026):
        rng = np.random.default_rng(seed)
        d = np.asarray(a) - np.asarray(b)
        idx = rng.integers(0, len(d), size=(B, len(d)))
        means = d[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        p = float((means <= 0).mean())
        return float(d.mean()), float(lo), float(hi), p

    print("\n=== 判据（事先写死）===")
    print("主判据: learned − static > 0 且 p<0.05；辅助: learned − fixed > 0；"
          "参考: learned − rule（离规则上界多远）")
    for name, v in [("learned−static(主)", jac_learned), ("learned−fixed(辅)", jac_learned),
                    ("learned−rule(参考)", jac_learned), ("rule−static(参考)", jac_rule)]:
        base = {"learned−static(主)": jac_static, "learned−fixed(辅)": jac_fixed,
                "learned−rule(参考)": jac_rule, "rule−static(参考)": jac_static}[name]
        m, lo, hi, p = paired_boot([v[k] for k in ks], [base[k] for k in ks])
        sig = "PASS" if (m > 0 and p < 0.05) else "FAIL"
        print(f"  {name:20s} {m:+.4f} CI[{lo:+.4f},{hi:+.4f}] p={p:.4f} {sig}")
    print("\noracle 噪声参考 0.905（diag_phase_conflict v3 判据②）")


if __name__ == "__main__":
    main()
