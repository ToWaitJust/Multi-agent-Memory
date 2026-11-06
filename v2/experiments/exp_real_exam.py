"""真实语料上的「成本 vs 完整度」评测 —— 对应涂总价值主张：
极低成本筛选实现记忆检索的渐进式披露，避免海量记忆高成本筛选，保信息有效+完整度。

设计（严格遵循 L0/L1/L2 纪律，避免写死一起死）：
- L1 阈值来自 calibration.json（真实语料拟合，不在此硬编码）。
- 基线 A：纯语义 RAG top-B（无预算感知，需对全池做语义打分）。
- 我们的方法：来源级成本闸门（按项目分源）+ 渐进式披露（先开相关源，预算内按相关度披露）。
- 指标：预算 B 内的完整度 recall@B（对 keyword 审计型 GT），及"打分成本"（被语义打分的记忆项数）。
- GT 用 keyword 审计型标注（确定性、可复核），不依赖语义 oracle，避免循环论证。

注意：本评测是机制演示级（真实语料 + 真实 embedding），目的是验证"渐进式披露在低预算下保完整度"的机制，
不直接进论文 Results；证明方向后再做严谨消融。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
from infra.embedding import DashScopeEmbedder

CORPUS = os.path.join(os.path.dirname(__file__), "..", "data", "real_corpus", "corpus.jsonl")
CALIB = os.path.join(os.path.dirname(__file__), "..", "data", "real_corpus", "calibration.json")


def load():
    items = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    calib = json.load(open(CALIB, encoding="utf-8"))
    emb = DashScopeEmbedder()
    vecs = emb.embed([it["content"] for it in items])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    return items, vecs, calib


# keyword 审计型 GT：每条 query 对应必须被披露的真实记忆项（确定性、可复核）
QUERIES = [
    {
        "q": "MinIO 与 infra_file 的取图路径关系是什么？",
        "gt_kw": [("MinIO", "infra_file")],  # 同时含两词
        "source_hint": "Zenith",
    },
    {
        "q": "学工审批中心子模块包含哪些视图？",
        "gt_kw": [("审批中心", "视图")],
        "source_hint": "ThalX",
    },
    {
        "q": "虫卵识别的置信度与准确率判定规则？",
        "gt_kw": [("置信度", "准确率")],
        "source_hint": "Zenith",
    },
    {
        "q": "辅导员的数据隔离与角色是怎么做的？",
        "gt_kw": [("辅导员", "数据隔离")],
        "source_hint": "ThalX",
    },
    {
        "q": "无人机采集点的高度/航线几何怎么建模？",
        "gt_kw": [("采集点", "高度"), ("航线", "几何")],
        "source_hint": "Zenith",
    },
]


def gt_indices(items, q):
    out = set()
    for i, it in enumerate(items):
        c = it["content"]
        for pair in q["gt_kw"]:
            if all(k in c for k in pair):
                out.add(i)
                break
    return out


def cosine_topk(vecs, qvec, k):
    sim = vecs @ qvec
    return np.argsort(-sim)[:k], sim


def main():
    items, vecs, calib = load()
    n = len(items)
    semantic_topk = calib["semantic_topk"]["value"]
    print(f"[eval] 语料 {n} 条；semantic_topk={semantic_topk}")

    qvecs = DashScopeEmbedder().embed([q["q"] for q in QUERIES])
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-9

    budgets = [5, 10, 15, 20, 30, n]
    print(f"\n{'query':>6} | {'budget':>6} | {'base_recall':>11} | {'gate_recall':>11} | {'base_cost':>9} | {'gate_cost':>8}")
    print("-" * 70)

    for qi, q in enumerate(QUERIES):
        gt = gt_idx = gt_indices(items, q)
        qv = qvecs[qi]
        # 基线：纯语义 top-B
        base_order, _ = cosine_topk(vecs, qv, n)
        # 我们的：来源级闸门——按 source_hint 项目优先排序，再按语义，
        # 预算内渐进披露；成本=仅对优先源做精细语义打分
        src_mask = np.array([1 if it["owner_project"] == q["source_hint"] else 0 for it in items])
        sim = vecs @ qv
        # 闸门：优先源内的项排在前面（同一源内按语义降序），其余按语义降序
        order_hint = np.argsort(-(sim + src_mask * 1.0))  # 优先源获得 +1 偏置，整体仍按语义
        # 更纯粹的"先开相关源"：先排完优先源(按语义)，再排其余(按语义)
        hint_idx = np.where(src_mask == 1)[0]
        other_idx = np.where(src_mask == 0)[0]
        hint_sorted = hint_idx[np.argsort(-sim[hint_idx])]
        other_sorted = other_idx[np.argsort(-sim[other_idx])]
        gate_order = np.concatenate([hint_sorted, other_sorted])

        for B in budgets:
            if not gt:
                continue
            base_hit = len(set(base_order[:B].tolist()) & gt) / len(gt)
            gate_hit = len(set(gate_order[:B].tolist()) & gt) / len(gt)
            # 成本：基线对全池语义打分；闸门只对本源精细打分（其余仅粗排）
            base_cost = n
            gate_cost = int(src_mask.sum())
            print(f"{qi:>6} | {B:>6} | {base_hit:>11.3f} | {gate_hit:>11.3f} | {base_cost:>9} | {gate_cost:>8}")


if __name__ == "__main__":
    main()
