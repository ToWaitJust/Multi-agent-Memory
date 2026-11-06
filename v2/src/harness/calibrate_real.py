"""在真实语料(232条)上拟合 L1 数据标定阈值，并暴露到 manifest 供审计。

对应 D-067 铁律：退化/降级类保护阈值必须先用数据标定，且判据值要暴露到输出里供审计。
本脚本不写死任何魔法数——所有阈值都由真实语料统计分布推出。

输出：v2/data/real_corpus/calibration.json
"""
from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from infra.embedding import DashScopeEmbedder

CORPUS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "real_corpus", "corpus.jsonl")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "real_corpus", "calibration.json")


def percentile(xs, p):
    if not xs:
        return 0.0
    return float(np.percentile(xs, p))


def main():
    items = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    n = len(items)
    print(f"[calib] 载入 {n} 条记忆项")

    emb = DashScopeEmbedder()
    contents = [it["content"] for it in items]
    vecs = emb.embed(contents)  # 内部按 <=10 分批 + 落盘缓存
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    sim = vecs @ vecs.T  # [n, n] cosine

    # 1) rel_var_threshold 标定：
    #    对每个 item 取 top-10 邻居(排除自身)的相似度，算方差 = "相关性方差"代理。
    #    若方差极小 → 语义项无区分度 → 退化保护应触发。阈值取低分位，保证不 100% 退化。
    variances = []
    for i in range(n):
        row = sim[i].copy()
        row[i] = -1.0
        topk = np.sort(row)[-10:]
        variances.append(float(np.var(topk)))
    variances = np.array(variances)
    rel_var_threshold = percentile(variances.tolist(), 25)

    # 2) SEMANTIC_TOPK 标定：按语料规模取 sqrt 量级，封顶 20。
    semantic_topk = max(5, min(20, int(math.sqrt(n))))

    # 3) 跨项目可区分性校验：平均 同项目内相似度 vs 跨项目相似度。
    same, cross = [], []
    for i in range(n):
        for j in range(i + 1, n):
            s = float(sim[i, j])
            if items[i]["owner_project"] == items[j]["owner_project"]:
                same.append(s)
            else:
                cross.append(s)
    same_mean = float(np.mean(same)) if same else 0.0
    cross_mean = float(np.mean(cross)) if cross else 0.0

    manifest = {
        "corpus_size": n,
        "by_project": _count(items, "owner_project"),
        "rel_var_threshold": {
            "value": rel_var_threshold,
            "provenance": "真实语料 top10 邻居相似度方差的 25 分位；低于此值的 item 语义项无区分度→触发退化保护",
            "stats": {
                "min": float(variances.min()),
                "p10": percentile(variances.tolist(), 10),
                "p25": rel_var_threshold,
                "p50": percentile(variances.tolist(), 50),
                "max": float(variances.max()),
            },
            "degradation_rate_at_threshold": float(np.mean(variances < rel_var_threshold)),
        },
        "semantic_topk": {
            "value": semantic_topk,
            "provenance": f"sqrt(corpus_size={n})={int(math.sqrt(n))}，封顶20、下限5",
        },
        "cross_project_separability": {
            "same_project_mean_sim": same_mean,
            "cross_project_mean_sim": cross_mean,
            "gap": same_mean - cross_mean,
            "note": "gap>0 说明两项目语义可区分→多源结构成立，图/源路由有信息可用",
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[calib] rel_var_threshold = {rel_var_threshold:.6f}  (退化率 {manifest['rel_var_threshold']['degradation_rate_at_threshold']:.2%})")
    print(f"[calib] semantic_topk    = {semantic_topk}")
    print(f"[calib] 同项目均相似 {same_mean:.3f} / 跨项目均相似 {cross_mean:.3f} / gap {same_mean - cross_mean:+.3f}")
    print(f"[calib] manifest -> {OUT}")


def _count(items, key):
    d = {}
    for it in items:
        d[it[key]] = d.get(it[key], 0) + 1
    return d


if __name__ == "__main__":
    main()
