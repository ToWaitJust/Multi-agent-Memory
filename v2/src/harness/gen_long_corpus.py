"""长语料合成 corpus-long-v1（2026-11-07 涂总拍板：真实语料残缺，必须合成）。

动机：E7-v2 渐进披露线在原语料关闭——条目中位 726 字符 vs 预算 1500-4000
tok（≈3000-8000 字符）能装 11 条，「条目长 >> 预算/|GT|」的价值前提不成立。
实测 124/232 条以非句末标点收尾（会议摘录式碎片）——这是**语料缺陷**，
不是机制缺陷。本脚本把考场修到机制前提成立的地方。

诚实纪律（核心约束，零幻觉设计）：
- **拼接式合成**：簇内原句一字不动、按时间排序、小节标题用原 section 字段。
  不做 LLM 改写/扩写——合成的只有**形态**（碎片 → 长文档），没有**事实**。
- 事实溯源：每篇文档保留 source_ids（原条目 idx），GT 可精确映射；
  关键 token（commit/数字/URL）100% 来自原文，不存在幻觉通道。

聚类：greedy embedding 聚类（无 sklearn 依赖）——长条目先定簇心，
余下按 cos≥SIM_TH 且簇字符预算 ≤MAX_CHARS 分配，否则新开簇。

产出：
- data/real_corpus/corpus_long.jsonl   （schema 兼容 to_memory_items）
- data/real_corpus/corpus_long_meta.json（doc→source_ids、orig→doc、GT 文档级映射）
"""
from __future__ import annotations

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "experiments")))

import numpy as np
from infra.embedding import DashScopeEmbedder  # noqa: E402
from exp_real_exam import QUERIES  # noqa: E402
from gt_necessity import load_necessity_gt  # noqa: E402
from gt_necessity_ext import load_necessity_ext  # noqa: E402

CORPUS = os.path.abspath(os.path.join(_HERE, "..", "..", "data", "real_corpus", "corpus.jsonl"))
OUT_J = os.path.abspath(os.path.join(_HERE, "..", "..", "data", "real_corpus", "corpus_long.jsonl"))
OUT_M = os.path.abspath(os.path.join(_HERE, "..", "..", "data", "real_corpus", "corpus_long_meta.json"))

SIM_TH = 0.55       # 簇内相似度下限
MAX_CHARS = 9000    # 单篇文档字符预算（≈4500 tok，全文装不下两张成对文档）
MIN_CHARS = 2500    # 低于此的孤立簇与最相近邻簇合并


def greedy_cluster(vecs: np.ndarray, lens: list[int]) -> list[list[int]]:
    """长条目先定簇心；余下条目分到 (cos≥SIM_TH 且字符预算未满) 的最相似簇。"""
    n = len(lens)
    order = sorted(range(n), key=lambda i: -lens[i])
    clusters: list[dict] = []   # {"members": [...], "chars": int, "centroid": vec}
    assign = [-1] * n
    for i in order:
        best, best_sim = -1, SIM_TH
        for ci, cl in enumerate(clusters):
            if cl["chars"] + lens[i] > MAX_CHARS:
                continue
            sim = float(vecs[i] @ cl["centroid"])
            if sim > best_sim:
                best, best_sim = ci, sim
        if best < 0:
            clusters.append({"members": [i], "chars": lens[i],
                             "centroid": vecs[i].copy()})
            assign[i] = len(clusters) - 1
        else:
            cl = clusters[best]
            cl["members"].append(i)
            cl["chars"] += lens[i]
            # 增量更新簇心（平均）
            cl["centroid"] = (cl["centroid"] * (len(cl["members"]) - 1)
                              + vecs[i]) / len(cl["members"])
            assign[i] = best
    # 小簇合并：与最高相似邻簇（簇心 cos）合并，合并后超预算则放弃
    changed = True
    while changed:
        changed = False
        small = [ci for ci, cl in enumerate(clusters) if cl["chars"] < MIN_CHARS]
        for ci in small:
            if ci >= len(clusters) or clusters[ci]["chars"] >= MIN_CHARS:
                continue
            sims = [(float(clusters[ci]["centroid"] @ cj["centroid"]), cj_i)
                    for cj_i, cj in enumerate(clusters) if cj_i != ci]
            sims.sort(reverse=True)
            for sim, cj in sims:
                if (clusters[ci]["chars"] + clusters[cj]["chars"] <= MAX_CHARS
                        and sim >= SIM_TH - 0.10):
                    clusters[cj]["members"] += clusters[ci]["members"]
                    clusters[cj]["chars"] += clusters[ci]["chars"]
                    clusters[cj]["centroid"] = (
                        clusters[cj]["centroid"] * len(clusters[cj]["members"])
                        if False else clusters[cj]["centroid"])  # 合并簇心不再更新（仅合并用）
                    clusters.pop(ci)
                    changed = True
                    break
            if changed:
                break
    # 重新产出 assign
    assign = [-1] * n
    for ci, cl in enumerate(clusters):
        for i in cl["members"]:
            assign[i] = ci
    return clusters, assign


def main():
    items = [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()]
    lens = [len(it["content"]) for it in items]
    emb = DashScopeEmbedder()
    vecs = emb.embed([it["content"] for it in items])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    print(f"[cluster] {len(items)} 条真实条目，greedy 聚类 (sim≥{SIM_TH}, "
          f"cap {MAX_CHARS} 字)")
    clusters, assign = greedy_cluster(vecs, lens)
    sizes = sorted((cl["chars"] for cl in clusters), reverse=True)
    print(f"[cluster] {len(clusters)} 篇文档，字符 min/median/max = "
          f"{sizes[-1]}/{int(np.median(sizes))}/{sizes[0]}")

    docs = []
    for ci, cl in enumerate(sorted(clusters, key=lambda c: min(c["members"]))):
        members = sorted(cl["members"])
        members.sort(key=lambda i: (str(items[i].get("timestamp", "")), i))
        parts = [f"# {items[members[0]]['owner_project']} 项目记忆归档"]
        for i in members:
            sec = (items[i].get("section") or "").strip() or f"记录 {i}"
            parts.append(f"## {sec}\n{items[i]['content'].strip()}")
        content = "\n\n".join(parts)
        ts = min(str(items[i].get("timestamp", "")) for i in members)
        proj = items[members[0]]["owner_project"]
        docs.append({
            "doc_id": f"d{ci}",
            "owner_project": proj,
            "owner_module": "long_doc",
            "timestamp": ts,
            "source_file": "corpus_long_v1",
            "section": f"doc{ci}",
            "content": content,
            "source_ids": members,
        })

    # 完整性校验：原句必须逐字在文档中（零幻觉断言）
    n_bad = 0
    for d in docs:
        for i in d["source_ids"]:
            if items[i]["content"].strip() not in d["content"]:
                n_bad += 1
                print(f"  [FAIL] {d['doc_id']} 缺原句 m{i}")
    assert n_bad == 0, "拼接完整性校验失败——禁止落盘"
    print(f"[verify] 拼接完整性：{sum(len(d['source_ids']) for d in docs)} 条原句全部逐字保留")

    os.makedirs(os.path.dirname(OUT_J), exist_ok=True)
    with open(OUT_J, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # GT 文档级映射：query -> {doc_idx: 必要条目数}
    nec = {**load_necessity_gt()}
    for qi_s, vs in load_necessity_ext().items():
        nec[str(qi_s)] = vs
    orig2doc = {}
    for di, d in enumerate(docs):
        for i in d["source_ids"]:
            orig2doc[i] = di
    gt_docs = {}
    for qi_s, entries in nec.items():
        per = {}
        for k, v in entries.items():
            if v.get("verdict") != "necessary":
                continue
            di = orig2doc.get(int(k))
            if di is None:
                print(f"  [WARN] q{qi_s} m{k} 未映射到文档")
                continue
            per.setdefault(str(di), []).append(int(k))
        gt_docs[qi_s] = per
    meta = {
        "protocol": "corpus-long-v1",
        "sim_th": SIM_TH, "max_chars": MAX_CHARS,
        "n_docs": len(docs),
        "char_stats": {"min": sizes[-1], "median": int(np.median(sizes)),
                       "max": sizes[0]},
        "orig2doc": {str(k): v for k, v in orig2doc.items()},
        "gt_docs": gt_docs,
    }
    json.dump(meta, open(OUT_M, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_q = sum(1 for per in gt_docs.values() if per)
    print(f"[ok] {OUT_J}（{len(docs)} 篇）+ {OUT_M}")
    print(f"[gt] {n_q} 个 query 的必要证据映射到文档级；分布：")
    for qi_s in sorted(gt_docs, key=lambda x: int(x)):
        per = gt_docs[qi_s]
        if per:
            print(f"  q{qi_s}: {len(per)} 篇文档 / "
                  f"{sum(len(v) for v in per.values())} 条必要条目")


if __name__ == "__main__":
    main()
