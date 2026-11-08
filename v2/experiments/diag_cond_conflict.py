# -*- coding: utf-8 -*-
"""E5-conflict 信号预检 v3：预算内取舍的交互效应检验（07 §6.2）。

预检② 打分 prompt 写明「条目之间独立」→ 测的是绝对有用性（可加主导必然）。
本预检测另一个量：**预算只够选 k=5 时的条件视角取舍**——机会成本排序才
可能随条件翻转（H5c，07 §6.1）。

协议（判据事先写死，07 §6.2）：
- 4 条件角色 × 10 考题 = 40 格；每格先按 cond_llm_scores.json 绝对分
  **中性预筛 top-20 候选池**（不偏向任何角色；局限：rank>20 的翻转被
  切掉，如实记录），LLM 站角色视角做 20 选 5 排序（每格 1 次调用）；
- 矩阵 T'[条目, (query,role)] = 6-rank（未选=0）；
- 双判据：① 双中心化交互置换 p<0.05；② 同 query 任意两角色 top-5
  平均 Jaccard < 0.8（翻转有实质操作空间）；
- 双过 → 实施四臂；任一不过 → E5-conflict 关闭，条件化转真机形态。
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import exp_real_exam
from exp_real_exam import load
from gen_queries import load_queries_ext
from infra.llm import DeepSeekLLM

exp_real_exam.QUERIES.extend(load_queries_ext())

SCORES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data",
                                      "real_exam", "cond_llm_scores.json"))
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data",
                                   "real_exam", "cond_conflict_topk.json"))
POOL = 20
K = 5
ROLES = [
    ("rescue", "紧急排障工程师：线上故障定位中，只关心能直接定位根因的参数、报错、命令"),
    ("inspect", "日常巡检员：例行健康检查，只关心结论性状态、阈值是否达标、风险清单"),
    ("onboard", "新成员上手：第一次接触项目，只关心背景脉络、模块职责、入口位置"),
    ("audit", "安全审计员：合规检查，只关心权限配置、密钥存储、敏感数据流向"),
]

SYSTEM = """你是记忆调度评测的选源员。给定一个任务视角和 20 条候选记忆，
但预算只够携带 {k} 条。请站在该任务视角，选出对完成此任务最关键的 {k} 条
并按重要性排序（第 1 条=最关键）。取舍要果断：携带一条意味着挤掉另一条。
只输出 JSON 数组：[{{"rank": 1, "id": <编号>}}, ...]，恰好 {k} 项，不要遗漏。"""


def main():
    items, vecs, _ = load()
    n = len(items)
    content_by_idx = {i: items[i]["content"] for i in range(n)}
    abs_scores = json.load(open(SCORES, encoding="utf-8"))  # sha1(q|content) -> score

    def akey(q: str, i: int) -> str:
        return hashlib.sha1(f"{q}|{content_by_idx[i]}".encode()).hexdigest()[:16]

    qs = [q["q"] for q in exp_real_exam.QUERIES]
    # 中性预筛：每 query 绝对分 top-POOL 候选池
    pools = {}
    for j, q in enumerate(qs):
        scored = [(i, abs_scores.get(akey(q, i), 0.0)) for i in range(n)]
        scored.sort(key=lambda x: -x[1])
        pools[j] = [i for i, _ in scored[:POOL]]

    # 预算内角色视角选择
    llm = DeepSeekLLM()
    sel: dict = {}  # (j, role_key) -> [id...]
    if os.path.isfile(OUT):
        sel = {(int(k.split("|")[0]), k.split("|")[1]): v
               for k, v in json.load(open(OUT, encoding="utf-8")).items()}
        print(f"[resume] 已有 {len(sel)} 格选择")
    for j, q in enumerate(qs):
        pool = pools[j]
        listing = "\n".join(f"[{i}] {content_by_idx[i][:400]}" for i in pool)
        for rkey, rdesc in ROLES:
            if (j, rkey) in sel:
                continue
            user = (f"## 任务视角\n{rdesc}\n（对应查询：{q}）\n\n"
                    f"## 候选记忆（20 条）\n{listing}\n\n请选出预算内 {K} 条。")
            ok = False
            for attempt in range(3):
                try:
                    out = llm.chat_json(
                        SYSTEM.format(k=K), user, max_tokens=300)
                    arr = out if isinstance(out, list) else out.get("selection", [])
                    ids = []
                    for it in arr:
                        try:
                            i = int(it["id"])
                        except Exception:
                            continue
                        if i in pool and i not in ids:
                            ids.append(i)
                    if len(ids) == K:
                        sel[(j, rkey)] = ids
                        ok = True
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  q{j} {rkey} attempt{attempt}: {type(e).__name__}",
                          flush=True)
                    import time
                    time.sleep(2 ** attempt)
            if not ok:
                print(f"  q{j} {rkey}: FAILED（跳过，如实记录）", flush=True)
        json.dump({f"{j}|{r}": v for (j, r), v in sel.items()},
                  open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"q{j} done ({len(sel)}/{len(qs)*len(ROLES)})", flush=True)

    # ---- 判据②：同 query 任意两角色 top-5 Jaccard ----
    jaccs = []
    for j in range(len(qs)):
        for (r1, r2) in itertools.combinations([r for r, _ in ROLES], 2):
            a, b = set(sel.get((j, r1), [])), set(sel.get((j, r2), []))
            if a and b:
                jaccs.append(len(a & b) / len(a | b))
    mean_jacc = float(np.mean(jaccs))
    print(f"\n=== 判据② Jaccard ===")
    print(f"同 query 跨角色 top-{K} 平均 Jaccard = {mean_jacc:.3f}"
          f"（判据 <0.8 → {'PASS 翻转有实质空间' if mean_jacc < 0.8 else 'FAIL 近似同选'}）")
    # 逐角色对明细（最不放心的对）
    pair_j = {}
    for r1, r2 in itertools.combinations([r for r, _ in ROLES], 2):
        vals = [len(set(sel[(j, r1)]) & set(sel[(j, r2)])) /
                len(set(sel[(j, r1)]) | set(sel[(j, r2)]))
                for j in range(len(qs))
                if (j, r1) in sel and (j, r2) in sel]
        pair_j[f"{r1}-{r2}"] = round(float(np.mean(vals)), 3)
    print("角色对:", pair_j)

    # ---- 判据①：交互检验（双中心化残差 + 同值重排）----
    M = n
    C = len(ROLES) * len(qs)
    T = np.zeros((M, C))
    col = 0
    for j in range(len(qs)):
        for rkey, _ in ROLES:
            for rank, i in enumerate(sel.get((j, rkey), []), start=1):
                T[i, col] = K + 1 - rank
            col += 1
    row_m = T.mean(axis=1, keepdims=True)
    col_m = T.mean(axis=0, keepdims=True)
    R = T - row_m - col_m + T.mean()
    ss_real = float((R ** 2).sum())
    vals = T.flatten().copy()
    rng = np.random.default_rng(42)
    ss_perm = []
    for _ in range(200):
        rng.shuffle(vals)
        Tp = vals.reshape(M, C)
        Rp = Tp - Tp.mean(axis=1, keepdims=True) - Tp.mean(axis=0, keepdims=True) + Tp.mean()
        ss_perm.append(float((Rp ** 2).sum()))
    pct = float((np.asarray(ss_perm) >= ss_real).mean())
    print(f"\n=== 判据① 交互检验 ===")
    print(f"实测 SS_int={ss_real:.1f} vs 零分布 mean={np.mean(ss_perm):.1f} "
          f"p95={np.percentile(ss_perm, 95):.1f} → 置换 p={pct:.3f}")
    print(f"\n裁决（判据事先写死 07 §6.2）："
          f"p<0.05 且 Jaccard<0.8 → 实施四臂；任一不过 → E5-conflict 关闭。")
    verdict = (pct < 0.05) and (mean_jacc < 0.8)
    print(f"E5-conflict: {'GO（双判据过）' if verdict else 'NO-GO（关闭）'}")


if __name__ == "__main__":
    main()
