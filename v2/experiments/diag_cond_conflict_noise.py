# -*- coding: utf-8 -*-
"""E5-conflict 预检 v3 判据① 修正：采样噪声基线（2026-11-08）。

diag_cond_conflict 首跑裁决矛盾：判据② PASS（跨角色 Jaccard 0.581）
但判据① FAIL（稀疏 top-k 矩阵上双中心化协议不适配——零分布不保持
池约束，把非零值撒到 212 个池外格子，功效错配；与预检① 对照设计
错误同类）。按方法论第 1 条先定罪考尺：判据① 判读无效，换直接对着
「噪声假象」的对照。

新判据①（重写死，本文件头即存档）：
  cross-role Jaccard（diag_cond_conflict 实测 0.581）须显著低于
  within-role 重复询问 Jaccard（本脚本实测）：
  GO 条件 = cross_mean < within_mean - 0.1（角色差异超出采样噪声
  0.1 以上才有调度可利用空间）。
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
from diag_cond_conflict import ROLES, POOL, K, SYSTEM  # noqa: F401


def _akey(content: str, q: str) -> str:
    return hashlib.sha1(f"{q}|{content}".encode()).hexdigest()[:16]

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data",
                                   "real_exam", "cond_conflict_repeat.json"))
CROSS_JACCARD = 0.581  # diag_cond_conflict 首跑实测（判据②）


def jacc(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a and b else 0.0


def main():
    items, _, _ = load()
    content_by_idx = {i: items[i]["content"] for i in range(len(items))}
    abs_scores = json.load(open(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "data", "real_exam",
        "cond_llm_scores.json")), encoding="utf-8"))
    qs = [q["q"] for q in exp_real_exam.QUERIES]
    pools = {}
    for j, q in enumerate(qs):
        scored = [(i, abs_scores.get(_akey(content_by_idx[i], q), 0.0))
                  for i in range(len(items))]
        scored.sort(key=lambda x: -x[1])
        pools[j] = [i for i, _ in scored[:POOL]]

    sel = {(int(k.split("|")[0]), k.split("|")[1]): v
           for k, v in json.load(open(os.path.abspath(os.path.join(
               os.path.dirname(__file__), "..", "data", "real_exam",
               "cond_conflict_topk.json")), encoding="utf-8")).items()}

    # 同 (query,role) 重复询问一次（独立采样）
    llm = DeepSeekLLM()
    rep: dict = {}
    if os.path.isfile(OUT):
        rep = {(int(k.split("|")[0]), k.split("|")[1]): v
               for k, v in json.load(open(OUT, encoding="utf-8")).items()}
        print(f"[resume] 已有 {len(rep)} 格重复选择")
    for j, q in enumerate(qs):
        pool = pools[j]
        listing = "\n".join(f"[{i}] {content_by_idx[i][:400]}" for i in pool)
        for rkey, rdesc in ROLES:
            if (j, rkey) in rep:
                continue
            user = (f"## 任务视角\n{rdesc}\n（对应查询：{q}）\n\n"
                    f"## 候选记忆（20 条）\n{listing}\n\n请选出预算内 {K} 条。")
            for attempt in range(3):
                try:
                    out = llm.chat_json(SYSTEM.format(k=K), user, max_tokens=300)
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
                        rep[(j, rkey)] = ids
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  q{j} {rkey} attempt{attempt}: {type(e).__name__}",
                          flush=True)
                    import time
                    time.sleep(2 ** attempt)
        json.dump({f"{j}|{r}": v for (j, r), v in rep.items()},
                  open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"q{j} done ({len(rep)}/40)", flush=True)

    within = [jacc(sel[(j, r)], rep[(j, r)])
              for (j, r) in sel if (j, r) in rep]
    m_within = float(np.mean(within))
    print(f"\n=== 修正判据①：噪声基线 ===")
    print(f"within-role（同角色重复询问）Jaccard = {m_within:.3f}  n={len(within)}")
    print(f"cross-role（跨角色，首跑实测）  Jaccard = {CROSS_JACCARD:.3f}")
    print(f"差值 = {m_within - CROSS_JACCARD:.3f}（判据：>0.1 → GO）")
    go = m_within - CROSS_JACCARD > 0.1
    print(f"\nE5-conflict 裁决（修正判据，本文件头存档）："
          f"{'GO — 角色差异显著超出采样噪声，实施四臂' if go else 'NO-GO — 角色差异≈采样噪声，条件化离线线关闭'}")


if __name__ == "__main__":
    main()
