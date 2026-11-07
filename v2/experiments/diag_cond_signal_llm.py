"""E5 信号预检②：LLM 先验打分矩阵的交互效应检验（07 设计修订 §4.1 前提①）。

diag_cond_signal 已证余弦代理信号死（target 可加结构解释一切）。本诊断换
真实 LLM 先验（DeepSeek 对 (记忆, 条件) 打分）——LLM 判断可能携带真交互
（"这类任务里这条更有用"）。**交互显著才实施 E5 四臂**，仍死则转真机在线
形态（07 §4.1 设计修订）。

成本控制：每条件 24 批 × 8 条记忆（batch prompt，JSON 数组输出），
10 条件 = 240 次调用；sha1(条件,记忆) 键落盘缓存，断点续跑。
检验协议与 diag_cond_signal 相同：双中心化残差 + 同值随机重排零分布。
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
import exp_real_exam
from exp_real_exam import load
from gen_queries import load_queries_ext
from infra.llm import DeepSeekLLM

exp_real_exam.QUERIES.extend(load_queries_ext())

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data",
                                   "real_exam", "cond_llm_scores.json"))
BATCH = 8

SYSTEM = """你是记忆调度评测的打分员。给定一个任务上下文（查询）和一批项目记忆条目，
对每条记忆打「相关性分」：0-10 整数，表示该记忆对完成此任务的有用程度。
10=直接回答所需的关键证据；5=有背景价值；0=完全无关。
只依据记忆内容与任务的相关性打分，条目之间独立。
只输出 JSON 数组：[{"id": <编号>, "score": <0-10>}, ...]，覆盖全部条目，不要遗漏。"""


def main():
    items, vecs, _ = load()
    emb = exp_real_exam.DashScopeEmbedder()
    qs = [q["q"] for q in exp_real_exam.QUERIES]
    cache: dict = {}
    if os.path.isfile(OUT):
        cache = json.load(open(OUT, encoding="utf-8"))
        print(f"[resume] 已有 {len(cache)} 条打分缓存")
    llm = DeepSeekLLM()
    M = len(items)
    Q = len(qs)
    T = np.full((M, Q), np.nan)
    # 回填缓存
    for j, q in enumerate(qs):
        for i in range(M):
            v = cache.get(f"{hashlib.sha1(f'{q}|{items[i]['content']}'.encode()).hexdigest()[:16]}")
            if v is not None:
                T[i, j] = v

    for j, q in enumerate(qs):
        need = [i for i in range(M) if np.isnan(T[i, j])]
        if not need:
            continue
        for s in range(0, len(need), BATCH):
            batch = need[s:s + BATCH]
            listing = "\n\n".join(
                f"[{i}] {items[i]['content'][:600]}" for i in batch)
            rec = None
            for attempt in range(3):
                try:
                    out = llm.chat_json(SYSTEM, f"## 任务上下文\n{q}\n\n## 记忆条目\n{listing}\n\n请打分。",
                                        max_tokens=400)
                    arr = out if isinstance(out, list) else out.get("scores", [])
                    for it in arr:
                        try:
                            i = int(it["id"])
                            sc = float(it["score"])
                        except Exception:
                            continue
                        if 0 <= sc <= 10 and i in batch:
                            T[i, j] = sc
                            cache[f"{hashlib.sha1(f'{q}|{items[i]['content']}'.encode()).hexdigest()[:16]}"] = sc
                    break
                except Exception as e:
                    print(f"  q{j} batch{s} attempt{attempt}: {type(e).__name__}", flush=True)
                    import time
                    time.sleep(2 ** attempt)
            # 每批落盘
            json.dump(cache, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        done_j = int((~np.isnan(T[:, j])).sum())
        print(f"q{j}: {done_j}/{M} 打分完成", flush=True)

    # 缺失兜底：中位数填充（如实记录）
    n_missing = int(np.isnan(T).sum())
    if n_missing:
        print(f"[warn] {n_missing} 格缺失，中位数填充（如实记录）")
        col_med = np.nanmedian(T, axis=0)
        idx = np.where(np.isnan(T))
        T[idx] = col_med[idx[1]]

    # ---- 交互检验（同 diag_cond_signal 协议）----
    row_m = T.mean(axis=1, keepdims=True)
    col_m = T.mean(axis=0, keepdims=True)
    grand = T.mean()
    R = T - row_m - col_m + grand
    ss_int_real = float((R ** 2).sum())
    vals = T.flatten().copy()
    rng = np.random.default_rng(42)
    ss_int_perm = []
    for _ in range(200):
        rng.shuffle(vals)
        Tp = vals.reshape(M, Q)
        Rp = Tp - Tp.mean(axis=1, keepdims=True) - Tp.mean(axis=0, keepdims=True) + Tp.mean()
        ss_int_perm.append(float((Rp ** 2).sum()))
    pct = float((np.asarray(ss_int_perm) >= ss_int_real).mean())
    print(f"\n=== LLM 打分矩阵交互检验 ===")
    print(f"实测 SS_int={ss_int_real:.1f} vs 随机零分布 mean={np.mean(ss_int_perm):.1f} "
          f"p95={np.percentile(ss_int_perm, 95):.1f} → 置换 p={pct:.3f}")
    print(f"交互残差 std={R.std():.3f} vs 打分 std={T.std():.3f} "
          f"(比值 {R.std()/max(T.std(),1e-9):.2f})")
    print(f"\n判读：p<0.05 → LLM 先验携带真交互，E5 换信号源实施四臂；"
          f"否则转真机在线形态（07 §4.1）。")


if __name__ == "__main__":
    main()
