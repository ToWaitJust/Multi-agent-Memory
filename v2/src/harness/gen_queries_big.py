# -*- coding: utf-8 -*-
"""E5-conflict 扩样本流水线（涂总 2026-11-08 拍板"尽可能接近巨大项目规模"）。

目标：40 格 → 160 格（4 角色 × 40 题，扩 4 倍）。三阶段：
  queries  LLM 分 6 轮生成 30 条新综合审计考题（每轮防重叠、SEED+轮 固定）；
  scores   新题对 232 条记忆的绝对分批量打分（BATCH=16，复用
           cond_llm_scores.json 缓存，key=sha1(q|content) 天然兼容增量）；
  select   新题 4 角色 20选5（复用 cond_conflict_topk.json，旧 j0-9 不变，
           新题追加 j10-39）。

用法：python gen_queries_big.py [queries|scores|select|all]
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src", "harness")))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "experiments")))

import exp_real_exam  # noqa: E402
from exp_real_exam import load, QUERIES  # noqa: E402
from gen_queries import load_queries_ext  # noqa: E402
from infra.llm import DeepSeekLLM  # noqa: E402
from diag_cond_conflict import ROLES, POOL, K, SYSTEM  # noqa: E402

BASE = os.path.abspath(os.path.join(_HERE, "..", "..", "data", "real_exam"))
OUT_Q = os.path.join(BASE, "queries_big.json")
OUT_S = os.path.join(BASE, "cond_llm_scores.json")     # 与预检②共用缓存
OUT_T = os.path.join(BASE, "cond_conflict_topk.json")  # 与预检 v3 共用缓存

SEED = 42
ROUNDS = 6
PER_ROUND = 5
N_PER_PROJECT = 15
BATCH = 16
CUT = 600

SYSTEM_Q = """你是记忆检索评测的考官。给定两个项目的记忆语料抽样（含编号）和已有考题，
设计 5 条**新的审计型考题**（用于测试多记忆检索系统）。

要求：
1. 每条考题必须综合至少 3 条不同编号的记忆才能完整回答（多记忆综合型，
   不要出单条记忆就能答的题）；
2. 与已有考题的主题不重叠（已有考题见下方）；
3. 题式：问某个具体机制/口径/规则/方案细节，答案能被记忆内容验证；
4. 每题附 2-3 个关键词对 gt_kw（每对 2 个词，区分度高：专有名词、模块名、
   字段名，避开通用词）；
5. project 字段标 Zenith 或 ThalX（答案记忆主要所在项目）。

只输出 JSON 数组：
[{"q": "考题文本", "gt_kw": [["词1","词2"],["词3","词4"]], "project": "Zenith",
  "why": "涉及哪些编号的记忆，30字内"}]"""


def build_prompt(items, existing, seed: int) -> str:
    by_proj = {}
    for i, it in enumerate(items):
        by_proj.setdefault(it["owner_project"], []).append(i)
    rng = random.Random(seed)
    blocks = []
    for proj, idxs in sorted(by_proj.items()):
        pick = sorted(rng.sample(idxs, min(N_PER_PROJECT, len(idxs))))
        lines = [f"m{i}: {items[i]['content'][:160]}" for i in pick]
        blocks.append(f"## 项目 {proj}（抽样 {len(pick)} 条，完整语料更多）\n"
                      + "\n".join(lines))
    ex = "\n".join(f"- {q['q']}" for q in existing)
    return ("\n\n".join(blocks)
            + f"\n\n## 已有考题（主题不得重叠）\n{ex}\n\n"
            + "请设计 5 条新考题（JSON 数组）。")


def stage_queries(items, target: int = None) -> list:
    """生成新题至 target（含已生成的）；每轮把已生成考题喂回去防重叠。
    第二批（E5-phase 扩容）：target=80，round seed 续号。"""
    payload = json.load(open(OUT_Q, encoding="utf-8")) if os.path.isfile(OUT_Q) else {"queries": []}
    all_new = payload.get("queries", [])
    if target is None:
        target = ROUNDS * PER_ROUND
    if len(all_new) >= target:
        print(f"[queries] 已有 {len(all_new)} 条 ≥ 目标 {target}，跳过")
        return all_new
    llm = DeepSeekLLM()
    existing = list(QUERIES) + load_queries_ext()
    rnd = (max((q.get("round", -1) for q in all_new), default=-1)) + 1
    while len(all_new) < target:
        prompt = build_prompt(items, existing + all_new, SEED + rnd)
        out = llm.chat_json(SYSTEM_Q, prompt, max_tokens=1600)
        arr = out if isinstance(out, list) else out.get("queries", [])
        got = []
        seen_q = {q["q"] for q in all_new} | {qd["q"] for qd in existing}
        for q in arr:
            if not isinstance(q, dict) or "q" not in q or "gt_kw" not in q:
                continue
            qt = str(q["q"]).strip()
            if qt in seen_q:  # 撞车题当场剔除（首批曾漏过 4 题，教训）
                continue
            seen_q.add(qt)
            got.append({
                "q": qt,
                "gt_kw": [[str(a), str(b)] for a, b in q["gt_kw"][:3]],
                "source_hint": str(q.get("project", "Zenith")),
                "why": str(q.get("why", ""))[:60],
                "round": rnd,
            })
        all_new.extend(got[:PER_ROUND])
        rnd += 1
        json.dump({"protocol": "gen-queries-big-v1", "seed": SEED,
                   "llm_stats": llm.stats(), "queries": all_new},
                  open(OUT_Q, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[queries] round {rnd - 1}: +{len(got[:PER_ROUND])} → 共 {len(all_new)}/{target}",
              flush=True)
    return all_new


def stage_scores(items, new_queries) -> None:
    """新题绝对分批量打分（batch 16，增量缓存）。"""
    cache = json.load(open(OUT_S, encoding="utf-8")) if os.path.isfile(OUT_S) else {}
    llm = DeepSeekLLM()
    n = len(items)

    def key(q, i):
        return hashlib.sha1(f"{q}|{items[i]['content']}".encode()).hexdigest()[:16]

    for qi, qd in enumerate(new_queries):
        q = qd["q"]
        need = [i for i in range(n) if key(q, i) not in cache]
        if not need:
            print(f"[scores] big-q{qi}: 已完整", flush=True)
            continue
        for s in range(0, len(need), BATCH):
            batch = need[s:s + BATCH]
            listing = "\n\n".join(f"[{i}] {items[i]['content'][:CUT]}"
                                  for i in batch)
            for attempt in range(3):
                try:
                    out = llm.chat_json(
                        "对每条记忆打相关性分 0-10（10=任务关键证据，5=背景价值，"
                        "0=无关）。条目之间独立打分。只输出 JSON 数组："
                        '[{"id": <编号>, "score": <0-10>}, ...]。',
                        f"## 任务上下文\n{q}\n\n## 记忆条目\n{listing}\n\n请打分。",
                        max_tokens=600)
                    arr = out if isinstance(out, list) else out.get("scores", [])
                    for it in arr:
                        try:
                            i = int(it["id"])
                            sc = float(it["score"])
                        except Exception:
                            continue
                        if 0 <= sc <= 10 and i in batch:
                            cache[key(q, i)] = sc
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  big-q{qi} b{s} a{attempt}: {type(e).__name__}",
                          flush=True)
                    import time
                    time.sleep(2 ** attempt)
            json.dump(cache, open(OUT_S, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        done = sum(1 for i in range(n) if key(q, i) in cache)
        print(f"[scores] big-q{qi}: {done}/{n}", flush=True)


def stage_select(items, all_queries) -> None:
    """160 格角色选择（增量，key=j|r，j=全量 query 索引）。"""
    topk = json.load(open(OUT_T, encoding="utf-8")) if os.path.isfile(OUT_T) else {}
    sel = {(int(k.split("|")[0]), k.split("|")[1]): v for k, v in topk.items()}
    abs_scores = json.load(open(OUT_S, encoding="utf-8"))
    n = len(items)
    llm = DeepSeekLLM()
    pools = {}
    for j, qd in enumerate(all_queries):
        q = qd["q"]
        scored = [(i, abs_scores.get(hashlib.sha1(
            f"{q}|{items[i]['content']}".encode()).hexdigest()[:16], 0.0))
            for i in range(n)]
        scored.sort(key=lambda x: -x[1])
        pools[j] = [i for i, _ in scored[:POOL]]
    total = len(all_queries) * len(ROLES)
    for j, qd in enumerate(all_queries):
        pool = pools[j]
        listing = "\n".join(f"[{i}] {items[i]['content'][:400]}" for i in pool)
        for rkey, rdesc in ROLES:
            if (j, rkey) in sel:
                continue
            user = (f"## 任务视角\n{rdesc}\n（对应查询：{qd['q']}）\n\n"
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
                        sel[(j, rkey)] = ids
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  q{j} {rkey} a{attempt}: {type(e).__name__}",
                          flush=True)
                    import time
                    time.sleep(2 ** attempt)
        json.dump({f"{j}|{r}": v for (j, r), v in sel.items()},
                  open(OUT_T, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[select] q{j} done ({len(sel)}/{total})", flush=True)


def build_all_queries() -> list:
    """显式构造全量考题，防 diag_cond_conflict 模块级 extend 污染：
    import 它时 QUERIES 已被 append ext（10 条），故截前 5 条原始考题。"""
    raw = list(QUERIES)[:5]
    big = []
    if os.path.isfile(OUT_Q):
        big = json.load(open(OUT_Q, encoding="utf-8"))["queries"]
    return raw + load_queries_ext() + big


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    total = int(sys.argv[sys.argv.index("--total") + 1]) if "--total" in sys.argv else None
    items, _, _ = load()
    all_queries = build_all_queries()
    if stage in ("queries", "all"):
        new = stage_queries(items, target=total)
        all_queries = build_all_queries()
        print(f"[queries] 全量考题 {len(all_queries)} 条")
    if stage in ("scores", "all"):
        new = [qd for qd in all_queries if qd.get("round") is not None]
        stage_scores(items, new)
    if stage in ("select", "all"):
        stage_select(items, all_queries)
    print(f"[done] stage={stage}")


if __name__ == "__main__":
    main()
