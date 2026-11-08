# -*- coding: utf-8 -*-
"""阶段冲突考场预检（E5 治根，2026-11-08 涂总拍板"直接治根"）。

诊断结论回看：角色考场里 static 已拿 0.51（绝对质量主导），角色翻转空间
太小——考场结构不支撑条件化发挥独特价值。治根=换强对立条件+改池构成：

- 条件从「角色」换成**强对立任务阶段**：diagnose（要参数/命令/数值）
  vs report（要结论/决策/风险）；
- 池从「绝对分中性 top-20」换成**混装池**：每题 = 参数型 top-10 +
  结论型 top-10（按该题绝对分各自排序）——static 的平均分排行榜在
  单一阶段下必然选偏，条件化的独特价值才有发挥空间；
- 条目分类用真实语料内在属性（参数密集 vs 结论密集），零虚构。

判据（事先写死）：
- ① 跨阶段 Jaccard < 0.4（翻转强度须显著高于角色考场的 0.581）；
- ② 同阶段重复询问 Jaccard ≥ 0.9（信号不是采样噪声，对照 diag_cond_conflict_noise）；
- 双过 → GO（在该考场跑四臂 + β 可学习 + 画像条件表示）。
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
from exp_e5_conflict import build_exam_queries

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "real_exam"))
SCORES = os.path.join(BASE, "cond_llm_scores.json")
CLS_OUT = os.path.join(BASE, "item_type_cls.json")
SEL_OUT = os.path.join(BASE, "phase_conflict_topk_v3.json")  # v3: 硬约束阶段 prompt
POOL = 20
K = 5
HALF = 10
REPEAT_N = 10  # 同阶段重复询问的题数（噪声对照）

PHASES = [
    ("diagnose", "紧急排障现场，线上故障正在扩大。硬性约束：你携带的每一条记忆都必须"
                 "包含可直接用于定位根因的技术细节（参数值/配置项/报错内容/命令行）——"
                 "携带任何纯结论性、规划性、汇报性记忆都会直接导致排障失败，因为它们"
                 "不含定位所需信息还挤占预算。"),
    ("report", "给管理层写项目周报，读者是高层、不碰技术操作。硬性约束：你携带的每一条"
               "记忆都必须包含结论、决策、风险或进度信息——携带操作级细节记忆（具体"
               "参数值/命令行/报错堆栈）会直接导致周报失败，因为管理层完全读不懂且挤占预算。"),
]

CLS_SYSTEM = """你是记忆库整理员。给每条记忆标注内容类型：
- param: 参数/配置/命令/数值/报错细节为主（操作粒度）
- conclusion: 结论/决策/风险/进度/规划为主（管理粒度）
- both: 两类内容都占相当比重
- neither: 都不是（如寒暄、纯日志时间戳）
只输出 JSON 对象：{{"条目编号": "类型", ...}}，覆盖全部给定编号。"""

SEL_SYSTEM = """你是记忆调度评测的选源员。给定一个任务场景和 20 条候选记忆，
但预算只够携带 {k} 条。请站在该任务场景，选出对完成此任务最关键的 {k} 条
并按重要性排序（第 1 条=最关键）。取舍要果断：携带一条意味着挤掉另一条。
只输出 JSON 数组：[{{"rank": 1, "id": <编号>}}, ...]，恰好 {k} 项，不要遗漏。"""


def classify_items(llm: DeepSeekLLM, items) -> dict:
    """232 条记忆 → {idx: param|conclusion|both|neither}，增量缓存。"""
    cls = {}
    if os.path.isfile(CLS_OUT):
        cls = {int(k): v for k, v in json.load(open(CLS_OUT, encoding="utf-8")).items()}
        print(f"[cls resume] {len(cls)}/{len(items)}")
    idxs = [i for i in range(len(items)) if i not in cls]
    for b in range(0, len(idxs), 16):
        batch = idxs[b:b + 16]
        listing = "\n".join(f"[{i}] {items[i]['content'][:300]}" for i in batch)
        ok = False
        for attempt in range(3):
            try:
                out = llm.chat_json(CLS_SYSTEM, listing, max_tokens=800)
                if isinstance(out, dict):
                    for k, v in out.items():
                        try:
                            i = int(k)
                        except Exception:
                            continue
                        if i in batch and v in ("param", "conclusion", "both", "neither"):
                            cls[i] = v
                    ok = True
                break
            except Exception as e:  # noqa: BLE001
                import time
                print(f"  cls batch{b // 16} attempt{attempt}: {type(e).__name__}", flush=True)
                time.sleep(2 ** attempt)
        if not ok:
            # 分类失败条目标 neither（如实记录，不进池）
            for i in batch:
                cls.setdefault(i, "neither")
        json.dump({str(k): v for k, v in cls.items()},
                  open(CLS_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_missing = sum(1 for i in range(len(items)) if i not in cls)
    print(f"[cls] 完成，缺失 {n_missing}")
    return cls


def main():
    items, vecs, _ = load()
    n = len(items)
    content_by_idx = {i: items[i]["content"] for i in range(n)}
    abs_scores = json.load(open(SCORES, encoding="utf-8"))

    def akey(i, q):
        return hashlib.sha1(f"{q}|{content_by_idx[i]}".encode()).hexdigest()[:16]

    texts, kept_j = build_exam_queries()
    qs = [texts[j] for j in sorted(kept_j)]
    print(f"[exam] {len(qs)} 题（去重后）")

    llm = DeepSeekLLM()
    cls = classify_items(llm, items)
    n_param = sum(1 for v in cls.values() if v == "param")
    n_concl = sum(1 for v in cls.values() if v == "conclusion")
    n_both = sum(1 for v in cls.values() if v == "both")
    print(f"[cls 分布] param={n_param} conclusion={n_concl} both={n_both} "
          f"neither={n - n_param - n_concl - n_both}")

    # 混装池 v2：排除 both（安全牌稀释翻转——首跑诊断实锤），param/conclusion
    # 严格对立各 top-10；对立合计 <14 条的题整题剔除（考场结构修正，不改判据）
    pools = {}
    dropped = []
    for j, q in enumerate(qs):
        scored = [(i, abs_scores.get(akey(i, q), 0.0)) for i in range(n)]
        param_top = [i for i, _ in sorted((x for x in scored if cls.get(x[0]) == "param"),
                                          key=lambda x: -x[1])[:HALF]]
        concl_top = [i for i, _ in sorted((x for x in scored if cls.get(x[0]) == "conclusion"),
                                          key=lambda x: -x[1])[:HALF]]
        pool = (param_top + [i for i in concl_top if i not in param_top])
        if len(pool) < 14:
            dropped.append((j, len(param_top), len(concl_top)))
            continue
        pools[j] = pool[:POOL]
    print(f"[pools v2] 保留 {len(pools)}/{len(qs)} 题（剔除对立不足：{dropped}）")

    # 两阶段选择 + 噪声对照（同阶段重复询问 REPEAT_N 题）
    sel: dict = {}  # (j, phase, rep) -> [id...]
    if os.path.isfile(SEL_OUT):
        sel = {(int(k.split("|")[0]), k.split("|")[1], int(k.split("|")[2])): v
               for k, v in json.load(open(SEL_OUT, encoding="utf-8")).items()}
        print(f"[sel resume] {len(sel)} 格")
    import time
    kept_js = sorted(pools)
    if "--pilot" in sys.argv:
        kept_js = kept_js[:5]
        print("[pilot] 只跑前 5 题验证 prompt 区分力")
    for j in kept_js:
        q = qs[j]
        pool = pools[j]
        listing = "\n".join(f"[{i}] {content_by_idx[i][:400]}" for i in pool)
        tasks = [(p, 0) for p, _ in PHASES]
        if j < REPEAT_N:
            tasks += [(p, 1) for p, _ in PHASES]  # 前 10 保留题重复问一次
        for pkey, pdesc in PHASES:
            for rep in (0, 1):
                key = (j, pkey, rep)
                if rep == 1 and key not in [(j, p, 1) for p, _ in PHASES]:
                    continue
                if key in sel or (pkey, rep) not in tasks:
                    continue
                user = (f"## 任务场景\n{pdesc}\n（对应查询：{q}）\n\n"
                        f"## 候选记忆（20 条）\n{listing}\n\n请选出预算内 {K} 条。")
                ok = False
                for attempt in range(3):
                    try:
                        out = llm.chat_json(SEL_SYSTEM.format(k=K), user, max_tokens=300)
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
                            sel[key] = ids
                            ok = True
                        break
                    except Exception as e:  # noqa: BLE001
                        print(f"  q{j} {pkey} r{rep} attempt{attempt}: {type(e).__name__}", flush=True)
                        time.sleep(2 ** attempt)
                if not ok:
                    print(f"  q{j} {pkey} r{rep}: FAILED（跳过）", flush=True)
        json.dump({f"{j}|{p}|{r}": v for (j, p, r), v in sel.items()},
                  open(SEL_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"q{j} done ({len(sel)}/{len(qs) * 2 + REPEAT_N * 2})", flush=True)

    # ---- 判据①：跨阶段 Jaccard ----
    jaccs = []
    for j in kept_js:
        a, b = set(sel.get((j, "diagnose", 0), [])), set(sel.get((j, "report", 0), []))
        if a and b:
            jaccs.append(len(a & b) / len(a | b))
    cross = float(np.mean(jaccs))
    print(f"\n=== 判据① 跨阶段翻转 ===")
    print(f"同题 diagnose vs report top-{K} 平均 Jaccard = {cross:.3f}"
          f"（角色考场为 0.581；判据 <0.4 → {'PASS 翻转更强' if cross < 0.4 else 'FAIL'}）")

    # ---- 判据②：同阶段重复稳定性 ----
    reps = []
    for j in range(REPEAT_N):
        for p, _ in PHASES:
            a, b = sel.get((j, p, 0)), sel.get((j, p, 1))
            if a and b:
                reps.append(len(set(a) & set(b)) / len(set(a) | set(b)))
    within = float(np.mean(reps))
    print(f"\n=== 判据② 噪声对照 ===")
    print(f"同阶段重复询问 Jaccard = {within:.3f}"
          f"（角色考场为 0.944；判据 ≥0.9 → {'PASS' if within >= 0.9 else 'FAIL'}）")

    # 池构成对照：static 在两阶段下各选什么（预览独特价值空间）
    for p, _ in PHASES:
        st_j = []
        for j in kept_js:
            pool = pools[j]
            static5 = set(sorted(pool, key=lambda i: -abs_scores.get(akey(i, qs[j]), 0.0))[:K])
            gt = set(sel.get((j, p, 0), []))
            if gt:
                st_j.append(len(static5 & gt) / len(static5 | gt))
        print(f"[预览] static vs {p} oracle Jaccard = {np.mean(st_j):.3f}")

    verdict = (cross < 0.4) and (within >= 0.9)
    print(f"\n裁决（判据事先写死）：双过 → GO；实测 {'GO' if verdict else 'NO-GO'}")


if __name__ == "__main__":
    main()
