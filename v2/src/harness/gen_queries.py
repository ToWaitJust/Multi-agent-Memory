"""扩展审计 query 生成器（场景扩展第一步，待办④多场景种子扩展）。

背景：现考试环境只有 5 条 query（exp_real_exam.QUERIES），所有显著性检验的
样本单位 = 轮次（10）——配对 bootstrap 的功效天花板被 query 数卡死。
本协议（gen-queries-v1，t=0 落盘）：LLM 通读两项目语料抽样，生成 5 条**新**
审计型 query，要求：
- 每条需综合 ≥3 条记忆才能完整回答（防单条目直取的假场景）；
- 与既有 5 条 query 主题不重叠；
- 附 gt_kw 关键词对（2-3 对，OR 初筛用——只是候选池放宽器，必要性裁决
  仍归 gt_necessity 同款协议的 LLM 复核，不构成循环论证）；
- source_hint 标注项目归属（Zenith/ThalX）。

确定性：抽样用固定 seed=42；prompt 全文 + 原始输出落盘（审计纪律）。
"""
from __future__ import annotations

import json
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "experiments")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
sys.path.insert(0, _HERE)

from infra.llm import DeepSeekLLM  # noqa: E402
from exp_real_exam import QUERIES, load  # noqa: E402

OUT = os.path.abspath(os.path.join(_HERE, "..", "..", "data", "real_exam",
                                   "queries_ext.json"))
SEED = 42
N_PER_PROJECT = 15   # 每项目抽样条数（内容截 160 字符防 prompt 爆炸）

SYSTEM = """你是记忆检索评测的考官。给定两个项目的记忆语料抽样（含编号）和已有考题，
设计 5 条**新的审计型考题**（用于测试多记忆检索系统）。

要求：
1. 每条考题必须综合至少 3 条不同编号的记忆才能完整回答（多记忆综合型，
   不要出单条记忆就能答的题）；
2. 与已有考题的主题不重叠（已有考题见下方）；
3. 题式与示例一致：问某个具体机制/口径/规则/方案细节，答案能被记忆内容验证；
4. 每题附 2-3 个关键词对 gt_kw（每对 2 个词，用于从语料中初筛候选记忆——
   选**区分度高**的词：专有名词、模块名、字段名，避开通用词）；
5. project 字段标 Zenith 或 ThalX（答案记忆主要所在项目）。

只输出 JSON 数组：
[{"q": "考题文本", "gt_kw": [["词1","词2"],["词3","词4"]], "project": "Zenith",
  "why": "涉及哪些编号的记忆，30字内"}]"""


def build_prompt(items, existing) -> str:
    by_proj = {}
    for i, it in enumerate(items):
        by_proj.setdefault(it["owner_project"], []).append(i)
    rng = random.Random(SEED)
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


def main():
    items, _, _ = load()
    prompt = build_prompt(items, QUERIES)
    llm = DeepSeekLLM()
    out = llm.chat_json(SYSTEM, prompt, max_tokens=1600)
    queries = out if isinstance(out, list) else out.get("queries", [])
    cleaned = []
    for q in queries:
        if not isinstance(q, dict) or "q" not in q or "gt_kw" not in q:
            continue
        cleaned.append({
            "q": str(q["q"]).strip(),
            "gt_kw": [[str(a), str(b)] for a, b in q["gt_kw"][:3]],
            "source_hint": str(q.get("project", "Zenith")),
            "why": str(q.get("why", ""))[:60],
        })
    payload = {
        "protocol": "gen-queries-v1",
        "seed": SEED,
        "model": "deepseek-flash",
        "temperature": 0.0,
        "llm_stats": llm.stats(),
        "prompt_chars": len(prompt),
        "queries": cleaned,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(payload, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[ok] 落盘 {OUT}，生成 {len(cleaned)} 条：")
    for i, q in enumerate(cleaned):
        print(f"  q{5+i}: [{q['source_hint']}] {q['q']}")
        print(f"        gt_kw={q['gt_kw']}  why={q['why']}")


def load_queries_ext() -> list:
    """实验侧接口：追加 query 列表（与 exp_real_exam.QUERIES 同构）。"""
    if not os.path.isfile(OUT):
        raise FileNotFoundError(f"{OUT} 不存在——先跑本模块生成")
    return json.load(open(OUT, encoding="utf-8"))["queries"]


if __name__ == "__main__":
    main()
