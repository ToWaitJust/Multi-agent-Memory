"""必要性 GT 生成器——考试环境升级（涂总 2026-11-06 授权：允许优化调整考试环境）。

问题（2026-11-06 GT 体检实证）：keyword 审计型 GT 过松——q0 |GT|=15、q4 |GT|=11，
把「顺带提及关键词」的条目（语义 rank 41/48）也划为必须披露，recall 分母虚胖，
理论上限被压到 0.53（D-051「ground truth 过松造天花板假象」的反向实例）。

升级：关键词初筛（确定性）→ LLM necessity 复核（temperature=0，逐条三级标注）
→ 落盘固定引用。

确定性来源 = 落盘（不依赖重跑复现）：生成一次后，所有实验固定引用同一份
gt_necessity.json；prompt 全文 + 逐条原始输出落盘供人工抽查（审计纪律）。

标注协议（v1，落盘）：
- necessary：要完整回答该问题，缺了这条就不完整（核心阐述/口径/拍板/实测结论）；
- helpful：有背景价值但缺了仍可作答（周边上下文）；
- irrelevant：仅顺带提及关键词，与问题核心无关。
- 判据优先级：内容证据 > 出现位置；同日多版本取最新口径（冲突由 H4 机制处理，
  GT 层不裁）。

v2（2026-11-06）：初筛 AND → **OR**。变更实证：q2 复访衰减诊断发现 GT 候选池
覆盖缺口——初筛为「同时含 (置信度, 准确率)」，m79（置信度评分方向纠偏）/m80
（阈值 0.85→0.70 拍板）语义强相关却因只含「置信度」一词被漏出标注池
（docstring 曾声称 AND 初筛「recall 100% 保候选不漏」——该承诺对 AND 不成立）。
OR 后新增 100 条候选交 LLM 标注，已有标注增量续跑（按 (qi, idx) 去重）；
裁决标准（三级协议、temperature=0、prompt）与 v1 完全一致，仅候选覆盖修复。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "experiments")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from infra.llm import DeepSeekLLM  # noqa: E402
from exp_real_exam import QUERIES, load  # noqa: E402

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data",
                                   "real_exam", "gt_necessity.json"))
PROTOCOL_VERSION = "necessity-v2"


def or_candidates(items, q) -> set:
    """v2 初筛：任一关键词命中即候选（OR）。

    v1 用 AND（gt_kw 每对全含）曾漏掉语义强相关候选（q2 m79/m80 实证，
    见模块 docstring v2 段）。OR 是候选池放宽——宽进严出，是否相关交 LLM
    裁决，初筛只保证「相关条目不因关键词组合方式被漏」。"""
    kws = {k for pair in q["gt_kw"] for k in pair}
    out = set()
    for i, it in enumerate(items):
        c = it["content"]
        if any(k in c for k in kws):
            out.add(i)
    return out

SYSTEM = """你是记忆检索评测的标注员。给定一个审计型问题（query）和一条项目记忆（candidate），
判断「要完整回答该问题，这条记忆是否必要」。

三级标注（只输出 JSON）：
- "necessary": 缺了这条，答案就不完整或会出错（核心阐述、口径定稿、拍板结论、实测数据）。
- "helpful": 有背景价值，但缺了仍可作答。
- "irrelevant": 仅顺带提及问题中的词，与问题核心无关。

注意：
- 优先依据内容证据，不依据关键词出现位置；
- 若多条记忆讲同一件事的不同侧面，各自按自身内容判断，不因重复而降级；
- 只输出 {"verdict": "necessary|helpful|irrelevant", "reason": "不超过30字"}"""


def build_prompt(query: str, content: str) -> str:
    c = content if len(content) <= 900 else content[:900] + "…(截断)"
    return f"## 问题\n{query}\n\n## 候选记忆\n{c}\n\n这条记忆的标注是？"


def main():
    items, vecs, calib = load()
    # 已有标注 → 增量续跑（按 (qi, idx) 键去重）
    done = {}
    if os.path.isfile(OUT):
        done = json.load(open(OUT, encoding="utf-8")).get("verdicts", {})
        print(f"[resume] 已有 {sum(len(v) for v in done.values())} 条标注，增量续跑")

    llm = DeepSeekLLM()
    verdicts: dict = {}
    for qi, q in enumerate(QUERIES):
        cand = sorted(or_candidates(items, q))
        if not cand:
            continue
        verdicts[str(qi)] = {}
        for i in cand:
            key = str(i)
            if str(qi) in done and key in done[str(qi)]:
                verdicts[str(qi)][key] = done[str(qi)][key]
                continue
            out = llm.chat_json(SYSTEM, build_prompt(q["q"], items[i]["content"]),
                                max_tokens=120)
            v = out.get("verdict", "irrelevant")
            if v not in ("necessary", "helpful", "irrelevant"):
                v = "irrelevant"  # 协议外输出按最保守处理，并留痕
                out["raw"] = str(out)[:200]
            verdicts[str(qi)][key] = out
            print(f"  q{qi} m{i}: {v:<11} {out.get('reason', '')[:36]}")

    # 汇总统计
    summary = {}
    for qi, vs in verdicts.items():
        cnt = {"necessary": 0, "helpful": 0, "irrelevant": 0}
        for o in vs.values():
            cnt[o.get("verdict", "irrelevant")] += 1
        summary[qi] = cnt

    payload = {
        "protocol": PROTOCOL_VERSION,
        "model": "deepseek-flash",
        "temperature": 0.0,
        "llm_stats": llm.stats(),
        "summary": summary,
        "verdicts": verdicts,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(payload, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[ok] 落盘 {OUT}")
    for qi, cnt in summary.items():
        n_nec = cnt["necessary"]
        print(f"  q{qi}: necessary={n_nec} helpful={cnt['helpful']} "
              f"irrelevant={cnt['irrelevant']}")


def load_necessity_gt() -> dict:
    """实验侧接口：{qi_str: {idx_str: verdict_dict}}。"""
    if not os.path.isfile(OUT):
        raise FileNotFoundError(f"{OUT} 不存在——先跑本模块生成（考试环境升级步骤）")
    return json.load(open(OUT, encoding="utf-8"))["verdicts"]


if __name__ == "__main__":
    main()
