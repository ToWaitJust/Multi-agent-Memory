"""扩展 query 的必要性 GT（gen-queries-v1 的配套，协议与 necessity-v2 完全一致）。

对 queries_ext.json 的 5 条新考题跑同款管线：OR 关键词初筛（候选池放宽）→
LLM 三级标注（t=0）→ 落盘 gt_necessity_ext.json（键 qi = 5..9，与主 GT
gt_necessity.json 的 qi=0..4 无缝拼接）。
裁决协议、prompt、temperature 与主 GT 完全相同（同尺），仅考题来源不同。
"""
from __future__ import annotations

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "experiments")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
sys.path.insert(0, _HERE)

from infra.llm import DeepSeekLLM  # noqa: E402
from exp_real_exam import load  # noqa: E402
from gt_necessity import SYSTEM, build_prompt, or_candidates, PROTOCOL_VERSION  # noqa: E402
from gen_queries import load_queries_ext  # noqa: E402

OUT = os.path.abspath(os.path.join(_HERE, "..", "..", "data", "real_exam",
                                   "gt_necessity_ext.json"))


def main():
    items, _, _ = load()
    ext = load_queries_ext()
    done = {}
    if os.path.isfile(OUT):
        done = json.load(open(OUT, encoding="utf-8")).get("verdicts", {})
        print(f"[resume] 已有 {sum(len(v) for v in done.values())} 条标注，增量续跑")

    llm = DeepSeekLLM()
    verdicts: dict = {}
    for off, q in enumerate(ext):
        qi = 5 + off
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
                v = "irrelevant"
                out["raw"] = str(out)[:200]
            verdicts[str(qi)][key] = out
            print(f"  q{qi} m{i}: {v:<11} {out.get('reason', '')[:36]}")

    summary = {}
    for qi, vs in verdicts.items():
        cnt = {"necessary": 0, "helpful": 0, "irrelevant": 0}
        for o in vs.values():
            cnt[o.get("verdict", "irrelevant")] += 1
        summary[qi] = cnt

    payload = {
        "protocol": PROTOCOL_VERSION,
        "query_source": "gen-queries-v1",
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
        print(f"  q{qi}: necessary={cnt['necessary']} helpful={cnt['helpful']} "
              f"irrelevant={cnt['irrelevant']}")


def load_necessity_ext() -> dict:
    """实验侧接口：{qi_str: {idx_str: verdict_dict}}（qi=5..9）。"""
    if not os.path.isfile(OUT):
        raise FileNotFoundError(f"{OUT} 不存在——先跑本模块生成")
    return json.load(open(OUT, encoding="utf-8"))["verdicts"]


if __name__ == "__main__":
    main()
