"""证据判定协议 evidence-v3（necessity-v3 的压缩层配套）——2026-11-07 长程。

背景（防翻车链，2026-11-06 深夜实证）：
1. diag_condense_evidence：头部截断版含 gt_kw 证据对的比例 q3/q4 = 0.00
   （关键规则在条目中后部）——盲目截断的压缩披露在「关键词证据」口径下全灭；
2. 但关键词口径本身被 m97 案例证伪：m97（云台角 NED）全文不含 q4 的 gt_kw
   AND 对，LLM 却判 necessary——「证据」不能用考卷关键词定义（gt_kw 只是
   初筛器，条目级必要性是语义判定）。

本协议（v3，落盘）：对每条 necessary GT 与每个压缩变体，LLM 判定
「压缩版是否保留回答该问题所需的核心信息」（二值 retain，t=0 可复现）。
判定的参照系 = 问题 + 全文（知道原文有什么，才能判断丢了什么）。

变体集（7，2026-11-07 增补 qaw240/480 + llm_sum240）：
- trunc240 / trunc480：头部截断（压缩披露 v1/v2 用的朴素形式）；
- struct240 / struct480：condense_markdown 结构化抽取（行打分）；
- qaw240 / qaw480：condense_queryaware **query 感知压缩**（行 embedding ×
  查询向量余弦选行）。增补依据：trunc240=0.194 / struct240=0.139
  ——query 无关压缩全灭，压缩器的「关键」必须以查询为参照（行级检索）。
- llm_sum240：**LLM 摘要压缩**（离线 gen_summaries.py 生成，sha1 落盘缓存，
  在线零成本）——E7 负结果后唯一活路，预期 retain>0.9。

产出 gt_evidence.json 被诚实口径 C@B 引用：
- disclosure=condensed 的条目，命中判定改为 evidence.retain；
- C@B 分账：C@B(严格)=仅 full 算命中 / C@B(证据)=full+retain 的 condensed /
  C@B(披露)=0/1 披露口径（旧，仅作对照，预期虚高）。

确定性来源 = 落盘（同 gt_necessity 纪律）。增量续跑按 (qi, idx, variant) 去重。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "experiments")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
sys.path.insert(0, _HERE)

from infra.llm import DeepSeekLLM  # noqa: E402
from infra.condense import condense_markdown, condense_queryaware  # noqa: E402
from infra.embedding import DashScopeEmbedder  # noqa: E402
from exp_real_exam import QUERIES, load  # noqa: E402
from gt_necessity import load_necessity_gt  # noqa: E402

OUT = os.path.abspath(os.path.join(_HERE, "..", "..", "data", "real_exam",
                                   "gt_evidence.json"))
PROTOCOL_VERSION = "evidence-v3"


def _v_trunc(content, qv, max_chars):
    return content[:max_chars]


def _v_struct(content, qv, max_chars):
    return condense_markdown(content, max_chars)


def _v_qaw(content, qv, max_chars, emb):
    return condense_queryaware(content, qv, emb, max_chars)


def _v_llmsum(content, qv, max_chars, emb):
    _sums = os.path.abspath(os.path.join(_HERE, "..", "..", "data",
                                         "real_corpus", "summaries.json"))
    key = hashlib.sha1(content.encode("utf-8")).hexdigest()[:16]
    cache = _v_llmsum.cache
    if not cache:
        _v_llmsum.cache = cache = json.load(open(_sums, encoding="utf-8"))
    return (cache.get(key) or content[:max_chars])[:max_chars]


_v_llmsum.cache = {}


# 变体注册表：name -> (fn(content, qv, max_chars, emb), max_chars)
VARIANTS = {
    "trunc240": (lambda c, q, m, e: _v_trunc(c, q, m), 240),
    "trunc480": (lambda c, q, m, e: _v_trunc(c, q, m), 480),
    "struct240": (lambda c, q, m, e: _v_struct(c, q, m), 240),
    "struct480": (lambda c, q, m, e: _v_struct(c, q, m), 480),
    "qaw240": (lambda c, q, m, e: _v_qaw(c, q, m, e), 240),
    "qaw480": (lambda c, q, m, e: _v_qaw(c, q, m, e), 480),
    "llm_sum240": (lambda c, q, m, e: _v_llmsum(c, q, m, e), 240),
}

SYSTEM = """你是记忆压缩评测的判定员。给定：一个审计型问题、一条项目记忆的全文、
该记忆的一个压缩版。判断「只读压缩版（读不到全文其他部分）时，是否仍保留了
回答该问题所需的核心信息」。

判定标准（只输出 JSON）：
- retain=true：回答该问题所需的关键事实/规则/数字/结论在压缩版中仍在；
- retain=false：压缩版丢失了至少一条回答所必需的关键信息。

注意：
- 以「回答该问题」为参照，不是以「压缩版是否通顺完整」为参照；
- 关键数字、阈值、拍板结论、规则细节丢失 → false；
- 只输出 {"retain": true|false, "missing": "丢失了什么，不超过20字，没丢则空串"}"""


def build_prompt(query: str, full: str, condensed: str) -> str:
    full = full if len(full) <= 900 else full[:900] + "…(截断)"
    return (f"## 问题\n{query}\n\n## 记忆全文\n{full}\n\n"
            f"## 压缩版（判定对象）\n{condensed}\n\n压缩版 retain 判定是？")


def main():
    items, _, _ = load()
    nec = load_necessity_gt()
    done = {}
    if os.path.isfile(OUT):
        done = json.load(open(OUT, encoding="utf-8")).get("verdicts", {})
        n0 = sum(len(v) for v in done.values())
        print(f"[resume] 已有 {n0} 条判定，增量续跑")

    llm = DeepSeekLLM()
    emb = DashScopeEmbedder()
    verdicts: dict = {}
    n_full_trivial = 0
    # 扁平化已有判定供 resume 查询（done 是嵌套 {qi:{idx:{variant:rec}}}）
    done_flat = {}
    for dqi, ditems in done.items():
        for didx, dvars in ditems.items():
            for dvar, drec in dvars.items():
                done_flat[f"{dqi}:{didx}:{dvar}"] = drec
    if done_flat:
        print(f"[resume] 已有 {len(done_flat)} 条判定，增量续跑")
    for qi, q in enumerate(QUERIES):
        gts = sorted(int(k) for k, v in nec.get(str(qi), {}).items()
                     if v.get("verdict") == "necessary")
        if not gts:
            continue
        qv = emb.embed_one(q["q"])
        verdicts[str(qi)] = {}
        for i in gts:
            full = items[i]["content"]
            # full 变体平凡为 retain（不花 LLM 调用，落盘留痕）
            verdicts[str(qi)].setdefault(str(i), {})["full"] = {
                "retain": True, "missing": "", "trivial": True}
            for vname, (fn, mchars) in VARIANTS.items():
                cond = fn(full, qv, mchars, emb)
                if len(cond) >= len(full):
                    verdicts[str(qi)][str(i)][vname] = {
                        "retain": True, "missing": "", "trivial": True}
                    n_full_trivial += 1
                    continue
                key = f"{qi}:{i}:{vname}"
                if key in done_flat:
                    verdicts[str(qi)][str(i)][vname] = done_flat[key]
                    continue
                out = llm.chat_json(SYSTEM, build_prompt(q["q"], full, cond),
                                    max_tokens=100)
                rec = {"retain": bool(out.get("retain", False)),
                       "missing": str(out.get("missing", ""))[:40]}
                verdicts[str(qi)][str(i)][vname] = rec
                print(f"  q{qi} m{i} {vname}: retain={rec['retain']} "
                      f"{rec['missing'][:30]}")

    # 汇总：各变体 retain 率
    summary = {}
    for vname in list(VARIANTS) + ["full"]:
        r = t = 0
        for qi, items_v in verdicts.items():
            for idx, vs in items_v.items():
                rec = vs.get(vname)
                if rec is None:
                    continue
                t += 1
                r += 1 if rec["retain"] else 0
        summary[vname] = {"retain": r, "total": t,
                          "rate": round(r / t, 3) if t else None}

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
    for vname, s in summary.items():
        print(f"  {vname}: retain {s['retain']}/{s['total']} = {s['rate']}")


def load_evidence_gt() -> dict:
    """实验侧接口：{qi_str: {idx_str: {variant: {"retain": bool, ...}}}}。"""
    if not os.path.isfile(OUT):
        raise FileNotFoundError(f"{OUT} 不存在——先跑本模块生成（evidence-v3 步骤）")
    return json.load(open(OUT, encoding="utf-8"))["verdicts"]


if __name__ == "__main__":
    main()
