"""证据判定协议 evidence-long（corpus-long-v1 配套，2026-11-07）。

与 gt_evidence.py（evidence-v3）同协议，判定对象换成合成文档 × 扩展变体集：

背景：E7-v2 在原语料关闭（条目短，占位/全文无取舍空间）。合成后文档中位
8844 字符（≈4400 tok），240 字符占位物理装不下证据——占位档位与变体集
同步放大：
- qaw480 / qaw960：query 感知行级压缩（condense_queryaware）；
- sum480 / sum960 / sum1920：LLM 摘要（gen_summaries_long 三档独立生成）；
- trunc960：头部截断对照（长文档预期全灭，保留作证据）。

判定协议不变：LLM 二值 retain（t=0），参照系 = 问题 + 全文（上限放宽到
3000 字符——文档级判定需知道全文范围才能判「丢了什么」）。
增量续跑按 (qi, doc, variant) 扁平去重。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "src", "harness"))
sys.path.insert(0, os.path.join(_ROOT, "experiments"))

from infra.llm import DeepSeekLLM  # noqa: E402
from infra.condense import condense_queryaware  # noqa: E402
from infra.embedding import DashScopeEmbedder  # noqa: E402
from exp_real_exam import QUERIES  # noqa: E402
from gen_queries import load_queries_ext  # noqa: E402

QUERIES.extend(load_queries_ext())   # q5-q9 扩展审计 query

CORPUS_L = os.path.abspath(os.path.join(_ROOT, "data", "real_corpus", "corpus_long.jsonl"))
META = os.path.abspath(os.path.join(_ROOT, "data", "real_corpus", "corpus_long_meta.json"))
SUMS = os.path.abspath(os.path.join(_ROOT, "data", "real_corpus", "summaries_long.json"))
OUT = os.path.abspath(os.path.join(_ROOT, "data", "real_exam", "gt_evidence_long.json"))
PROTOCOL = "evidence-long-v1"


def _sha(c: str) -> str:
    return hashlib.sha1(c.encode("utf-8")).hexdigest()[:16]


def _v_qaw(content, qv, max_chars, emb):
    return condense_queryaware(content, qv, emb, max_chars)


def _v_trunc(content, qv, max_chars, emb):
    return content[:max_chars]


def _v_sum(content, qv, max_chars, emb, cache, tier):
    return (cache.get(f"{_sha(content)}:{tier}") or content[:max_chars])[:max_chars]


# 变体注册表：name -> fn(content, qv, max_chars, emb, sums_cache)
VARIANTS = {
    "qaw480":   lambda c, q, m, e, s: _v_qaw(c, q, 480, e),
    "qaw960":   lambda c, q, m, e, s: _v_qaw(c, q, 960, e),
    "sum480":   lambda c, q, m, e, s: _v_sum(c, q, m, e, s, "s480"),
    "sum960":   lambda c, q, m, e, s: _v_sum(c, q, m, e, s, "s960"),
    "sum1920":  lambda c, q, m, e, s: _v_sum(c, q, m, e, s, "s1920"),
    "trunc960": lambda c, q, m, e, s: _v_trunc(c, q, 960, e),
}

SYSTEM = """你是记忆压缩评测的判定员。给定：一个审计型问题、一篇项目记忆文档的全文、
该文档的一个压缩版。判断「只读压缩版（读不到全文其他部分）时，是否仍保留了
回答该问题所需的核心信息」。

判定标准（只输出 JSON）：
- retain=true：回答该问题所需的关键事实/规则/数字/结论在压缩版中仍在；
- retain=false：压缩版丢失了至少一条回答所必需的关键信息。

注意：
- 以「回答该问题」为参照，不是以「压缩版是否通顺完整」为参照；
- 关键数字、阈值、拍板结论、规则细节丢失 → false；
- 文档可能包含多段主题，只以问题所需部分为判定范围；
- 只输出 {"retain": true|false, "missing": "丢失了什么，不超过20字，没丢则空串"}"""


def build_prompt(query: str, full: str, condensed: str) -> str:
    full = full if len(full) <= 3000 else full[:3000] + "…(全文超长截断)"
    return (f"## 问题\n{query}\n\n## 文档全文\n{full}\n\n"
            f"## 压缩版（判定对象）\n{condensed}\n\n压缩版 retain 判定是？")


def main():
    docs = [json.loads(l) for l in open(CORPUS_L, encoding="utf-8") if l.strip()]
    meta = json.load(open(META, encoding="utf-8"))
    gt_docs = meta["gt_docs"]
    sums = json.load(open(SUMS, encoding="utf-8"))
    done = {}
    if os.path.isfile(OUT):
        done = json.load(open(OUT, encoding="utf-8")).get("verdicts", {})
    done_flat = {f"{q}:{d}:{v}": r for q, dd in done.items()
                 for d, vv in dd.items() for v, r in vv.items()}
    if done_flat:
        print(f"[resume] 已有 {len(done_flat)} 条判定")

    llm = DeepSeekLLM()
    emb = DashScopeEmbedder()
    verdicts: dict = {}
    n_calls = 0
    for qi_s in sorted(gt_docs, key=lambda x: int(x)):
        per = gt_docs[qi_s]
        if not per:
            continue
        qi = int(qi_s)
        q = QUERIES[qi]
        qv = emb.embed_one(q["q"])
        verdicts[qi_s] = {}
        for d_s, src_ids in per.items():
            di = int(d_s)
            full = docs[di]["content"]
            verdicts[qi_s].setdefault(d_s, {})["full"] = {
                "retain": True, "missing": "", "trivial": True}
            for vname, fn in VARIANTS.items():
                cond = fn(full, qv, 960, emb, sums)
                if len(cond) >= len(full):
                    verdicts[qi_s][d_s][vname] = {
                        "retain": True, "missing": "", "trivial": True}
                    continue
                key = f"{qi_s}:{d_s}:{vname}"
                if key in done_flat:
                    verdicts[qi_s][d_s][vname] = done_flat[key]
                    continue
                rec = None
                for attempt in range(3):
                    try:
                        out = llm.chat_json(SYSTEM, build_prompt(q["q"], full, cond),
                                            max_tokens=100)
                        rec = {"retain": bool(out.get("retain", False)),
                               "missing": str(out.get("missing", ""))[:40]}
                        break
                    except Exception as e:
                        print(f"  q{qi_s} {d_s} {vname} attempt{attempt}: "
                              f"{type(e).__name__}", flush=True)
                        import time
                        time.sleep(2 ** attempt)
                if rec is None:
                    rec = {"retain": False, "missing": "LLM_FAIL"}
                verdicts[qi_s][d_s][vname] = rec
                n_calls += 1
                if n_calls % 10 == 0:
                    json.dump({"protocol": PROTOCOL, "verdicts": verdicts},
                              open(OUT, "w", encoding="utf-8"),
                              ensure_ascii=False, indent=1)
                    print(f"  [{n_calls}] q{qi_s} {d_s} {vname}: "
                          f"retain={rec['retain']}", flush=True)
            # 每个 (q,doc) 落盘一次
            json.dump({"protocol": PROTOCOL, "verdicts": verdicts},
                      open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 汇总
    summary = {}
    for vname in ["full"] + list(VARIANTS):
        r = t = 0
        for qi_s, dd in verdicts.items():
            for d_s, vs in dd.items():
                rec = vs.get(vname)
                if rec is None:
                    continue
                t += 1
                r += 1 if rec["retain"] else 0
        summary[vname] = {"retain": r, "total": t,
                          "rate": round(r / t, 3) if t else None}
    payload = {"protocol": PROTOCOL, "model": "deepseek-flash", "temperature": 0.0,
               "llm_stats": llm.stats(), "summary": summary, "verdicts": verdicts}
    json.dump(payload, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[ok] {OUT}")
    for vname, s in summary.items():
        print(f"  {vname}: {s['retain']}/{s['total']} = {s['rate']}")


def load_evidence_long() -> dict:
    if not os.path.isfile(OUT):
        raise FileNotFoundError(f"{OUT} 不存在——先跑本模块")
    return json.load(open(OUT, encoding="utf-8"))["verdicts"]


if __name__ == "__main__":
    main()
