"""长语料文档摘要（corpus-long-v1 配套，E7-long 前置）。

与 gen_summaries.py 同协议，对象换成合成文档：
- 文档中位 8844 字符，证据点 3-8 个/篇 → 240 字符摘要物理上装不下，
  摘要档位放大到 480/960/1920 字符三档（各档独立生成，不截断派生——
  真实系统里摘要器给多少预算写多长）；
- retain 由 evidence-long 判定实测，不预设哪档该赢；
- sha1(content) 缓存键，断点续跑。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "src", "harness"))
sys.path.insert(0, os.path.join(_ROOT, "experiments"))

from infra.llm import DeepSeekLLM  # noqa: E402

CORPUS_L = os.path.abspath(os.path.join(_ROOT, "data", "real_corpus", "corpus_long.jsonl"))
OUT = os.path.abspath(os.path.join(_ROOT, "data", "real_corpus", "summaries_long.json"))

# 档位：字符预算（≈ 摘要字数 × 2）
TIERS = {"s480": 240, "s960": 480, "s1920": 960}

PROMPT = """你是记忆压缩器。把下面的项目记忆文档压缩到不超过 {budget} 字（中文）。
硬性要求：
1. 优先保留具体数值、阈值、百分比、日期、commit、配置项、接口路径（原文措辞）；
2. 保留规则/拍板/口径的完整语义（改述可以，丢细节不行）；
3. 按主题分点罗列，删掉重复与过程性描述；
4. 直接输出摘要正文，不要前缀。

文档全文：
{content}"""


def main():
    docs = [json.loads(l) for l in open(CORPUS_L, encoding="utf-8") if l.strip()]
    cache: dict = {}
    if os.path.isfile(OUT):
        cache = json.load(open(OUT, encoding="utf-8"))
        print(f"[resume] 已有 {len(cache)} 条缓存")
    llm = DeepSeekLLM()
    n_new = 0
    for di, d in enumerate(docs):
        c = d["content"]
        for tier, budget in TIERS.items():
            key = f"{hashlib.sha1(c.encode('utf-8')).hexdigest()[:16]}:{tier}"
            if cache.get(key):   # 非空才跳过——None 失败条目可重试
                continue
            text = None
            for attempt in range(3):
                try:
                    s = llm.chat("你是严谨的记忆压缩器。只输出摘要正文。",
                                 PROMPT.format(budget=budget, content=c),
                                 max_tokens=budget + 200)
                    text = s.strip() if isinstance(s, str) else json.dumps(s, ensure_ascii=False)
                    break
                except Exception as e:
                    print(f"  d{di} {tier} attempt{attempt}: {type(e).__name__} {e}",
                          flush=True)
                    import time
                    time.sleep(2 ** attempt)
            if text:
                cache[key] = text[: budget * 2]
                n_new += 1
            else:
                cache[key] = None
        n_tier_new = sum(1 for t in TIERS
                         if f"{hashlib.sha1(c.encode('utf-8')).hexdigest()[:16]}:{t}" not in cache)
        if n_tier_new:
            n_new += n_tier_new
        # 每篇落盘（长调用易被超时杀，缩小丢失窗口）
        json.dump(cache, open(OUT, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    json.dump(cache, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = sum(1 for v in cache.values() if v)
    print(f"完成：{ok}/{len(docs)*len(TIERS)} 条摘要（新增 {n_new}），"
          f"失败 {sum(1 for v in cache.values() if not v)}")


if __name__ == "__main__":
    main()
