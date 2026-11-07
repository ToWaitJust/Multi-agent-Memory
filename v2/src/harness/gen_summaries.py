"""E7-v2 前置：LLM 摘要压缩器（离线批量，落盘缓存）。

动机（2026-11-07 E7 负结果闭环）：qaw 系无 LLM 压缩器 retain 上限 0.33@240
锁死诚实账。LLM 摘要预期 retain>0.9；且压缩是 **per-item 离线**操作
（入库时一次，落盘缓存，在线调度零 LLM）——与「极低成本筛选」主轴兼容
（在线成本为零，离线成本 = 232 条 × 1 次调用，一次性摊销）。

摘要协议（t=0 落盘可复现）：
- 输入：记忆条目全文 + 「保留回答问题所需关键证据（数值/规则/口径/结论）」指令；
- 输出：≤120 字摘要（≈240 字符），保关键数字与规则原文措辞；
- 断点续跑：sha1(content) 为缓存键。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_EXP = os.path.abspath(os.path.join(_ROOT, "experiments"))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "src", "harness"))
sys.path.insert(0, _EXP)

from infra.llm import DeepSeekLLM  # noqa: E402
from exp_real_exam import load  # noqa: E402

OUT = os.path.abspath(os.path.join(_ROOT, "data", "real_corpus", "summaries.json"))
PROMPT = """你是记忆压缩器。把下面的工作记忆条目压缩到不超过 120 字（中文）。
硬性要求：
1. 保留所有具体数值、阈值、百分比、日期、名称（原文措辞）；
2. 保留规则/拍板/口径的完整语义（改述可以，丢细节不行）；
3. 删掉寒暄、重复、过程性描述；
4. 直接输出摘要正文，不要前缀。

条目全文：
{content}"""


def main():
    items, vecs, calib = load()
    cache: dict = {}
    if os.path.isfile(OUT):
        cache = json.load(open(OUT, encoding="utf-8"))
        print(f"[resume] 已有 {len(cache)} 条摘要缓存")
    llm = DeepSeekLLM()
    n_new = 0
    for i, it in enumerate(items):
        c = it["content"]
        key = hashlib.sha1(c.encode("utf-8")).hexdigest()[:16]
        if key in cache:
            continue
        try:
            s = llm.chat("你是严谨的记忆压缩器。只输出摘要正文。", PROMPT.split("条目全文")[0] + "条目全文：\n" + c,
                         max_tokens=300)
            text = s.strip() if isinstance(s, str) else json.dumps(s, ensure_ascii=False)
        except Exception as e:   # 诚实降级：失败条目落 null，重跑可补
            print(f"  m{i}: LLM 失败 {e}")
            cache[key] = None
            continue
        cache[key] = text.strip()[:300]
        n_new += 1
        if n_new % 20 == 0:
            json.dump(cache, open(OUT, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            print(f"  [{len(cache)}/{len(items)}] 已落盘")
    json.dump(cache, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = sum(1 for v in cache.values() if v)
    print(f"完成：{ok}/{len(items)} 条摘要，新增 {n_new}，失败 "
          f"{sum(1 for v in cache.values() if not v)}")


if __name__ == "__main__":
    main()
