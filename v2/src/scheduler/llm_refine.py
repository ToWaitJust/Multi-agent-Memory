"""L2 LLM 精评器——「渐进式披露」的贵评估层落地（02 §5.4）。

设计纪律：
- **重排序而非分数融合**：L1 top-k 内按 LLM 相关性降序重排，top-k 外保持
  L1 序。不引入融合权重 → 无新参数需要出生证明（L1/L2 凸组合权重是黑户）。
- 批量 1 次调用（B_llm 直接控制本层规模）；temperature=0（D-060 教训：
  关 thinking，DashScope/DeepSeek 参数互不兼容，本类走 infra.llm 已封装）。
- LLM 失败/输出不合法 → 退回 L1 原序（诚实降级，不崩）。
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "infra")))

from infra.llm import DeepSeekLLM  # noqa: E402

SYSTEM = """你是记忆调度的精评器。给定一个任务查询和若干条候选记忆，
逐条评估它对完整回答该查询的相关性，输出 0~1 分（1=不可或缺的核心依据，
0.5=有背景价值，0=无关）。只输出 JSON 数组：
[{"mem_id": "m12", "relevance": 0.8}, ...]，必须覆盖全部候选，不多评不漏评。"""


def make_llm_refiner(llm: DeepSeekLLM = None, max_chars: int = 220):
    """返回 coordinator.llm_refine_fn 签名的回调 (batch, qctx) -> [(mem_id, rel)]。"""
    llm = llm or DeepSeekLLM()

    def refine(batch, qctx):
        lines = []
        for i, m in enumerate(batch, 1):
            c = m.content if len(m.content) <= max_chars else m.content[:max_chars] + "…"
            lines.append(f"{i}. {m.mem_id}: {c}")
        prompt = (f"## 查询\n{qctx.query}\n\n## 候选记忆\n"
                  + "\n".join(lines) + "\n\n逐条输出相关性分。")
        t0 = time.perf_counter()
        try:
            out = llm.chat_json(SYSTEM, prompt, max_tokens=600)
            # chat_json 返回 dict；批量数组场景取首个 list 字段或整体
            arr = out if isinstance(out, list) else out.get("items") or out.get("results")
            if not isinstance(arr, list):
                raise ValueError(f"非数组输出: {str(out)[:120]}")
            rel_map = {}
            for it in arr:
                mid = str(it.get("mem_id", ""))
                r = float(it.get("relevance", -1))
                if mid and 0.0 <= r <= 1.0:
                    rel_map[mid] = r
            if not rel_map:
                raise ValueError("空 relevance 映射")
        except Exception as e:   # 诚实降级：LLM 层失败退回 L1 原序
            return [], {"error": str(e)[:160], "elapsed_ms": (time.perf_counter() - t0) * 1000}
        return sorted(rel_map.items(), key=lambda p: -p[1]), {
            "elapsed_ms": (time.perf_counter() - t0) * 1000}

    return refine


def rerank_by_llm(scored, refined: list, l2_topk: int):
    """coordinator 侧排序融合：L1 top-k 内按 LLM rel 降序重排，其余保持 L1 序。

    返回重排后的 scored（分数沿用 L1 值，仅改序——L3 装填按序取）。
    refined 为空/含 error → 原样返回（调用方判据）。"""
    if not refined:
        return scored
    rel_map = dict(refined)
    head = scored[:l2_topk]
    tail = scored[l2_topk:]
    head_sorted = sorted(head, key=lambda t: -rel_map.get(t[0].mem_id, 0.0))
    return head_sorted + tail
