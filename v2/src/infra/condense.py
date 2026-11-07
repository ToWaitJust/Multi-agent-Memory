"""证据感知压缩（无监督、零 LLM 成本）——渐进式披露 L3.5 的压缩实现。

背景（2026-11-06 实测防翻车）：头部截断的证据保留率 q3/q4 = 0.00（关键规则
在条目中后部）——盲目截断不可行。本模块按 markdown 结构抽取：
- 行打分：加粗行(**…**)×3 + 列表项(-/数字.)×2 + 标题(#)×2 + 首行×1；
- 按分降序选行、**原文顺序**输出（保可读性），直到预算字符耗尽。
依据：真实语料是会议纪要/长程整理格式，拍板与规则**习惯性加粗/列条**——
结构信号与"关键证据"高度相关，且完全不依赖考卷关键词（无监督诚实）。
确定性：纯规则，同输入同输出（可复现铁律）。
"""
from __future__ import annotations

import re

import numpy as np

_BOLD = re.compile(r"\*\*[^*]+\*\*")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.、)])\s")
_HEAD = re.compile(r"^\s*#{1,6}\s")


def _row_score(line: str) -> int:
    s = 0
    if _BOLD.search(line):
        s += 3
    if _LIST.match(line):
        s += 2
    if _HEAD.match(line):
        s += 2
    return s


def condense_markdown(content: str, max_chars: int = 240) -> str:
    """结构化抽取压缩：返回 ≤max_chars 的关键行拼装（原文顺序）。
    与截断不同：保证据的行（加粗/列表）优先入选，无论其在原文位置。"""
    if len(content) <= max_chars:
        return content
    lines = content.split("\n")
    scored = [( _row_score(ln), idx, ln) for idx, ln in enumerate(lines)
              if ln.strip()]
    # 分降序、同分按原序；累积选行
    picked = set()
    used = 0
    for score, idx, ln in sorted(scored, key=lambda t: (-t[0], t[1])):
        cost = len(ln) + 1
        if used + cost <= max_chars:
            picked.add(idx)
            used += cost
        if used >= max_chars:
            break
    if not picked:   # 全部长行：退回首行截断（保证非空）
        first = next((ln for _, _, ln in scored), "")
        return first[:max_chars]
    out = "\n".join(lines[i] for i in sorted(picked))
    return out[:max_chars] if len(out) > max_chars else out


def condense_queryaware(content: str, qv, emb, max_chars: int = 240) -> str:
    """query 感知压缩（2026-11-07）：按行 embedding 与查询向量的余弦选行。

    依据（evidence-v3 实测定罪）：query 无关压缩全灭——trunc240 retain=0.194、
    struct240（结构化抽取）=0.139，关键技术证据（数值/公式/口径）在普通文本行
    中后部，结构信号（加粗/列表）反而抓不到。压缩器的「关键」定义必须以查询
    为参照——这正是检索本身的职责（选行=行级检索），不是 GT 泄漏：
    用的是 query 文本的语义，不是考卷 gt_kw。

    成本：行级 embedding（DashScope 批量 + sha1 落盘缓存，同文本行跨查询复用、
    跨进程可复现）。emb 需支持 .embed(List[str])。
    确定性：同输入 + 同缓存 → 同输出（缓存内容是确定的 API 输出）。
    """
    if len(content) <= max_chars:
        return content
    lines = [ln for ln in content.split("\n") if ln.strip()]
    if not lines:
        return content[:max_chars]
    vecs = emb.embed(lines)                      # 落盘缓存：同行文本不重算
    vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
    q = np.asarray(qv, np.float32)
    q = q / (np.linalg.norm(q) + 1e-9)
    sims = vecs @ q
    order = np.argsort(-sims)
    picked, used = set(), 0
    for idx in order:
        cost = len(lines[idx]) + 1
        if used + cost <= max_chars:
            picked.add(int(idx))
            used += cost
        if used >= max_chars:
            break
    if not picked:   # 单行超预算：退回最高分行截断
        best = int(order[0])
        return lines[best][:max_chars]
    return "\n".join(lines[i] for i in sorted(picked))
