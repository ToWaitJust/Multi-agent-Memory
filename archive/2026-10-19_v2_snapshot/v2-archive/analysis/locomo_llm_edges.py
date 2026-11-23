"""D-071：用 LLM 判定「跨 session 依赖」，重建 LoCoMo 的图边。

## 为什么必须做这件事

D-069 的决定性对照发现：**λ=0 时关掉图邻域反而更好**（0.4000 > 0.3839）。
按第一性原则，这不是"图结构没用"，而是**环境条件不对**：
LoCoMo 当前的边是 `locomo_adapter` 用 **Jaccard 词面重叠**建的，只编码"内容相似"；
而 λ=0 的纯语义是同一信号的更强版本 → 图退化成语义检索的**劣质副本**，
还占着 `source_topk=3` 的名额，所以是负担。

D-071 预研（`diag_locomo_struct_reach.py`）已证伪两条低成本替代路线：
时序相邻 15.1%、实体共现 14.5%，**均劣于** Jaccard 30.9%，更远低于语义 67.7%。

→ 剩下的正解是：**让边编码真正的"依赖"关系**，只能靠语义理解（LLM）。

## 单变量对照设计（关键）

保持每个 session 的**入边数 = 3**（与现状完全一致），只改变"选哪 3 条"。
这样对照是干净的：若新边更好，增益只能来自**边的语义质量**，而非邻域变大。

## 用法

    python -m analysis.locomo_llm_edges --conv 0 --out data/locomo_conv0_llmedge.jsonl

产出与 `locomo_adapter.build_episodes` **完全相同的 episode 格式**，
因此 `run_graph_ablation.py` **零改动**即可跑。
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from .locomo_adapter import build_world, load_locomo, EDGE_TOPK

# dep 阈值 → typed 边（与 srtp_memory/graph 的基线强度对齐：
# derives_from .9 / depends_on .8 / references .5 / similar_to .3）
DEP_TO_TYPE = [(0.8, "derives_from"), (0.5, "depends_on"), (0.3, "references")]


def _type_of(dep: float) -> str:
    for lo, t in DEP_TO_TYPE:
        if dep >= lo:
            return t
    return "similar_to"


PROMPT = """你是长期对话记忆系统的图构建器。下面是同一段长期对话中，两个不同时间点的会话内容摘要。

【较早的会话 A】
{a}

【较晚的会话 B】
{b}

请判断：会话 B 在讨论时，是否**依赖、延续、或引用**了会话 A 中提到的事实/事件/人物？

判断标准：
- 0.9：B 直接延续 A 的同一件事（如 A 说"我买了只狗"，B 说"它叫小白"）
- 0.6：B 的事件与 A 的事实有明确因果或时间承接关系
- 0.4：B 提到了 A 中的同一实体/话题，但没有明确依赖
- 0.0：两者无关，或只是主题相似

只输出一行 JSON，不要解释：{{"dep": 0.0}}"""


def _llm_dep(client, model: str, a: str, b: str) -> float:
    """返回 0.0~1.0 的依赖度；失败返回 0.0（不建边，保守）。"""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": PROMPT.format(a=a[:600], b=b[:600])}],
            temperature=0.0,
            max_tokens=32,
        )
        txt = (resp.choices[0].message.content or "").strip()
        m = re.search(r"\{[^}]*\}", txt)
        if not m:
            return 0.0
        v = json.loads(m.group(0)).get("dep", 0.0)
        return float(v)
    except Exception:
        return 0.0


def build_llm_edges(w: dict, client, model: str, cache_path: Path,
                    edge_topk: int = EDGE_TOPK, min_dep: float = 0.3) -> list[dict]:
    """对每个 session i，向更早的 session 建 top-k 条**LLM 判定**的入边。"""
    cache: dict[str, float] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    sess_ids = w["session_ids"]
    nodes = {n["node_id"]: n for n in w["nodes"]}
    # 节点文本：优先 summary，退化用该 session 的记忆文本拼接
    text_of: dict[str, str] = {}
    for nid in sess_ids:
        n = nodes.get(nid, {})
        s = (n.get("summary") or "").strip()
        if not s:
            s = " ".join(c["text"] for c in w["corpus"] if c["owner_node"] == nid)[:600]
        text_of[nid] = s or nid

    edges: list[dict] = []
    n_call = 0
    for i in range(1, len(sess_ids)):
        dst = sess_ids[i]
        scored = []
        for j in range(i):
            src = sess_ids[j]
            key = f"{src}->{dst}"
            if key in cache:
                dep = cache[key]
            else:
                dep = _llm_dep(client, model, text_of[src], text_of[dst])
                cache[key] = dep
                n_call += 1
            if dep >= min_dep:
                scored.append((dep, src))
        scored.sort(key=lambda x: (-x[0], x[1]))
        for dep, src in scored[:max(1, edge_topk)]:
            edges.append({"src": src, "dst": dst, "type": _type_of(dep),
                          "similarity": round(float(dep), 4), "llm_dep": round(float(dep), 4)})

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  LLM 调用 {n_call} 次；建边 {len(edges)} 条（入边 top-{edge_topk}, min_dep={min_dep}）")
    return edges


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/datasets/locomo10.json")
    ap.add_argument("--conv", type=int, default=0)
    ap.add_argument("--out", default="data/locomo_conv0_llmedge.jsonl")
    ap.add_argument("--cache", default="data/cache/locomo_llm_edges_conv0.json")
    ap.add_argument("--model", default="qwen-plus")
    ap.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--edge-topk", type=int, default=EDGE_TOPK)
    ap.add_argument("--min-dep", type=float, default=0.3)
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(".env")
    except Exception:
        pass
    api_key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not api_key:
        print("FATAL: 缺 DASHSCOPE_API_KEY（需在 .env 里配置）")
        return 1
    try:
        from openai import OpenAI
    except ImportError:
        print("FATAL: 缺 openai SDK")
        return 1
    client = OpenAI(api_key=api_key, base_url=args.base_url)

    data = load_locomo(Path(args.src))
    conv = data[args.conv]
    w = build_world(conv, args.conv, edge_topk=args.edge_topk)

    print(f"conv{args.conv}: session={len(w['session_ids'])} 记忆={len(w['corpus'])} "
          f"Jaccard边={len(w['edges'])}")
    pairs = len(w["session_ids"]) * (len(w["session_ids"]) - 1) // 2
    print(f"待判定 session 对 = {pairs}")

    edges = build_llm_edges(w, client, args.model, Path(args.cache),
                            edge_topk=args.edge_topk, min_dep=args.min_dep)

    # 复用 build_episodes 的格式，只替换 edges
    from .locomo_adapter import build_episodes
    eps = build_episodes(conv, args.conv, edge_topk=args.edge_topk)
    for ep in eps:
        ep["edges"] = edges
        ep["graph_provenance"] = f"llm_dep_edges(model={args.model}, topk={args.edge_topk}, min_dep={args.min_dep})"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ep in eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
    print(f"OK -> {out} ({len(eps)} episodes)")

    # 与 Jaccard 边的重合度（诊断用）
    jac = {(e["src"], e["dst"]) for e in w["edges"]}
    new = {(e["src"], e["dst"]) for e in edges}
    print(f"与 Jaccard 边重合 {len(jac & new)}/{len(new)} "
          f"（Jaccard 总数 {len(jac)}）→ 重合率 {len(jac & new) / max(1, len(new)):.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
