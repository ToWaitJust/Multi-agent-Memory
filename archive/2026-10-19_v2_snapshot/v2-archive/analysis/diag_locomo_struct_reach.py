"""D-071 预研：LoCoMo 上「真结构边」能否比 Jaccard 更好地覆盖相关源。

背景（D-069 决定性对照）：
    λ=0 时**关掉图邻域反而更好**（0.4000 > 0.3839）→ LoCoMo 当前的边没有正贡献。
    根因：边是用 **Jaccard 词面重叠**建的，只编码"内容相似"；而 λ=0 的纯语义
    是同一信号的更强版本 → 图退化成语义检索的劣质副本，还占着 source_topk 名额。

本脚本要回答：换成**真结构**邻接（时序相邻 / 实体共现 / 二者并集），
    相关源落在 depth-1 邻域内的比例能到多少？

判定标准（沿用 D-052 的口径）：
    Jaccard top-3 覆盖 32.3%；语义 top-3 67.7% / top-5 80.6%。
    真结构若显著高于 Jaccard，才值得投入改造建边。

用法：
    python -m analysis.diag_locomo_struct_reach --dataset data/locomo_conv0.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

STOP = set("""a an the and or but if then than that this these those is are was were be been being
have has had do does did will would can could should may might must of in on at to for with from
by as it its it's i you he she they we my your his her their our me him them us about into over
after before when where why how what which who whom there here so no not yes all any some more most
very just also been s t don现在""".split())

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'\-]+|\d+")


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in TOKEN_RE.findall(text or "") if t.lower() not in STOP}


def _entities(text: str) -> set[str]:
    """粗抽实体：句首/非句首的**大写开头**词（英文专名），排除纯停顿词。

    LoCoMo 的 observation 里人名、地名、作品名基本都是大写开头，
    这是低成本且有明确语义的"跨 session 结构锚点"（同一个人在多个 session 被提到）。
    """
    out = set()
    for w in re.findall(r"\b[A-Z][a-zA-Z'\-]{2,}\b", text or ""):
        lw = w.lower()
        if lw in STOP:
            continue
        out.add(lw)
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/locomo_conv0.jsonl")
    ap.add_argument("--topk", type=int, default=3, help="邻域大小（每种策略各取 top-k）")
    ap.add_argument("--show", type=int, default=0, help="打印前 N 条细节")
    args = ap.parse_args()

    eps = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not eps:
        print("empty dataset")
        return 1

    # conv0 的所有 episode 共享同一份 nodes/edges/corpus（适配器设计如此），取第一份
    nodes = eps[0]["nodes"]
    edges = eps[0]["edges"]
    corpus = eps[0]["corpus"]
    order = [n["node_id"] for n in nodes]                       # 时序序（已按 session 序号排）
    idx = {nid: i for i, nid in enumerate(order)}

    # 节点 → 词集合 / 实体集合
    toks: dict[str, set[str]] = defaultdict(set)
    ents: dict[str, set[str]] = defaultdict(set)
    for c in corpus:
        nid = c.get("owner_node", "")
        toks[nid] |= _tokens(c.get("text", ""))
        ents[nid] |= _entities(c.get("text", ""))

    # 现有（Jaccard）入边邻域
    jac_in: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        jac_in[e["dst"]].append(e["src"])

    n_multi = 0
    hit = Counter()
    tot = 0
    hit_by_scene: dict[str, Counter] = defaultdict(Counter)
    tot_by_scene: Counter = Counter()
    details = []

    for ep in eps:
        cur = ep["cur_node"]
        rel_src = [s for s in ep.get("relevant_sources", []) if s != cur]
        if not rel_src:
            continue                                            # 相关源就是自己 → 无需跨源
        tot += 1
        scene = ep.get("scene", "?")
        tot_by_scene[scene] += 1
        if len(rel_src) > 1:
            n_multi += 1
        ci = idx.get(cur, -1)

        # --- 策略 1：Jaccard（现状） ---
        cand = [( _jaccard(toks[cur], toks[s]), s) for s in order if s != cur]
        cand.sort(key=lambda x: (-x[0], x[1]))
        nb_jac = {s for _v, s in cand[:args.topk]}

        # --- 策略 2：时序相邻（前后各 k/2，向上取整；越近越优先） ---
        k = args.topk
        nb_time = set()
        for d in range(1, (k // 2) + 2):
            if len(nb_time) >= k:
                break
            for j in (ci - d, ci + d):
                if 0 <= j < len(order) and order[j] != cur:
                    nb_time.add(order[j])
                    if len(nb_time) >= k:
                        break

        # --- 策略 3：实体共现 top-k ---
        cand_e = [(len(ents[cur] & ents[s]) / max(1, len(ents[cur] | ents[s])), s)
                  for s in order if s != cur]
        cand_e.sort(key=lambda x: (-x[0], x[1]))
        nb_ent = {s for v, s in cand_e[:args.topk] if v > 0}

        # --- 策略 4：时序 ∪ 实体 ---
        # ⚠️ 必须 sorted()：直接 list(set) 的顺序受 PYTHONHASHSEED 影响，
        #    切片取前 N 会跨进程抖动（D-074 实测同一数据集两次跑出 0.1842 / 0.2237）。
        nb_mix = sorted(nb_time) + [s for s in sorted(nb_ent) if s not in nb_time]
        nb_mix = set(nb_mix[:max(args.topk, len(nb_time))])

        # --- 策略 5：Jaccard ∪ 实体 ---
        nb_jac_ent = sorted(nb_jac) + [s for s in sorted(nb_ent) if s not in nb_jac]
        nb_jac_ent = set(nb_jac_ent[:max(args.topk, len(nb_jac))])

        for name, nb in (("jaccard", nb_jac), ("temporal", nb_time), ("entity", nb_ent),
                         ("temporal+entity", nb_mix), ("jaccard+entity", nb_jac_ent),
                         ("dataset_edges", set(ep.get("edges") and
                                               [e["src"] for e in ep["edges"] if e["dst"] == cur] or []))):
            ok = any(s in nb for s in rel_src)
            # 也统计"全中"（多源场景更有意义）
            okall = all(s in nb for s in rel_src)
            hit[name] += int(ok)
            hit_by_scene[scene][name] += int(ok)
            if name == "temporal+entity" and len(details) < args.show:
                details.append((ep["episode_id"], scene, cur, rel_src, sorted(nb)))

    print(f"dataset={args.dataset}  episodes={len(eps)}  需跨源样本={tot}  多源样本={n_multi}")
    print(f"节点={len(order)}  边={len(edges)}  邻域大小 top-{args.topk}")
    print()
    print(f"{'策略':<18}{'命中(任意源)':>14}{'覆盖率':>10}")
    for name in ("jaccard", "temporal", "entity", "temporal+entity", "jaccard+entity",
                 "dataset_edges"):
        r = hit[name] / tot if tot else 0.0
        print(f"{name:<18}{hit[name]:>14}{r:>10.4f}")

    if tot_by_scene:
        print()
        print("分场景覆盖率（命中任意源）")
        names = ("jaccard", "temporal", "entity", "temporal+entity", "jaccard+entity",
                 "dataset_edges")
        print(f"{'scene':<14}{'n':>5}" + "".join(f"{n:>18}" for n in names))
        for scene, n in sorted(tot_by_scene.items(), key=lambda x: -x[1]):
            row = "".join(f"{hit_by_scene[scene][nm] / n:>18.4f}" for nm in names)
            print(f"{scene:<14}{n:>5}{row}")

    for d in details:
        print()
        print(f"  {d[0]} [{d[1]}] cur={d[2]} rel={d[3]} nb={d[4]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
