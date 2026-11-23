"""记忆簇组织方式对比（D-092 L4）。

目标：回答「记忆簇怎么设计」——比较不同的**簇划分 + 激活**方式，看谁能用
**更少的激活簇覆盖更多的 relevant 记忆**（覆盖效率），并给出最终 recall/MRR。

⚠️ 第一版踩坑记录（已修正）
--------------------------
第一版错误地把 `collect()` 返回的候选集（已被召回/截断，约 20 条）拿来做"分簇激活"，
结果所有方案数值逐位相同 —— 因为在**已固定的候选集**上再划分，并集恒等于该候选集，
簇划分没有产生任何差异。
**教训：簇划分必须在「全池召回」之前生效，否则等于没做。**
修正版直接在**完整 corpus（约 495 条）**上分组、激活、再召回。

设计
----
- 簇方案（scheme）：
  - `graph`      ：cur_node 的**入边邻居**（现有默认选源，作基线）
  - `owner_node` ：按 topic 节点分簇（细粒度）
  - `agent_id`   ：按 agent 分簇（涂总建议：每个 agent 的记忆 = 一个源）
  - `task_tag`   ：按任务标签分簇
  - `operator`   ：按算子类型（semantic / structured）分簇
  - `global`     ：全池不设簇（可达性上界）
- 激活：按「簇内成员与 query 的语义相似度」的**均值**排序，取 top-m 个簇。
- 指标：**cand_hit**（可达性 / 根因①）、recall@3、MRR@3（可分性 / 根因②）。

用法
----
    python -m analysis.diag_cluster_design --dataset data/graph_dataset_agent.jsonl --n 12
    python -m analysis.diag_cluster_design --dataset data/graph_dataset_agent.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCHEMES = ["graph", "owner_node", "agent_id", "task_tag", "operator", "global"]
MS = [1, 2, 3, 5]


def _cos(a, b) -> float:
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def collect_full(ep: dict, cfg_path: Path, cache_dir: str,
                 warmup_n: int = 3) -> dict:
    """装配 middleware → 灌库 → warmup → 返回**全池**与 query 的语义相似度 + 元数据。

    与只取 res.scored 的区别：这里对**完整 corpus** 逐条算 query 相似度，
    以便把「选源/簇组织」这一环节真正纳入可达性评估。
    """
    from srtp_memory.config import SchedulingConfig
    from srtp_memory.condition import ConditionKey
    from srtp_memory.middleware import MemorySchedulingMiddleware

    cfg = SchedulingConfig.load(cfg_path)
    cfg.embedding_cache_dir = cache_dir
    cfg.budget.default_tier = "fast"
    cfg.graph.auto_link = False

    tmp = tempfile.mkdtemp()
    mid = MemorySchedulingMiddleware(
        config=cfg, user_id=ep["user_id"], session_id="s",
        resident_pool_path=os.path.join(tmp, "rp.jsonl"),
        shared_pool_path=os.path.join(tmp, "sp.json"),
        log_path=os.path.join(tmp, "m.jsonl"),
        graph_dir=os.path.join(tmp, "graph"),
    )
    for nd in ep["nodes"]:
        node = mid.graph.create_node(topic=nd["topic"], summary=nd["summary"],
                                     node_id=nd["node_id"])
        node.emb = mid.edge_builder.embed(f"{nd['topic']} {nd['summary']}")
    for ed in ep["edges"]:
        mid.graph.add_edge(ed["src"], ed["dst"], ed["type"],
                           evidence="dataset:ground_truth_graph")
    mid.graph.persist()

    for m in ep["corpus"]:
        mid.add_memory(text=m["text"], memory_id=m["memory_id"],
                       task_tag=m["task_tag"], node_id=m["owner_node"],
                       timestamp=m.get("timestamp"), persist=False)
    mid.resident_pool.persist()

    mid.use_node(ep["cur_node"])
    cond = ConditionKey.parse(f"{ep['user_id']}|{ep['scenario']}|{ep['business']}")
    ep_now = ep.get("now") or 0.0
    rel_set = set(ep["relevant"])

    for k, rid in enumerate(ep["relevant"][:max(1, warmup_n)], 1):
        txt = (by_id_cache(ep).get(rid) or {}).get("text")
        if txt:
            mid.schedule_once(txt, task_tag=ep["task_tag"], condition=cond,
                              now=ep_now - 3600.0 * k)

    q_emb = mid.edge_builder.embed(ep["query"])

    sims: dict[str, float] = {}
    meta: dict[str, dict] = {}
    for m in ep["corpus"]:
        e = mid.edge_builder.embed(m["text"])
        sims[m["memory_id"]] = _cos(q_emb, e)
        meta[m["memory_id"]] = {
            "owner_node": m.get("owner_node"),
            "agent_id": m.get("agent_id"),
            "task_tag": m.get("task_tag"),
            "operator": m.get("operator"),
            "timestamp": m.get("timestamp"),
        }

    return {
        "episode_id": ep["episode_id"],
        "scene": ep.get("scene"),
        "cur_agent": ep.get("cur_agent"),
        "sims": sims,
        "meta": meta,
        "rel": sorted(rel_set),
    }


def by_id_cache(ep: dict) -> dict:
    return {m["memory_id"]: m for m in ep["corpus"]}


def _key_of(meta: dict, scheme: str) -> str:
    # graph 方案同样按 owner_node 分组，再在激活阶段把组过滤为「入边邻居」，
    # 以此正确模拟现有默认选源（沿入边、depth=1）。
    if scheme in ("owner_node", "graph"):
        return f"on:{meta.get('owner_node')}"
    if scheme == "agent_id":
        return f"ag:{meta.get('agent_id')}"
    if scheme == "task_tag":
        return f"tg:{meta.get('task_tag')}"
    if scheme == "operator":
        return f"op:{meta.get('operator')}"
    return "global:all"


def evaluate(ep: dict, data: dict, scheme: str, m: int, k: int = 3) -> dict:
    """按 scheme 分簇 → 激活 top-m 簇 → 候选并集 → 按语义取 top-k → 指标。"""
    sims, meta = data["sims"], data["meta"]
    rel_ids = set(data["rel"])
    if not rel_ids:
        return {"empty": True}

    groups: dict[str, list[str]] = defaultdict(list)
    for mid, mt in meta.items():
        groups[_key_of(mt, scheme)].append(mid)

    if scheme == "graph":
        nb = _neighbors(ep)
        active = [g for g in groups if g.startswith("on:") and g[3:] in nb]
        if not active:
            active = list(groups.keys())
    elif scheme == "global":
        active = list(groups.keys())
    else:
        def cs(g):
            return statistics.mean(sims[x] for x in groups[g])
        active = sorted(groups.keys(), key=cs, reverse=True)[:m]

    cand = []
    for g in active:
        cand.extend(groups[g])

    cand_ids = set(cand)
    cand_hit = len(rel_ids & cand_ids) / len(rel_ids)

    cand.sort(key=lambda x: -sims[x])
    top = cand[:k]
    hit = sum(1 for x in top if x in rel_ids)
    recall = hit / len(rel_ids)

    mrr = 0.0
    for i, x in enumerate(top, 1):
        if x in rel_ids:
            mrr = 1.0 / i
            break

    return {
        "episode_id": data["episode_id"],
        "scene": data["scene"],
        "scheme": scheme,
        "m": m,
        "n_rel": len(rel_ids),
        "n_cand": len(cand),
        "cand_hit": round(cand_hit, 4),
        "recall": round(recall, 4),
        "mrr": round(mrr, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="记忆簇组织方式对比")
    ap.add_argument("--dataset", default="data/graph_dataset_agent.jsonl")
    ap.add_argument("--group", default="graph_g4")
    ap.add_argument("--n", type=int, default=0, help="只跑前 n 条（0=全部）")
    ap.add_argument("--cache-dir", default="data/embed_cache")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", default="cluster_design.json")
    args = ap.parse_args()

    eps = [json.loads(l) for l in open(ROOT / args.dataset, encoding="utf-8") if l.strip()]
    if args.n:
        eps = eps[: args.n]

    cfg_path = ROOT / "config" / "ablation" / f"{args.group}.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"配置不存在: {cfg_path}")

    # 缓存 key 必须包含样本数：否则小样本冒烟写下的缓存会被后续"全量"跑复用，
    # 得到看似全量、实为 n=12 的假结果（缓存污染坑）。
    suffix = "n%d" % args.n if args.n else "all"
    cache_file = ROOT / "data" / "runs" / f"d092_full_sims_{suffix}.json"
    if cache_file.exists():
        print(f"[cache] 复用全池相似度: {cache_file}")
        all_data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        all_data = []
        for i, ep in enumerate(eps, 1):
            try:
                all_data.append(collect_full(ep, cfg_path, args.cache_dir))
            except Exception as e:
                all_data.append({"episode_id": ep.get("episode_id"),
                                 "scene": ep.get("scene"),
                                 "error": f"{type(e).__name__}: {e}"})
            if i % 10 == 0 or i == len(eps):
                print(f"[{i}/{len(eps)}] ...", flush=True)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(all_data, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    ok = [d for d in all_data if "error" not in d and d.get("sims")]
    print(f"\n可用 episode: {len(ok)} / {len(all_data)}")

    rows_out = []
    for scheme in SCHEMES:
        for m in (MS if scheme not in ("graph", "global") else [0]):
            per = [evaluate(ep, d, scheme, m, args.k)
                   for ep, d in zip(eps[:len(ok)], ok)]
            per = [p for p in per if not p.get("empty")]
            if not per:
                continue
            rows_out.append({
                "scheme": scheme,
                "m": "all" if scheme in ("graph", "global") else m,
                "n_ep": len(per),
                "cand_hit": round(statistics.mean(p["cand_hit"] for p in per), 4),
                "recall": round(statistics.mean(p["recall"] for p in per), 4),
                "mrr": round(statistics.mean(p["mrr"] for p in per), 4),
                "n_cand_avg": round(statistics.mean(p["n_cand"] for p in per), 1),
            })

    print("\n=== 记忆簇组织方式对比（全池召回，K=3）===")
    print(f"  {'方案':12s} {'激活簇m':>7s} {'cand_hit':>9s} {'recall':>8s} "
          f"{'MRR':>8s} {'平均候选':>9s}")
    for r in rows_out:
        print(f"  {r['scheme']:12s} {str(r['m']):>7s} {r['cand_hit']:9.4f} "
              f"{r['recall']:8.4f} {r['mrr']:8.4f} {r['n_cand_avg']:9.1f}")

    out_dir = ROOT / "data" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out
    out_path.write_text(json.dumps({"config": vars(args), "rows": rows_out},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n留档: {out_path}")
    return 0


def _neighbors(ep: dict) -> set[str]:
    cur = ep.get("cur_node")
    return {ed.get("src") for ed in ep.get("edges", []) if ed.get("dst") == cur}


if __name__ == "__main__":
    raise SystemExit(main())
