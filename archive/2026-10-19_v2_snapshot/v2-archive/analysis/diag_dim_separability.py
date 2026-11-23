"""逐维度可分性诊断（D-092）。

第一性验证：在谈「可学习权重」之前，先确认每个维度对 relevant 记忆到底有没有可分信号。

背景与动机（承接历史结论，仅作假设来源，不作论证依据）：
  - 既有观察：某些维度在合成集上疑似零贡献；某些保护性阈值曾出现退化。
  - 因此本脚本要用**真实数据**直接量化：在候选集内，单维排序能否把 relevant 排到前面。

方法（对每个 episode）：
  1. 装配 middleware → 灌 node / edge / corpus → persist
  2. warmup：用 relevant 的前若干条做历史访问（模拟持久化 agent 的累积，
     使 frequency / time 维有信号可依）
  3. schedule_once(query) → res.scored（候选集）
  4. 对每条候选标 is_rel（memory_id ∈ relevant）
  5. 报告两层，刻意分离两个可能的失败根因：
     - **可达性**：relevant 有多少进了候选（召回截断 → 根因①）
     - **可分性**：进了候选后，该维单独排序的能力 AUC / Cohen's d（排序质量 → 根因②）
  6. 按 scene 分层汇总

输出：stdout 汇总 + 落盘 data/runs/<--out>（默认 dim_separability.json）

用法
----
    # 全量
    python -m analysis.diag_dim_separability --dataset data/graph_dataset_agent.jsonl

    # 小样本冒烟
    python -m analysis.diag_dim_separability --dataset data/graph_dataset_agent.jsonl --n 8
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
DIMS = ["time", "semantic", "frequency", "task"]


def _auc(scores: list[float], labels: list[int]) -> float:
    """单维排序把 relevant 排前面的能力（Mann-Whitney U / rank-sum）。并列用平均秩。

    AUC=1 完美区分；0.5 等同随机；<0.5 反向（该维不仅无用甚至有害）。
    """
    n = len(scores)
    if n == 0:
        return float("nan")
    # 升序赋秩（最小值秩=1，最大值秩=n），使标准 Mann-Whitney U 成立：
    # AUC = (R1 - n1(n1+1)/2) / (n1*n0) = P(score_relevant > score_nonrelevant)
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(scores[order[j + 1]] - scores[order[i]]) < 1e-12:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    n1 = sum(1 for lab in labels if lab == 1)
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    s = sum(r for r, lab in zip(ranks, labels) if lab == 1)
    return (s - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def _cohen_d(a: list[float], b: list[float]) -> float:
    """效应量：relevant 组 vs non-relevant 组在该维上的标准化均值差（pooled sd）。"""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    ma, mb = statistics.mean(a), statistics.mean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    na, nb = len(a), len(b)
    pooled = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    if pooled <= 0:
        return 0.0
    return (ma - mb) / math.sqrt(pooled)


def run_one(ep: dict, cfg_path: Path, cache_dir: str, warmup_n: int = 3,
            no_warmup: bool = False) -> dict:
    """装配 middleware → 灌库 →（可选 warmup）→ 调度一次，返回可分性明细。"""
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

    by_id = {m["memory_id"]: m for m in ep["corpus"]}
    rel_set = set(ep["relevant"])

    if not no_warmup:
        for k, rid in enumerate(ep["relevant"][:max(1, warmup_n)], 1):
            txt = (by_id.get(rid) or {}).get("text")
            if txt:
                mid.schedule_once(txt, task_tag=ep["task_tag"], condition=cond,
                                  now=ep_now - 3600.0 * k)

    res = mid.schedule_once(ep["query"], task_tag=ep["task_tag"], condition=cond,
                            now=ep_now)

    labels: list[int] = []
    per_dim: dict[str, list[float]] = {d: [] for d in DIMS}
    for item in res.scored:
        sc = item["score"]
        labels.append(1 if item["memory"].memory_id in rel_set else 0)
        for d in DIMS:
            per_dim[d].append(float(sc.get(d, 0.0)))

    in_cand = sum(labels)
    cand_hit = in_cand / len(rel_set) if rel_set else float("nan")

    out: dict = {
        "episode_id": ep["episode_id"],
        "scene": ep.get("scene"),
        "cur_agent": ep.get("cur_agent"),
        "n_rel": len(rel_set),
        "n_cand": len(res.scored),
        "in_cand": in_cand,
        "cand_hit": round(cand_hit, 4) if cand_hit == cand_hit else None,
    }
    for d in DIMS:
        rel_v = [v for v, lab in zip(per_dim[d], labels) if lab == 1]
        non_v = [v for v, lab in zip(per_dim[d], labels) if lab == 0]
        auc = _auc(per_dim[d], labels)
        dd = _cohen_d(rel_v, non_v)
        out[d] = {
            "auc": round(auc, 4) if auc == auc else None,
            "d": round(dd, 4) if dd == dd else None,
            "mean_rel": round(statistics.mean(rel_v), 4) if rel_v else None,
            "mean_non": round(statistics.mean(non_v), 4) if non_v else None,
            "n_unique": len(set(round(x, 6) for x in per_dim[d])),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="逐维度可分性诊断")
    ap.add_argument("--dataset", default="data/graph_dataset_agent.jsonl")
    ap.add_argument("--group", default="graph_g4")
    ap.add_argument("--n", type=int, default=0, help="只跑前 n 条（0=全部）")
    ap.add_argument("--cache-dir", default="data/embed_cache")
    ap.add_argument("--out", default="dim_separability.json")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    eps = [json.loads(l) for l in open(ROOT / args.dataset, encoding="utf-8") if l.strip()]
    if args.n:
        eps = eps[: args.n]

    cfg_path = ROOT / "config" / "ablation" / f"{args.group}.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"配置不存在: {cfg_path}")

    rows = []
    for i, ep in enumerate(eps, 1):
        try:
            rows.append(run_one(ep, cfg_path, args.cache_dir, no_warmup=args.no_warmup))
        except Exception as e:  # 单条失败不中断整体
            rows.append({"episode_id": ep.get("episode_id"), "scene": ep.get("scene"),
                         "error": f"{type(e).__name__}: {e}"})
        if i % 10 == 0 or i == len(eps):
            print(f"[{i}/{len(eps)}] ...", flush=True)

    def _mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 4) if xs else None

    def _agg(sel: list[dict]) -> dict:
        agg: dict = {"n_ep": len(sel), "cand_hit": _mean([r.get("cand_hit") for r in sel])}
        for d in DIMS:
            agg[d] = {
                "auc": _mean([r.get(d, {}).get("auc") for r in sel]),
                "d": _mean([r.get(d, {}).get("d") for r in sel]),
            }
        return agg

    ok = [r for r in rows if "error" not in r]
    scenes: dict[str, list[dict]] = defaultdict(list)
    for r in ok:
        scenes[str(r.get("scene"))].append(r)

    summary = {"overall": _agg(ok)}
    for s, sel in sorted(scenes.items()):
        summary[s] = _agg(sel)

    result = {"config": {"group": args.group, "dataset": args.dataset,
                         "n_ep": len(eps), "warmup": not args.no_warmup},
              "summary": summary, "rows": rows}

    out_dir = ROOT / "data" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    print("\n=== 逐维度可分性汇总（AUC / Cohen's d）===")
    print(f"  {'分组':12s} {'n':>4s} {'cand_hit':>9s} "
          + "".join(f"{d:>15s}" for d in DIMS))
    for key in ["overall"] + [k for k in summary if k != "overall"]:
        s = summary[key]
        cells = "".join(
            f"{(str(s[d]['auc']) + '/' + str(s[d]['d'])):>15s}" for d in DIMS)
        print(f"  {key:12s} {s['n_ep']:4d} {str(s['cand_hit']):>9s} {cells}")
    print("\n  AUC: 1.0=完美区分 relevant 与 non-relevant；0.5=随机；<0.5=反向")
    print(f"\n留档: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
