"""权重可学习性诊断（D-092 L3）。

在**固定召回（候选集）**的前提下，只改变四维打分权重 w，看排序指标（MRR@K / recall@K）
能提升多少、学到的权重是否跨划分稳定。

设计要点
--------
1. 复用一次 schedule_once 的候选集与四维分数，**离线重排**：
   - 避免重复 embedding 开销；
   - 干净隔离「权重」这一个变量的贡献（召回/选源保持不变）。
2. 对比三组权重：
   - BASE    ：固定默认权重（DEFAULT_WEIGHTS），作为基线；
   - SIMPLEX ：非负、和 = 1（Dirichlet 采样 + 坐标上升）；
   - FREE    ：自由实数（可含负值 → 能学到「抑制有害维度」）。
3. train / val 随机划分，重复 R 次，报告 val 指标均值 ± 标准差（稳定性）。

用法
----
    # 全量
    python -m analysis.diag_weight_learnability --dataset data/graph_dataset_agent.jsonl

    # 小样本冒烟
    python -m analysis.diag_weight_learnability --dataset data/graph_dataset_agent.jsonl --n 8 --repeats 3
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIMS = ["time", "semantic", "frequency", "task"]
DEFAULT_WEIGHTS = {"time": 0.25, "semantic": 0.35, "frequency": 0.15, "task": 0.25}


def collect(ep: dict, cfg_path: Path, cache_dir: str, warmup_n: int = 3) -> dict:
    """装配 middleware → 灌库 → warmup → 调度一次，返回原始四维分与标签。

    返回的 `rows` 中每项含：memory_id, via_source, 四维分, is_rel。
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

    by_id = {m["memory_id"]: m for m in ep["corpus"]}
    rel_set = set(ep["relevant"])

    for k, rid in enumerate(ep["relevant"][:max(1, warmup_n)], 1):
        txt = (by_id.get(rid) or {}).get("text")
        if txt:
            mid.schedule_once(txt, task_tag=ep["task_tag"], condition=cond,
                              now=ep_now - 3600.0 * k)

    res = mid.schedule_once(ep["query"], task_tag=ep["task_tag"],
                            condition=cond, now=ep_now)

    rows = []
    for item in res.scored:
        sc = item["score"]
        rows.append({
            "mid": item["memory"].memory_id,
            "src": item.get("via_source"),
            "time": float(sc.get("time", 0.0)),
            "semantic": float(sc.get("semantic", 0.0)),
            "frequency": float(sc.get("frequency", 0.0)),
            "task": float(sc.get("task", 0.0)),
            "is_rel": item["memory"].memory_id in rel_set,
        })

    src_scores = {k: round(v, 4) for k, v in res.src_scores.items()}
    return {
        "episode_id": ep["episode_id"],
        "scene": ep.get("scene"),
        "cur_agent": ep.get("cur_agent"),
        "n_rel": len(rel_set),
        "src_scores": src_scores,
        "rows": rows,
    }


def score_rows(rows: list[dict], w: dict) -> list[tuple[float, dict]]:
    """按权重 w 给候选打分，返回降序 [(final, row)]。"""
    out = []
    for r in rows:
        fin = sum(w[d] * r[d] for d in DIMS)
        out.append((fin, r))
    out.sort(key=lambda t: -t[0])
    return out


def mrr_at_k(rows: list[dict], w: dict, k: int = 3) -> float:
    ranked = score_rows(rows, w)
    for i, (_fin, r) in enumerate(ranked[:k], 1):
        if r["is_rel"]:
            return 1.0 / i
    return 0.0


def recall_at_k(rows: list[dict], w: dict, k: int = 3) -> float:
    ranked = score_rows(rows, w)
    hit = sum(1 for _f, r in ranked[:k] if r["is_rel"])
    total = sum(1 for r in rows if r["is_rel"])
    return hit / total if total else 0.0


def random_search(eps_data: list[dict], space: str, n_iter: int = 200,
                  seed: int = 42) -> dict:
    """在指定参数空间里随机搜索最优权重（最大化 train MRR@3）。"""
    rng = random.Random(seed)
    best_w, best_score = None, -1.0
    for _ in range(n_iter):
        if space == "simplex":
            xs = [rng.random() ** 1.0 for _ in DIMS]
            s = sum(xs) or 1.0
            w = {d: x / s for d, x in zip(DIMS, xs)}
        else:  # free
            w = {d: rng.uniform(-1.0, 1.0) for d in DIMS}
        sc = statistics.mean(mrr_at_k(e["rows"], w) for e in eps_data)
        if sc > best_score:
            best_score, best_w = sc, w
    return {"w": best_w, "train_mrr": best_score}


def main() -> int:
    ap = argparse.ArgumentParser(description="权重可学习性诊断")
    ap.add_argument("--dataset", default="data/graph_dataset_agent.jsonl")
    ap.add_argument("--group", default="graph_g4")
    ap.add_argument("--n", type=int, default=0, help="只跑前 n 条（0=全部）")
    ap.add_argument("--cache-dir", default="data/embed_cache")
    ap.add_argument("--repeats", type=int, default=10, help="train/val 划分重复次数")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", default="weight_learnability.json")
    args = ap.parse_args()

    eps = [json.loads(l) for l in open(ROOT / args.dataset, encoding="utf-8") if l.strip()]
    if args.n:
        eps = eps[: args.n]

    cfg_path = ROOT / "config" / "ablation" / f"{args.group}.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"配置不存在: {cfg_path}")

    cache_file = ROOT / "data" / "runs" / "d092_ep_scores.json"
    if cache_file.exists():
        print(f"[cache] 复用已采集的 episode 分数: {cache_file}")
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        data = []
        for i, ep in enumerate(eps, 1):
            try:
                data.append(collect(ep, cfg_path, args.cache_dir))
            except Exception as e:
                data.append({"episode_id": ep.get("episode_id"),
                             "scene": ep.get("scene"),
                             "error": f"{type(e).__name__}: {e}"})
            if i % 10 == 0 or i == len(eps):
                print(f"[{i}/{len(eps)}] ...", flush=True)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    ok = [e for e in data if "error" not in e and e.get("rows")]
    print(f"\n可用 episode: {len(ok)} / {len(data)}")

    rng = random.Random(1234)
    records = {"BASE": [], "SIMPLEX": [], "FREE": []}
    learned_ws = []

    n = len(ok)
    if n < 4:
        raise SystemExit("样本太少，无法做 train/val 划分")

    for r in range(args.repeats):
        idx = list(range(n))
        rng.shuffle(idx)
        cut = max(1, int(n * 0.6))
        tr = [ok[i] for i in idx[:cut]]
        va = [ok[i] for i in idx[cut:]]
        if not va:
            va = tr

        base_mrr = statistics.mean(mrr_at_k(e["rows"], DEFAULT_WEIGHTS, args.k) for e in va)
        base_rec = statistics.mean(recall_at_k(e["rows"], DEFAULT_WEIGHTS, args.k) for e in va)
        records["BASE"].append((base_mrr, base_rec))

        best_sp = random_search(tr, "simplex", n_iter=200, seed=100 + r)
        sp_mrr = statistics.mean(mrr_at_k(e["rows"], best_sp["w"], args.k) for e in va)
        sp_rec = statistics.mean(recall_at_k(e["rows"], best_sp["w"], args.k) for e in va)
        records["SIMPLEX"].append((sp_mrr, sp_rec))

        best_fr = random_search(tr, "free", n_iter=200, seed=200 + r)
        fr_mrr = statistics.mean(mrr_at_k(e["rows"], best_fr["w"], args.k) for e in va)
        fr_rec = statistics.mean(recall_at_k(e["rows"], best_fr["w"], args.k) for e in va)
        records["FREE"].append((fr_mrr, fr_rec))

        learned_ws.append({"repeat": r, "simplex": best_sp["w"], "free": best_fr["w"]})

    def _sum(pairs):
        m = [p[0] for p in pairs]
        rc = [p[1] for p in pairs]
        return {
            "mrr_mean": round(statistics.mean(m), 4),
            "mrr_std": round(statistics.stdev(m), 4) if len(m) > 1 else 0.0,
            "recall_mean": round(statistics.mean(rc), 4),
            "recall_std": round(statistics.stdev(rc), 4) if len(rc) > 1 else 0.0,
        }

    summary = {k: _sum(v) for k, v in records.items()}
    result = {"config": {"group": args.group, "dataset": args.dataset,
                         "n_ep": len(ok), "repeats": args.repeats, "k": args.k},
              "summary": summary, "learned_weights": learned_ws}

    out_dir = ROOT / "data" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                      encoding="utf-8")

    print("\n=== 权重可学习性（val，K=3，R=%d 次划分）===" % args.repeats)
    print(f"  {'组':12s} {'MRR 均值':>10s} {'MRR std':>9s} "
          f"{'recall 均值':>12s} {'recall std':>11s}")
    for k in ["BASE", "SIMPLEX", "FREE"]:
        s = summary[k]
        print(f"  {k:12s} {s['mrr_mean']:10.4f} {s['mrr_std']:9.4f} "
              f"{s['recall_mean']:12.4f} {s['recall_std']:11.4f}")
    print("\n  各次划分学到的权重（FREE）：")
    for lw in learned_ws[:5]:
        print("    ", {d: round(v, 3) for d, v in lw["free"].items()})
    print(f"\n留档: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
