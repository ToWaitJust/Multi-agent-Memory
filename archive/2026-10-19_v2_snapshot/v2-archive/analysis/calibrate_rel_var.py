"""D-067 标定 `graph.rel_var_threshold`。

背景：config.py 里该值注释写着「占位值，待附录 B 标定」，从未标定。
而它是 Stage A 的**退化判据**：源相关度（余弦）方差 < 阈值 → λ 强制置 1.0（纯静态）
→ 语义扩展补进来的候选（strength=0，只靠 relevance 竞争）永远排不进 top-k
→ 正确的机制在错误的阈值下完全失效（D-052 的 sem5 增益被吃掉）。

本脚本用真实数据给出方差分布与"不同阈值下的退化率"，据此选阈值。

用法：
  python -m analysis.calibrate_rel_var --n 60 [--group graph_g4_sem5]
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv_simple():
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def collect(group: str, n: int, dataset: str) -> list[float]:
    from srtp_memory.condition import ConditionKey
    from srtp_memory.config import SchedulingConfig
    from srtp_memory.middleware import MemorySchedulingMiddleware

    cfg = SchedulingConfig.load(ROOT / "config" / "ablation" / f"{group}.yaml")
    cfg.embedding_cache_dir = str(ROOT / "data" / "embed_cache")
    cfg.max_shared = 3
    cfg.top_k = 3
    cfg.budget.default_tier = "fast"
    cfg.graph.auto_link = False

    eps = []
    for line in (ROOT / dataset).read_text(encoding="utf-8").splitlines():
        if line.strip():
            eps.append(json.loads(line))
    eps = eps[:n]

    out = []
    for ep in eps:
        tmp = tempfile.mkdtemp()
        mid = MemorySchedulingMiddleware(
            config=cfg, user_id=ep["user_id"], session_id="s",
            resident_pool_path=os.path.join(tmp, "rp.jsonl"),
            shared_pool_path=os.path.join(tmp, "sp.json"),
            log_path=os.path.join(tmp, "m.jsonl"),
            graph_dir=os.path.join(tmp, "graph"))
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
        res = mid.schedule_once(ep["query"], task_tag=ep["task_tag"],
                                condition=cond, now=ep.get("now"))
        out.append(float((res.stage_a or {}).get("rel_var", 0.0)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="graph_g4_sem5")
    ap.add_argument("--dataset", default="data/locomo_conv0.jsonl")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()

    load_dotenv_simple()
    vs = collect(args.group, args.n, args.dataset)
    vs_sorted = sorted(vs)

    def q(p: float) -> float:
        if not vs_sorted:
            return 0.0
        i = min(len(vs_sorted) - 1, max(0, int(round(p * (len(vs_sorted) - 1)))))
        return vs_sorted[i]

    print(f"样本 {len(vs)} 条（group={args.group}）\n")
    print("源相关度方差 rel_var 分布：")
    for p, tag in [(0.0, "min"), (0.1, "p10"), (0.25, "p25"), (0.5, "p50"),
                   (0.75, "p75"), (0.9, "p90"), (1.0, "max")]:
        print(f"  {tag:<4} = {q(p):.6e}")

    print("\n不同阈值下的退化率（触发 → λ=1 纯静态）：")
    for thr in [0.02, 0.01, 0.005, 0.002, 0.001, 5e-4, 2e-4, 1e-4, 0.0]:
        rate = sum(1 for v in vs if v < thr) / max(1, len(vs))
        print(f"  thr={thr:<8} 退化率 = {rate:5.1%}")

    print("\n建议：阈值应落在「绝大多数样本不退化、但真正无区分度时仍退化」的位置。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
