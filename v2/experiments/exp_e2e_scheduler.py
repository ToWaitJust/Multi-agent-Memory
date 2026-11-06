"""端到端对比：full / relevance-only(纯语义RAG) / structured(我们的四阶段)。

场景：long_horizon（跨月长程，官方 8.1 主要瓶颈，挂 H5/H3）。
- mock embedder：确定性、零 API 依赖，验证 pipeline 可跑通 + 可复现。
- --real：接真实 DashScope text-embedding-v4（落盘缓存，复现旧工程真实 embedding 纪律）。

证据等级 = 机制演示级（合成数据 + 代理打分），**不进论文 Results**；
仅用于验证「四阶段调度器在真实 pipeline 下可跑通并产生可解释结果」，
并把 D5「自适应 μ 优于固定」的结论从实验脚本落到真实模块。

用法：
    python v2/experiments/exp_e2e_scheduler.py            # mock
    python v2/experiments/exp_e2e_scheduler.py --real     # 真实 embedding
    python v2/experiments/exp_e2e_scheduler.py --seeds 10
"""
from __future__ import annotations

import argparse
import os
import sys
import zlib
from pathlib import Path
from typing import List, Set

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]  # v2/
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from infra.rng import fork_rng  # noqa: E402
from scheduler.models import QueryContext  # noqa: E402
from scheduler.shared_pool import SharedMemoryPool  # noqa: E402
from scheduler.graph import MemoryGraph  # noqa: E402
from scheduler.source_selector import SourceSelector  # noqa: E402
from scheduler.scorer import HybridScorer  # noqa: E402
from scheduler.budget import BudgetController  # noqa: E402
from scheduler.coordinator import MemoryScheduler  # noqa: E402
from scheduler.config import LAMBDA_DEFAULT  # noqa: E402
from harness import gt_generator as gt  # noqa: E402
from harness.event_loader import make_long_horizon_episode  # noqa: E402


class MockEmbedder:
    def __init__(self, dim: int = 16, seed: int = 0):
        self.dim = dim
        self.seed = seed

    def embed_one(self, text: str) -> np.ndarray:
        # 稳定种子：内置 hash() 对 str 每进程加盐（PYTHONHASHSEED），跨进程不可复现
        # —— D-066 同类事故，改 zlib.crc32（文本级稳定，D-066 播种纪律）
        with fork_rng(zlib.crc32(text.encode("utf-8"))):
            return np.random.randn(self.dim).astype(np.float32)

    def embed(self, texts):
        return np.stack([self.embed_one(t) for t in texts])


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 2)


def _fill_embeddings(pool: SharedMemoryPool, embedder) -> None:
    for m in pool.all_items():
        if m.embedding is None:
            m.embedding = embedder.embed_one(m.content)


def take_until_budget(ordered_ids: List[str], pool: SharedMemoryPool,
                      budget: int) -> List[str]:
    out, used = [], 0
    for mid in ordered_ids:
        cost = approx_tokens(pool.get(mid).content)
        if used + cost <= budget:
            out.append(mid)
            used += cost
    return out


def strategy_full(mapping) -> List[str]:
    return [m.mem_id for m in mapping.pool.all_items() if not m.privacy_flag]


def strategy_relevance(mapping, qctx, embedder) -> List[str]:
    q = np.asarray(embedder.embed_one(qctx.query), np.float32)
    items = [m for m in mapping.pool.all_items() if not m.privacy_flag]
    scored = []
    for m in items:
        a = np.asarray(m.embedding, np.float32)
        s = float(a.dot(q) / (np.linalg.norm(a) * np.linalg.norm(q) + 1e-12))
        scored.append((m.mem_id, s))
    scored.sort(key=lambda x: -x[1])
    return take_until_budget([mid for mid, _ in scored], mapping.pool, qctx.budget)


def strategy_structured(mapping, qctx, embedder, lam=LAMBDA_DEFAULT) -> List[str]:
    graph = MemoryGraph(mapping.nodes, mapping.edges, embedder=embedder)
    sched = MemoryScheduler(mapping.pool, graph, embedder,
                            HybridScorer(),
                            SourceSelector(graph, lam=lam), BudgetController())
    dec = sched.schedule(qctx)
    return dec.injection_order


def run_once(embedder, seed: int, real: bool, lam=LAMBDA_DEFAULT):
    ep = make_long_horizon_episode(seed=seed, span_days=90.0, n_relevant=5)
    mapping = ep["mapping"]
    _fill_embeddings(mapping.pool, embedder)
    # budget 用 token 单位（覆盖 episode 里的 memory 个数单位），保证能放若干项
    qctx = QueryContext(query=ep["qctx"].query, agent_role=ep["qctx"].agent_role,
                        task_stage="long_horizon", budget=200,
                        node_id=ep["qctx"].node_id)
    gt_set = gt.build_gt_from_episode(ep)
    K = ep["K"]
    full = strategy_full(mapping)
    rel = strategy_relevance(mapping, qctx, embedder)
    struct = strategy_structured(mapping, qctx, embedder, lam=lam)
    return {
        "full": gt.evaluate(full, gt_set, K),
        "rel": gt.evaluate(rel, gt_set, K),
        "struct": gt.evaluate(struct, gt_set, K),
        "K": K,
    }


def _summarize(rows, tag=""):
    print(f"\n=== long_horizon 端到端对比 {tag} (seeds={len(rows)}) ===")
    for name in ("full", "rel", "struct"):
        rec = float(np.mean([r[name]["recall"] for r in rows]))
        mrr = float(np.mean([r[name]["mrr"] for r in rows]))
        ndcg = float(np.mean([r[name]["ndcg"] for r in rows]))
        ceil = float(np.mean([r[name]["ceiling"] for r in rows]))
        print(f"  {name:8s} recall={rec:.4f}  mrr={mrr:.4f}  ndcg={ndcg:.4f}  ceiling={ceil:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="接真实 DashScope embedding")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lam", type=float, default=None,
                    help="覆盖选源 λ（默认用 config.LAMBDA_DEFAULT）；"
                         "用于 E6#1 重标定扫描 {0,0.3,0.7}")
    args = ap.parse_args()
    lam = args.lam if args.lam is not None else LAMBDA_DEFAULT

    if args.real:
        from infra.embedding import DashScopeEmbedder
        embedder = DashScopeEmbedder()
        print("[embedder] real DashScope, cache-first")
    else:
        embedder = MockEmbedder(dim=16, seed=0)
        print("[embedder] mock (deterministic, no API)")

    rows = []
    for s in range(args.seeds):
        rows.append(run_once(embedder, 42 + s, args.real, lam=lam))

    _summarize(rows, tag=f"(λ={lam})")
    print("\n诚实边界：合成数据 + 代理打分；证据等级=机制演示级，不进论文 Results。")
    print("目的：验证四阶段调度器在真实 pipeline 可跑通 + D5 自适应μ结论已工程化落地。")


if __name__ == "__main__":
    main()
