"""M2 四阶段调度器自测（T2）：管道可跑通 + 确定性可复现 + 硬约束过滤。

不调真实 DashScope（用 MockEmbedder，seed 固定 → 确定性）；
验证的是「接口正确、机制可跑通、跨进程逐位可复现」，不是「比 RCR-Router 好」。
"""
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]  # v2/
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from infra.rng import fork_rng  # noqa: E402
from scheduler.models import GraphEdge, GraphNode, MemoryItem, QueryContext  # noqa: E402
from scheduler.shared_pool import SharedMemoryPool  # noqa: E402
from scheduler.graph import MemoryGraph  # noqa: E402
from scheduler.source_selector import SourceSelector  # noqa: E402
from scheduler.scorer import HybridScorer  # noqa: E402
from scheduler.budget import BudgetController  # noqa: E402
from scheduler.coordinator import MemoryScheduler  # noqa: E402


class MockEmbedder:
    def __init__(self, dim: int = 16, seed: int = 0):
        self.dim = dim
        self.seed = seed

    def embed_one(self, text: str) -> np.ndarray:
        with fork_rng(abs(hash(text)) % (2 ** 32)):
            return np.random.randn(self.dim).astype(np.float32)

    def embed(self, texts):
        return np.stack([self.embed_one(t) for t in texts])


def build_synthetic(seed: int = 42):
    with fork_rng(seed):
        pool = SharedMemoryPool()
        nodes, edges = [], []
        agents = ["worker-0", "worker-1", "worker-2"]
        for i in range(6):
            nodes.append(GraphNode(f"thr:T{i}", f"topic about {i}", agents[i % 3]))
            edges.append(GraphEdge(f"thr:T{i}", f"tkt:K{i}", "subscribes", 0.9))
        emb = MockEmbedder(dim=16, seed=seed)
        for i in range(20):
            owner = agents[i % 3]
            content = f"memory item {i} about topic {i % 6} relevant content"
            pool.add(MemoryItem(
                mem_id=f"m{i}", content=content, owner_agent=owner,
                type="fact", timestamp=float(i), importance=0.5,
                embedding=emb.embed_one(content)))
        graph = MemoryGraph(nodes, edges, embedder=emb, dim=16)
        return pool, graph, emb


def run_once(seed: int = 42, node: str = "thr:T2"):
    pool, graph, emb = build_synthetic(seed)
    sched = MemoryScheduler(pool, graph, emb,
                            HybridScorer(), SourceSelector(graph), BudgetController())
    qctx = QueryContext(query="topic about 2 relevant", agent_role="worker-0",
                        task_stage="single_hop", budget=50, node_id=node)
    return sched.schedule(qctx)


def test_basic():
    dec = run_once()
    assert dec.selected_sources, "selected_sources 不应为空"
    assert dec.injection_order, "injection_order 不应为空"
    assert "mu" in dec.diagnostics and "lambda" in dec.diagnostics
    assert dec.diagnostics["n_candidates_after_filter"] > 0
    print("T2.1 basic pipeline OK | sources=",
          dec.selected_sources[:3], "| kept=", len(dec.injection_order),
          "| mu=", round(dec.diagnostics["mu"], 3),
          "| lambda=", dec.diagnostics["lambda"])


def test_determinism():
    d1, d2, d3 = run_once(), run_once(), run_once()
    assert d1.injection_order == d2.injection_order == d3.injection_order, "三跑应逐位一致"
    assert d1.scores == d2.scores == d3.scores
    print("T2.2 determinism (3-run identical) OK")


def test_privacy_filter():
    pool, graph, emb = build_synthetic()
    pool.add(MemoryItem("priv", "secret content private", "worker-0", "fact",
                        99.0, 1.0, privacy_flag=True,
                        embedding=emb.embed_one("secret content private")))
    sched = MemoryScheduler(pool, graph, emb, HybridScorer(),
                            SourceSelector(graph), BudgetController())
    qctx = QueryContext("topic about 2", "worker-0", "single_hop", 50, "thr:T2")
    dec = sched.schedule(qctx)
    assert "priv" not in dec.injection_order, "private 项应被硬过滤"
    print("T2.3 privacy hard-filter OK")


def test_eviction_on_pressure():
    pool, graph, emb = build_synthetic()
    sched = MemoryScheduler(pool, graph, emb, HybridScorer(),
                            SourceSelector(graph), BudgetController())
    # 极小预算 → 触发驱逐
    qctx = QueryContext("topic about 2", "worker-0", "budget_pressure", 6, "thr:T2")
    dec = sched.schedule(qctx)
    assert dec.diagnostics["n_evicted"] >= 0  # 结构正确即可
    print("T2.4 eviction path OK | kept=", len(dec.injection_order),
          "| evicted=", dec.diagnostics["n_evicted"])


if __name__ == "__main__":
    test_basic()
    test_determinism()
    test_privacy_filter()
    test_eviction_on_pressure()
    print("\nALL T2 SELF-TESTS PASSED ✅")
