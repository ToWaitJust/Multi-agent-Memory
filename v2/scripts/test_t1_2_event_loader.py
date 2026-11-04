"""T1.2 验收自测：Super-agent 领域对象 -> 共享记忆池的三层映射。

覆盖：
  1) 三层映射完整（Trigger->MemoryItem / Thread·Ticket->GraphNode / Subscription·Correlation->GraphEdge）
  2) 幂等（同一 Trigger 重复输入只产生一条记忆，对齐官方「接受两次只生成一个 Ticket」）
  3) 多对多订阅 + Correlation 只加上下文不路由
  4) 决策 3 定稿：边界是给定前置条件（硬约束过滤），不是被优化输出
  5) 第 6 场景 long_horizon：程序化 GT、三类干扰、跨月跨度

运行：
  E:/dev-tools/envs/srtp-memory/Scripts/python.exe v2/scripts/test_t1_2_event_loader.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

from harness.event_loader import (  # noqa: E402
    CorrelationRecord, SubscriptionRecord, ThreadRecord, TicketRecord,
    TriggerRecord, build_mapping, hard_filter, make_long_horizon_episode,
)


def _fixture():
    triggers = [
        TriggerRecord("t1", ["T0"], "alice", "fact", "config A selected", 100.0),
        TriggerRecord("t2", ["T0", "T1"], "bob", "review_comment",
                      "switch to plan B", 200.0),
        TriggerRecord("t3", ["T1"], "ci-bot", "ci_result", "build failed", 300.0,
                      privacy_flag=True),
    ]
    threads = [ThreadRecord("T0", "topic-A", "github", 90.0),
               ThreadRecord("T1", "topic-B", "github", 95.0)]
    tickets = [TicketRecord("K0", "worker-0", ["T0"]),
               TicketRecord("K1", "worker-1", ["T1"])]
    subs = [SubscriptionRecord("K0", "T0"),
            SubscriptionRecord("K0", "T1"),   # 一个 Ticket 订阅多个 Thread
            SubscriptionRecord("K1", "T1")]   # 一个 Thread 被多个 Ticket 订阅
    corrs = [CorrelationRecord("T0", "T1", "t2")]  # t2 同时属于 T0/T1
    return triggers, threads, tickets, subs, corrs


def test_three_layer_mapping():
    trs, ths, tks, subs, corrs = _fixture()
    r = build_mapping(trs, ths, tks, subs, corrs)

    # Trigger -> MemoryItem
    assert len(r.pool) == 3, f"3 triggers -> 3 memories, got {len(r.pool)}"
    assert r.pool.get("trg:t1").owner_agent == "worker-0"
    assert r.pool.get("trg:t2").dependencies == ["thr:T0", "thr:T1"]

    # Thread / Ticket -> GraphNode
    ids = r.node_ids()
    assert {"thr:T0", "thr:T1", "tkt:K0", "tkt:K1"} <= ids

    # Subscription / Correlation -> GraphEdge（强度静态）
    sub_edges = [e for e in r.edges if e.etype == "subscribes"]
    ref_edges = [e for e in r.edges if e.etype == "references"]
    assert len(sub_edges) == 3 and len(ref_edges) == 1
    assert all(e.strength == 0.9 for e in sub_edges)
    assert all(e.strength == 0.5 for e in ref_edges)

    assert r.diagnostics["n_memories"] == 3
    print("[PASS] 三层映射完整（Trigger/Thread/Ticket -> 节点与边）")


def test_idempotence():
    trs, ths, tks, subs, corrs = _fixture()
    dup = trs + [trs[0]]  # 同一 Trigger 再喂一次
    r = build_mapping(dup, ths, tks, subs, corrs)
    assert len(r.pool) == 3, "重复 Trigger 不应产生第二条记忆"
    assert r.diagnostics["n_duplicate_triggers"] == 1
    print("[PASS] 幂等（Trigger 接受两次只生成一个 Ticket 的语义）")


def test_many_to_many_and_correlation_no_routing():
    trs, ths, tks, subs, corrs = _fixture()
    r = build_mapping(trs, ths, tks, subs, corrs)
    # T1 同时被 K0/K1 订阅 -> t2 有 2 个 owner，如实记录而非捏造单一归属
    assert r.diagnostics["n_multi_owner_triggers"] >= 1
    # Correlation 只加上下文：生成 references 边，但不新增 subscribes 边
    assert len([e for e in r.edges if e.etype == "subscribes"]) == 3
    print("[PASS] 多对多订阅 + Correlation 只加上下文不路由")


def test_decision3_boundary_is_precondition():
    trs, ths, tks, subs, corrs = _fixture()
    r = build_mapping(trs, ths, tks, subs, corrs)
    # 边界是给定前置条件：映射照常入池并标记，由 hard_filter 过滤，不进打分
    assert r.pool.get("trg:t3").privacy_flag is True
    kept = hard_filter(r.pool.all_items())
    assert len(kept) == 2 and all(not m.privacy_flag for m in kept)
    assert r.diagnostics["owner_is_precondition"] is True
    assert r.diagnostics["sqlite_adapter"] == "NOT_IMPLEMENTED"  # 诚实标注
    print("[PASS] 决策 3 定稿：边界为给定前置条件（硬过滤），非被优化输出")


def test_long_horizon_episode():
    ep = make_long_horizon_episode(seed=42)
    assert ep["scene"] == "long_horizon"
    assert ep["gt_is_programmatic"] is True
    assert ep["K"] == 5 and len(ep["gt"]) == 5          # K ≈ |relevant|
    assert ep["n_distractors"] == {"stale": 8, "conflict": 4, "low_importance": 6}
    assert ep["span_days"] == 90.0                       # 跨月
    assert ep["qctx"].task_stage == "long_horizon"
    assert len(ep["mapping"].pool) == 23                 # 5 GT + 18 干扰
    assert len(ep["mapping"].edges) >= 7                 # 6 订阅 + 1 多对多 + 1 关联
    # GT 必须真实存在于池中
    assert all(ep["mapping"].pool.get(mid) is not None for mid in ep["gt"])
    # 不同 seed 可复现且逐位一致（fork_rng 隔离）
    ep2 = make_long_horizon_episode(seed=42)
    assert ep2["gt"] == ep["gt"]
    assert ep2["diagnostics"] == ep["diagnostics"]
    print("[PASS] long_horizon：程序化 GT + 三类干扰 + 跨月 + 可复现")


if __name__ == "__main__":
    test_three_layer_mapping()
    test_idempotence()
    test_many_to_many_and_correlation_no_routing()
    test_decision3_boundary_is_precondition()
    test_long_horizon_episode()
    print("=== T1.2 三层映射自测全部通过 ===")
