"""D-082 回归：enabled_dims 必须在 coordinator 重组 final 时真正生效。

背景：attention.full（MultiHeadAttentionMemoryScorer）没有 score_batch，
coordinator.schedule 走 else 分支（line 205-215）。该分支原先把 scorer 已按
enabled_dims 掩码的 final 丢弃，改用「完整权重 × 原始子分」重算 total 并覆盖 final，
导致禁用任意维度（如 [time]）在 attention.full 主路径下完全无效（与基线逐位相同）。

本测试用 time 是唯一区分维度的合成夹具：两条记忆语义完全一致、仅时间戳不同。
- 全开：time 应区分近/旧记忆（recent 的 final 更高）。
- 禁用 [time]：两条记忆 final 应相等（语义一致则无区分）。
若 bug 存在，第二条断言会失败（time 仍被计入）。
"""
import numpy as np

from srtp_memory.attention import MemoryCandidate
from srtp_memory.config import SchedulingConfig
from srtp_memory.middleware import MemorySchedulingMiddleware


def _build_mid(tmp_path):
    mid = MemorySchedulingMiddleware(
        config=SchedulingConfig(retriever_impl="retriever.bm25",
                                log_dir=str(tmp_path), run_id="td"),
        user_id="u_tu", session_id="sess_t",
        log_path=str(tmp_path / "s.jsonl"),
        resident_pool_path=str(tmp_path / "rp.jsonl"),
        shared_pool_path=str(tmp_path / "sp.json"),
        llm_prior_fn=lambda q: {"time": 0.25, "semantic": 0.35,
                                "frequency": 0.15, "task": 0.25},
    )
    emb = np.zeros(1024, dtype=np.float32)
    emb[0] = 1.0
    now = 100000.0
    # 两条记忆：语义完全相同（embedding 一致 + vector/bm25 归零），仅时间不同。
    # task_tag 一致、frequency 默认 0 → 只有 time 是区分维度。
    mid.resident_pool.upsert(MemoryCandidate(
        memory_id="m_recent", text="多智能体记忆共享调度研究", path="d/x.md",
        timestamp=now - 1 * 3600.0, task_tag="tech", user_id="u_tu",
        session_id="sess_t", embedding=emb.copy()))
    mid.resident_pool.upsert(MemoryCandidate(
        memory_id="m_old", text="多智能体记忆共享调度研究", path="d/y.md",
        timestamp=now - 1000 * 3600.0, task_tag="tech", user_id="u_tu",
        session_id="sess_t", embedding=emb.copy()))
    return mid, emb, now


def _finals(res):
    return {s["memory"].memory_id: s["score"]["final"] for s in res.scored}


def test_disabled_dims_time_mask_takes_effect(tmp_path):
    # 两次调度用**独立** middleware 实例，隔离 mark_access 对 frequency 维度的状态污染，
    # 保证两个 fixture 之间唯一的变量是 enabled_dims。
    mid_all, emb, now = _build_mid(tmp_path / "all")
    res_all = mid_all.schedule_once("多智能体记忆共享调度研究", query_emb=emb.copy(),
                                    task_tag="tech", now=now, enabled_dims=None)

    mid_nt, _, _ = _build_mid(tmp_path / "notime")
    res_notime = mid_nt.schedule_once(
        "多智能体记忆共享调度研究", query_emb=emb.copy(), task_tag="tech", now=now,
        enabled_dims={"semantic", "frequency", "task"})

    fa = _finals(res_all)
    ft = _finals(res_notime)

    # 两条记忆都应进入候选评分集
    assert "m_recent" in fa and "m_old" in fa, "两条记忆都应进入 scored"
    assert "m_recent" in ft and "m_old" in ft, "两条记忆都应进入 scored"

    # 全开：time 应区分近/旧记忆
    assert fa["m_recent"] > fa["m_old"], "time 维度应在全开时区分近/旧记忆"

    # 禁用 [time]：语义一致 → final 应相等（time 不再贡献任何区分）
    assert abs(ft["m_recent"] - ft["m_old"]) < 1e-9, \
        "禁用 [time] 后两条记忆 final 应相等（语义一致则无区分）—— 若失败说明掩码泄漏"
