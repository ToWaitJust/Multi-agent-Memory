"""W-010 路线 A：`weight_fusion_when_prior_absent` 的语义与默认值保护。

这三条测试锁死三件事，防止后续改动把历史实验口径悄悄改掉：

1. **默认仍是 `constant`** —— 不写这个字段的配置必须和 D-001~D-084 的行为逐位一致。
2. `learnable` 在**没有真实先验**时直出可学习输出（不做常量融合）。
3. 有**真实先验**时，`learnable` 仍然按 α/β 融合 —— 它只改「没有先验」这一种情形。
"""
import numpy as np
import pytest

from srtp_memory.condition import ConditionKey
from srtp_memory.config import SchedulingConfig
from srtp_memory.weights import DEFAULT_WEIGHTS, HybridWeightCalculator

COND = ConditionKey(user_id="u", scenario_id="s", business_id="b")


def _q(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=1024).astype(np.float32)


def test_default_config_keeps_constant_fusion():
    """默认配置必须保持历史行为（constant），否则所有旧实验口径失效。"""
    assert SchedulingConfig().weight_fusion_when_prior_absent == "constant"


def test_invalid_fusion_value_rejected():
    with pytest.raises(ValueError):
        HybridWeightCalculator(fusion_when_prior_absent="something-else")


def test_learnable_returns_student_when_prior_absent():
    """没有真先验 + learnable → 输出等于可学习输出本身（不做常量融合）。"""
    w = HybridWeightCalculator(fusion_when_prior_absent="learnable")
    w.set_prior(dict(DEFAULT_WEIGHTS), real=False)   # fast 档的降级常量
    q = _q()
    out = w.calculate(q, COND)
    student = w._learnable_forward(q, COND)
    assert out == pytest.approx(student, abs=1e-9)


def test_constant_keeps_blending_when_prior_absent():
    """默认 constant：即使先验是降级常量，也按 α/β 融合（历史行为）。"""
    w = HybridWeightCalculator(alpha=0.6, beta=0.4, fusion_when_prior_absent="constant")
    w.set_prior(dict(DEFAULT_WEIGHTS), real=False)
    q = _q()
    out = w.calculate(q, COND)
    student = w._learnable_forward(q, COND)
    expected = {d: 0.6 * DEFAULT_WEIGHTS[d] + 0.4 * student[d] for d in DEFAULT_WEIGHTS}
    s = sum(expected.values())
    assert out == pytest.approx({k: v / s for k, v in expected.items()}, abs=1e-9)


def test_learnable_still_blends_with_real_prior():
    """有真实先验时 learnable 不改变 α/β 融合语义。"""
    prior = {"time": 0.4, "semantic": 0.2, "frequency": 0.1, "task": 0.3}
    w = HybridWeightCalculator(alpha=0.6, beta=0.4, fusion_when_prior_absent="learnable")
    w.set_prior(prior, real=True)
    q = _q(1)
    out = w.calculate(q, COND)
    student = w._learnable_forward(q, COND)
    expected = {d: 0.6 * prior[d] + 0.4 * student[d] for d in prior}
    s = sum(expected.values())
    assert out == pytest.approx({k: v / s for k, v in expected.items()}, abs=1e-9)


def test_learnable_amplitude_exceeds_constant():
    """机制级回归：learnable 的学生比值跨度必须大于 constant 融合后的跨度。

    这是 W-010 的核心归因（0.72 → 0.28），用两个不同 query 的比值跨度衡量。
    """
    w_c = HybridWeightCalculator(alpha=0.6, beta=0.4, fusion_when_prior_absent="constant")
    w_l = HybridWeightCalculator(alpha=0.6, beta=0.4, fusion_when_prior_absent="learnable")
    for w in (w_c, w_l):
        w.set_prior(dict(DEFAULT_WEIGHTS), real=False)

    ratios_c, ratios_l = [], []
    for seed in range(6):
        q = _q(seed)
        rc = w_c.calculate(q, COND)
        rl = w_l.calculate(q, COND)
        ratios_c.append(rc["semantic"] / max(rc["time"], 1e-9))
        ratios_l.append(rl["semantic"] / max(rl["time"], 1e-9))
    spread_c = max(ratios_c) - min(ratios_c)
    spread_l = max(ratios_l) - min(ratios_l)
    assert spread_l > spread_c, f"learnable 跨度 {spread_l:.4f} 未超过 constant {spread_c:.4f}"
