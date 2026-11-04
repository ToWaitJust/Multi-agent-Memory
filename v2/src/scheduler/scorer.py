"""Stage B 混合权重打分：α·LLM先验 + β·MLP（可学习路由主轴）。

α=0.6 / β=0.4 锁死不可学（旧实证）；MLP 蒸馏目标 = LLM 先验（MSE）。
MLP 未训练时诚实退化：仅 α·prior（不捏造"已 work"），训练接口留好（M3-M5 接真实 GT）。
headless 下 LLM 先验用确定性代理（item 与 query 余弦），真实系统替换为 LLM 调用。
"""
from __future__ import annotations

import os
import sys
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from scheduler.config import ALPHA, BETA, CONDITION_EMB_DIM, EMBED_DIM  # noqa: E402
from scheduler.models import MemoryItem, QueryContext  # noqa: E402
from infra.rng import DEFAULT_MLP_SEED, fork_rng  # noqa: E402


def default_llm_prior(item: MemoryItem, qctx: QueryContext, query_emb=None) -> float:
    """headless 确定性代理：item 与 query 的余弦（无 LLM 调用）。"""
    if query_emb is None or item.embedding is None:
        return 0.0
    a = np.asarray(item.embedding, np.float32)
    b = np.asarray(query_emb, np.float32)
    return float(a.dot(b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class _ConditionedMLP(nn.Module):
    """条件化 MLP（复刻旧工程）：拼接 item_emb + condition_emb，输出标量。
    权重由 fork_rng(DEFAULT_MLP_SEED) 固定 → 跨进程逐位可复现（D-066）。
    """

    def __init__(self, dim: int = EMBED_DIM, cond_dim: int = CONDITION_EMB_DIM):
        super().__init__()
        with fork_rng(DEFAULT_MLP_SEED):
            self.net = nn.Sequential(
                nn.Linear(dim + cond_dim, 64), nn.ReLU(),
                nn.Linear(64, 32), nn.ReLU(),
                nn.Linear(32, 1),
            )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class HybridScorer:
    def __init__(self, alpha: float = ALPHA, beta: float = BETA,
                 mlp: Optional[nn.Module] = None,
                 llm_prior_fn: Callable = default_llm_prior):
        self.alpha = alpha
        self.beta = beta
        self.mlp = mlp
        self.llm_prior_fn = llm_prior_fn
        self._query_emb = None
        self._source_conf: Dict[str, float] = {}   # owner_agent -> 源置信度（源级路由偏置）

    def set_query(self, query_emb) -> None:
        self._query_emb = query_emb

    def set_source_conf(self, conf_map: Dict[str, float]) -> None:
        """注入源置信度（coordinator 按候选源与 query 的语义匹配度计算）。
        对应 D5 验证的「源偏置」机制 + RCR-Router 角色路由主轴。"""
        self._source_conf = conf_map

    def score(self, item: MemoryItem, qctx: QueryContext) -> float:
        prior = self.llm_prior_fn(item, qctx, self._query_emb)
        # E6#4 修正：源置信度只放大「自身也相关」的项，不当作全局广播
        # （修复 E5#4：agent-max 余弦广播给同源干扰项 → 挤出相关项）。
        # prior 已落在 [-1,1]，clip 到 [0,1] 保证放大器非负。
        src_term = self._source_conf.get(item.owner_agent, 0.0) * max(prior, 0.0)
        if self.mlp is None or qctx.condition_emb is None:
            # β 路径退化：未提供可学习分支或条件 → α·prior + β·(源置信度×自身相关)
            return self.alpha * prior + self.beta * src_term
        with fork_rng(DEFAULT_MLP_SEED):
            x = torch.cat([
                torch.as_tensor(np.asarray(item.embedding, np.float32)),
                torch.as_tensor(np.asarray(qctx.condition_emb, np.float32)),
            ])
            mlp_out = float(self.mlp(x.unsqueeze(0)).item())
        mlp_out = 1.0 / (1.0 + np.exp(-mlp_out))  # 压到 [0,1] 近似先验尺度
        return self.alpha * prior + self.beta * mlp_out

    # ---- M3-M5 训练接口（占位，当前不调用）----
    def fit(self, pairs, epochs: int = 1):
        """pairs: [(item_emb, condition_emb, target_prior)]；蒸馏目标 = LLM 先验。"""
        raise NotImplementedError("MLP 训练在 M3-M5 接真实 GT 后实现")
