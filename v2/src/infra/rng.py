"""随机源隔离与播种（D-066 硬纪律）。

旧工程真凶：_ConditionedMLP 建 nn.Linear 未播种，吃 torch 全局 RNG
→ 跨进程权重不同 → top-K 翻转。修法：DEFAULT_MLP_SEED=42 + fork_rng() 隔离。

本模块保证：所有随机源显式播种；fork_rng 上下文管理器 save/restore
torch + numpy + random 三者的 RNG state，使确定性链路跨进程逐位可复现，
且不污染外部 RNG 流。
"""
from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import torch

DEFAULT_MLP_SEED = 42


def seed_all(seed: int = DEFAULT_MLP_SEED) -> None:
    """一次性播种 torch / numpy / random 三大随机源。"""
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)


@contextmanager
def fork_rng(seed: int = DEFAULT_MLP_SEED, device: str = "cpu") -> Iterator[None]:
    """隔离 RNG：进入时播种，退出时恢复原 state。

    用法:
        with fork_rng(42):
            w = torch.nn.Linear(8, 8).weight   # 权重确定，且不影响外部 RNG
    """
    torch_state = torch.random.get_rng_state()
    np_state = np.random.get_state()
    py_state = random.getstate()
    try:
        torch.manual_seed(seed)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed % (2 ** 32))
        random.seed(seed)
        yield
    finally:
        torch.random.set_rng_state(torch_state)
        np.random.set_state(np_state)
        random.setstate(py_state)
