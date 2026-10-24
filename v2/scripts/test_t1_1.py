"""T1.1 验收自测：fork_rng 逐位一致 + embedding 落盘缓存命中。

运行：
  E:/dev-tools/envs/srtp-memory/Scripts/python.exe v2/scripts/test_t1_1.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))


def test_fork_rng_deterministic():
    from infra.rng import fork_rng

    def make():
        with fork_rng(42):
            return torch.nn.Linear(8, 8).weight.detach().clone()

    w1, w2 = make(), make()
    assert torch.equal(w1, w2), "fork_rng(42) 两次应逐位一致"

    # 外部 RNG 不被 fork 污染
    torch.manual_seed(0)
    a = torch.rand(4)                 # seed0 流第 1 个
    with fork_rng(42):
        _ = torch.rand(4)             # fork 内播种 42 取数
    b = torch.rand(4)                 # fork 退出后应回到"取了第 1 个之后"的状态
    torch.manual_seed(0)
    _ = torch.rand(4)                 # 重建 seed0 流：第 1 个
    expected = torch.rand(4)          # 第 2 个
    assert torch.equal(b, expected), "fork_rng 退出后应恢复外部 RNG 流"

    print("[PASS] fork_rng 逐位一致 + 外部 RNG 隔离")


def test_embedding_cache():
    from infra.embedding import DashScopeEmbedder

    tmp = tempfile.mkdtemp(prefix="emb_test_")
    try:
        emb = DashScopeEmbedder(dim=16, cache_dir=tmp)
        calls = {"n": 0}

        def fake(texts):
            calls["n"] += 1
            return np.arange(len(texts) * 16, dtype=np.float32).reshape(len(texts), 16)

        emb._call_api = fake  # monkeypatch，避免真调 API

        v1 = emb.embed(["hello", "world"])
        assert calls["n"] == 1, "首次应 miss -> 调 API 一次"
        assert emb.stats() == {"hits": 0, "misses": 2}

        v2 = emb.embed(["hello", "world"])
        assert calls["n"] == 1, "第二次应全 hit -> 不再调 API"
        assert emb.stats() == {"hits": 2, "misses": 2}
        assert np.array_equal(v1, v2), "缓存命中向量应逐位一致"

        print("[PASS] embedding 落盘缓存命中 + 逐位一致")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_fork_rng_deterministic()
    test_embedding_cache()
    print("=== T1.1 自测全部通过 ===")
