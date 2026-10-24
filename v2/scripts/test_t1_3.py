"""T1.3 验收：owner_agent 倒排正确 + 池与视图一致性 + fetch 跨源去重。

运行：
  E:/dev-tools/envs/srtp-memory/Scripts/python.exe v2/scripts/test_t1_3.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

from scheduler.models import MemoryItem
from scheduler.shared_pool import SharedMemoryPool


def test_pool():
    pool = SharedMemoryPool()
    items = [
        MemoryItem("m1", "c1", "agentA", "observation", 1.0, 0.5),
        MemoryItem("m2", "c2", "agentB", "observation", 2.0, 0.6),
        MemoryItem("m3", "c3", "agentA", "subtask_result", 3.0, 0.7),
        MemoryItem("m4", "c4", "agentC", "qa", 4.0, 0.8),
    ]
    pool.add_batch(items)
    assert len(pool) == 4

    # owner_agent 倒排正确
    assert {i.mem_id for i in pool.by_owner("agentA")} == {"m1", "m3"}
    assert {i.mem_id for i in pool.by_owner("agentB")} == {"m2"}
    assert pool.by_owner("agentX") == []

    # fetch 跨源去重（agentA 传两次不重复）
    got = pool.fetch(["agentA", "agentB", "agentA"])
    assert {i.mem_id for i in got} == {"m1", "m2", "m3"}

    # 池与视图一致性：视图返回实体池同一对象
    assert pool.get("m1") is pool.by_owner("agentA")[0]

    # 视图大小
    assert pool.view_sizes() == {"agentA": 2, "agentB": 1, "agentC": 1}

    # 重复 mem_id 应报错
    try:
        pool.add(items[0])
        raise SystemExit("duplicate mem_id 应抛 ValueError")
    except ValueError:
        pass

    print("[PASS] shared_pool 倒排正确 + 池视图一致性 + fetch 去重")


if __name__ == "__main__":
    test_pool()
    print("=== T1.3 自测通过 ===")
