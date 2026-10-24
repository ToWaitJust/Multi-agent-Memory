"""共享记忆池：1 实体池 + N 视图（owner_agent 倒排）。

纪律（旧工程）：
- 物理单池 ≠ 逻辑单源；源 = agent 稳定逻辑源（配额载体）。
- 视图是**同一批 MemoryItem 对象的引用**，不复制内容（保证池与视图一致）。
- 范围内召回用精确余弦（infra.vector_index.exact_cosine），不用全池 faiss。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from .models import MemoryItem


class SharedMemoryPool:
    def __init__(self) -> None:
        self._items: Dict[str, MemoryItem] = {}        # 实体池：mem_id -> item
        self._by_owner: Dict[str, List[str]] = {}      # N 视图：owner_agent -> [mem_id]

    def add(self, item: MemoryItem) -> None:
        if item.mem_id in self._items:
            raise ValueError(f"duplicate mem_id: {item.mem_id}")
        self._items[item.mem_id] = item
        self._by_owner.setdefault(item.owner_agent, []).append(item.mem_id)

    def add_batch(self, items: Iterable[MemoryItem]) -> None:
        for it in items:
            self.add(it)

    def get(self, mem_id: str) -> Optional[MemoryItem]:
        return self._items.get(mem_id)

    def by_owner(self, agent_id: str) -> List[MemoryItem]:
        """某 agent 源的全部记忆（视图，返回实体池同一对象）。"""
        return [self._items[mid] for mid in self._by_owner.get(agent_id, [])]

    def fetch(self, source_agent_ids: Iterable[str]) -> List[MemoryItem]:
        """从多个源 agent 取记忆，跨源去重，保持稳定顺序。"""
        seen: set = set()
        out: List[MemoryItem] = []
        for aid in source_agent_ids:
            for mid in self._by_owner.get(aid, []):
                if mid not in seen:
                    seen.add(mid)
                    out.append(self._items[mid])
        return out

    def agents(self) -> List[str]:
        return list(self._by_owner.keys())

    def all_items(self) -> List[MemoryItem]:
        return list(self._items.values())

    def view_sizes(self) -> Dict[str, int]:
        return {a: len(ids) for a, ids in self._by_owner.items()}

    def __len__(self) -> int:
        return len(self._items)
