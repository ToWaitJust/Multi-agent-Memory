"""反馈 bandit 回路（占位，M3 接真实回路）。

reward ±1，一步更新，只调条件化维（旧实证）。当前为记录型占位，不修改权重，
待 M3 接入真实反馈学习（RL/bandit 更新 condition_emb 或 MLP 条件分支）。
"""
from __future__ import annotations

import os
import sys
from typing import List, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from scheduler.models import ScheduleDecision  # noqa: E402


class FeedbackLoop:
    def __init__(self):
        self.history: List[Tuple[List[str], int]] = []

    def update(self, decision: ScheduleDecision, reward: int) -> None:
        """记录 (入选源, reward)；真实更新在 M3。"""
        self.history.append((list(decision.selected_sources), reward))

    def stats(self) -> dict:
        if not self.history:
            return {"n": 0}
        pos = sum(1 for _, r in self.history if r > 0)
        return {"n": len(self.history), "positive_ratio": pos / len(self.history)}
