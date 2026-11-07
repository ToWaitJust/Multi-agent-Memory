"""反馈 bandit 回路（M3 多轮版：源级效用学习）。

机制（02 v3.0 §5.2/§5.8 身份B）：reward ±1 按**源（owner_agent）**聚合做 EMA，
得到每个源的效用估计 u[s]∈[-1,1]，喂回打分层作源偏置——多轮累积效应的载体。
E3/E4 已证：条件化/反馈是多轮累积效应，单轮评估原理上测不出（旧实证 D-048）。

参数出生证明（02 §5.8 H2）：
- eta（EMA 步长）：身份 D 设计常量（0.3，敏感性分析留论文级；γ 可学习位预留）。
- 初始效用 u0=0：身份 D（无先验，等价"不偏不倚"）。
- 本模块不做任何 LLM 调用，reward 由调用方给（真实系统=使用反馈，实验=GT 模拟）。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from scheduler.models import MemoryItem, ScheduleDecision  # noqa: E402


class FeedbackLoop:
    """记录型回路（保留，向后兼容）：记录 (入选源, reward)。"""

    def __init__(self):
        self.history: List[Tuple[List[str], int]] = []

    def update(self, decision: ScheduleDecision, reward: int) -> None:
        self.history.append((list(decision.selected_sources), reward))

    def stats(self) -> dict:
        if not self.history:
            return {"n": 0}
        pos = sum(1 for _, r in self.history if r > 0)
        return {"n": len(self.history), "positive_ratio": pos / len(self.history)}


class SourceBandit:
    """源级效用 bandit：u[s] ← (1-eta)·u[s] + eta·r_s。

    r_s = 该源本轮被披露条目的 reward 均值（±1）。
    效用经 bias(u) = beta_fb·u 加进 source_conf（scale 同 [0,1] 偏置量级）。

    ⚠️ 粒度边界（2026-11-06 链路实测确立，与 E6#4 source_conf 教训同构）：
    源级偏置对**同 owner 内部排序零杠杆**（同源内 score = p·常数）——
    它只能重排跨源顺序。GT 与干扰项同源的场景（真实语料实测如此），
    源级反馈动不了 recall@K；此时必须用 ItemBandit（条目级）。
    """

    def __init__(self, eta: float = 0.3, beta_fb: float = 0.2):
        self.eta = eta              # 身份 D
        self.beta_fb = beta_fb      # 身份 D（反馈偏置强度，γ 可学习位预留）
        self.u: Dict[str, float] = {}
        self.n_updates = 0
        self.history: List[Dict] = []

    def update(self, rewards_by_source: Dict[str, float]) -> None:
        """rewards_by_source: {owner: 本轮该源披露条目的 reward 均值}。"""
        for s, r in rewards_by_source.items():
            old = self.u.get(s, 0.0)
            self.u[s] = (1 - self.eta) * old + self.eta * float(r)
            self.history.append({"owner": s, "r": float(r), "u": self.u[s]})
        self.n_updates += 1

    def bias_map(self) -> Dict[str, float]:
        """喂回打分层：{owner: beta_fb·u}，与 source_conf 同尺度相加。"""
        return {s: self.beta_fb * u for s, u in self.u.items()}

    def stats(self) -> dict:
        return {"n_updates": self.n_updates, "n_sources": len(self.u),
                "u_top": max(self.u.items(), key=lambda kv: kv[1]) if self.u else None}


class ItemBandit:
    """条目级效用 bandit：u[m] ← (1-eta)·u[m] + eta·r_m，bias = beta_fb·u 直接加分。

    依据：偏置的粒度必须与要改变的决策粒度一致（源级对同源内部零杠杆，
    见 SourceBandit 粒度边界注记）。多轮累积效应的正确载体：
    「被证明有用的记忆，下次更容易被披露」。

    奖励泛化（credit assignment by similarity，2026-11-06 新增）：
    纯利用反馈只能奖励**已披露**条目——没进 top-K 的 GT 项永远拿不到 +1、
    永远爬不上来（探索-利用缺口，链路实测确立）。泛化机制：条目 m 拿到
    奖励 r 时，按 embedding 近邻把折扣信用传给 top-nbr 个邻居：
        u[n] ← (1-eta)·u[n] + eta·r·cos(n,m)·prop
    语义相似的 GT 项随被命中邻居一起升值——这就是「可学习路由=泛化」的
    最小实现，也调用方无需额外披露成本（探索成本为 0）。
    neighbors: {mem_id: [(nbr_id, cos), ...]}（调用方预计算，None=关闭泛化）。
    跨主题泄漏与语义门控（2026-11-07，机制发现④驱动，02 §5.6 定稿）：
    u EMA 天级累积 → 上一主题攒的信用在语义无关的新主题查询上越权应用
    （实测：复访 +0.063 但首访 −0.067，净效应归零）。修法 = 偏置应用处
    语义门控：u 存储时附带**来源查询锚**（被奖励那轮的 query embedding），
    bias_map 时乘门控 g = 1[cos(当前查询锚, 来源锚) ≥ tau]——信用只在
    语义同域内生效，保留天级累积初衷（同主题下 u 仍长期有效）。
    gate_tau=None → 旧行为（无门控）；tau 身份 C（标定量：扫 {0.3,0.5,0.7}
    取「首访泄漏 CI 含 0 且复访增益保留过半」的保守端，标定依据落盘）。
    """

    def __init__(self, eta: float = 0.3, beta_fb: float = 0.3,
                 neighbors: Optional[Dict[str, List[Tuple[str, float]]]] = None,
                 n_nbr: int = 5, prop: float = 0.5,
                 gate_tau: Optional[float] = None):
        self.eta = eta              # 身份 D
        self.beta_fb = beta_fb      # 身份 D（γ 可学习位预留；直接加分不缩放）
        self.neighbors = neighbors  # 泛化图（身份 C：由真实 embedding 标定）
        self.n_nbr = n_nbr          # 身份 D
        self.prop = prop            # 身份 D（信用折扣）
        self.gate_tau = gate_tau    # 身份 C（语义门控阈值；None=关）
        self.u: Dict[str, float] = {}
        self.src_anchor: Dict[str, object] = {}   # mem_id -> 来源查询锚
        self.n_updates = 0

    def update(self, rewards: Dict[str, float], anchor=None) -> None:
        """rewards: {mem_id: reward}；anchor = 本轮查询锚（embedding 向量）。
        直接更新 + 近邻信用传播；邻居信用与被奖励条目同源同锚（同轮同主题）。"""
        for mid, r in rewards.items():
            old = self.u.get(mid, 0.0)
            self.u[mid] = (1 - self.eta) * old + self.eta * float(r)
            if anchor is not None:
                self.src_anchor[mid] = anchor
            # 泛化：信用按相似度折扣传给近邻（只传正奖励，负奖励不外溢）
            if self.neighbors and float(r) > 0:
                for nbr, cosv in self.neighbors.get(mid, [])[: self.n_nbr]:
                    g = float(r) * float(cosv) * self.prop
                    if g <= 0:
                        continue
                    old_n = self.u.get(nbr, 0.0)
                    self.u[nbr] = (1 - self.eta) * old_n + self.eta * g
                    if anchor is not None:
                        self.src_anchor[nbr] = anchor
        self.n_updates += 1

    def bias_map(self, query_anchor=None) -> Dict[str, float]:
        """{mem_id: beta_fb·u}；query_anchor 给定且 gate_tau 开启时按
        cos(查询锚, 来源锚)≥tau 门控（信用不越主题域）。"""
        gated = (query_anchor is not None and self.gate_tau is not None
                 and self.gate_tau > 0)
        out = {}
        for m, u in self.u.items():
            if gated:
                sa = self.src_anchor.get(m)
                if sa is None:
                    continue   # 无来源锚（旧数据）：门控下不加偏置（保守）
                a = np.asarray(sa, np.float32)
                q = np.asarray(query_anchor, np.float32)
                cosv = float(a.dot(q) / (np.linalg.norm(a) * np.linalg.norm(q) + 1e-12))
                if cosv < self.gate_tau:
                    continue
            out[m] = self.beta_fb * u
        return out

    def stats(self) -> dict:
        top = max(self.u.items(), key=lambda kv: kv[1]) if self.u else None
        return {"n_updates": self.n_updates, "n_items": len(self.u),
                "u_max": top[1] if top else 0.0,
                "generalized": self.neighbors is not None,
                "gate_tau": self.gate_tau}
