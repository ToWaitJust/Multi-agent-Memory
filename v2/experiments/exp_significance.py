"""待办④：多场景种子扩展 + 配对 bootstrap 显著性检验。

扩展两轴：
1. **场景**：5 原生 query + 5 条 LLM 生成审计 query（gen-queries-v1 +
   necessity-v2 同尺 GT，gt_necessity_ext）→ 10 场景 × 2 访次 = 20 轮；
2. **种子**：主题访问顺序置换（会话内 bandit/graph 状态演化路径不同），
   S=10 个种子 × 4 臂 = 40 个会话。

显著性（主读数）：对比臂 vs static 的逐轮 recall 差（配对），跨 种子×轮
合并池做 paired bootstrap（B=10000，seed=42）——报均值差、95% CI、
单侧 p（P(boot mean ≤ 0)）。分首访/复访分层（机制只在复访轮有杠杆，
分层读数防混合稀释）。

复用 exp_multi_round.run_session：把扩展 query/GT 拼进全局（QUERIES 扩展 +
nec 合并），run_session 零改动（消融纪律：被测机制代码不动）。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import exp_real_exam
from exp_multi_round import run_session, necessity_gt, helpful_gt
from exp_real_exam import load
from gt_necessity import load_necessity_gt
from gt_necessity_ext import load_necessity_ext
from gen_queries import load_queries_ext

S_SEEDS = 10
B_BOOT = 10000
BOOT_SEED = 42


def paired_bootstrap(deltas, b=B_BOOT, seed=BOOT_SEED):
    """配对 bootstrap：deltas = 逐单位 (arm − static)。返回 (mean, lo95, hi95, p_le0)。"""
    d = np.asarray(deltas, np.float64)
    rng = np.random.default_rng(seed)
    n = len(d)
    means = np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, n)
        means[i] = d[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = float((means <= 0).mean())
    return float(d.mean()), float(lo), float(hi), p


def main():
    items, vecs, calib = load()
    # 全局扩展：query 与 GT 拼接（run_session 读全局 QUERIES）
    ext_q = load_queries_ext()
    ext_nec = load_necessity_ext()
    nec_main = load_necessity_gt()
    nec = {**nec_main}
    for qi_s, vs in ext_nec.items():
        nec[str(qi_s)] = vs
    exp_real_exam.QUERIES.extend(ext_q)
    n_total = len(exp_real_exam.QUERIES)
    print(f"[场景扩展] query 5 → {n_total}；轮次 10 → {2 * n_total}")

    themes = list(range(n_total))
    ks_map = {qi: min(10, max(4, len(necessity_gt(nec, qi)))) for qi in themes}

    # 种子 = 主题顺序置换（固定 rng，可复现）
    rng = np.random.default_rng(2026)
    perms = [rng.permutation(themes) for _ in range(S_SEEDS)]

    arms = ("static", "bandit", "graph", "both")
    # per_round[(arm, seed)] = list of recall（长度 20），同序
    per_round = {a: [] for a in arms}
    scene_of = []      # 每轮的 qi
    visit_of = []      # 每轮 0=首访 1=复访
    for s, perm in enumerate(perms):
        rounds, ks = [], []
        for qi in perm:
            rounds += [qi, qi]      # 首访+复访（会话连续性结构与主实验一致）
            ks += [ks_map[qi], ks_map[qi]]
        for arm in arms:
            rec, _help = run_session(items, vecs, arm, rounds, ks, nec)
            per_round[arm].append(rec)
        if s == 0:
            scene_of = rounds
            visit_of = [0 if i % 2 == 0 else 1 for i in range(len(rounds))]

    # 配对差（同种子同轮：arm − static）
    contrasts = ("bandit", "graph", "both")
    flat = {a: np.concatenate(per_round[a]) for a in arms}
    visit = np.asarray(visit_of * S_SEEDS)
    print(f"\n=== 显著性（paired bootstrap B={B_BOOT}，单位=种子×轮 N={len(flat['static'])}）===")
    print(f"{'对比':>14} | {'Δ均值':>7} {'95%CI':>15} {'p(≤0)':>6} | "
          f"{'Δ复访':>7} {'Δ首访':>7}")
    for arm in contrasts:
        d_all = flat[arm] - flat["static"]
        m, lo, hi, p = paired_bootstrap(d_all)
        m_r, lo_r, hi_r, p_r = paired_bootstrap(d_all[visit == 1])
        m_f = float(d_all[visit == 0].mean())
        star = " **" if p < 0.05 else ""
        print(f"{arm+'−static':>14} | {m:>+7.3f} [{lo:>+.3f},{hi:>+.3f}] {p:>6.3f}{star} | "
              f"{m_r:>+7.3f}(p={p_r:.3f}) | {m_f:>+7.3f}")

    # 主臂 both − graph / both − bandit（机制分工读数）
    print(f"\n=== 机制分工对比 ===")
    for a, b in (("both", "graph"), ("both", "bandit"), ("bandit", "graph")):
        d_all = flat[a] - flat[b]
        m, lo, hi, p = paired_bootstrap(d_all)
        star = " **" if p < 0.05 else ""
        print(f"{a+'−'+b:>14} | {m:>+7.3f} [{lo:>+.3f},{hi:>+.3f}] {p:>6.3f}{star}")

    # 逐场景稳健性：both−static 在各场景的均值差（10 场景）
    print(f"\n=== 逐场景 Δ（both−static，种子平均）===")
    arr = np.asarray([np.asarray(per_round["both"][s]) - np.asarray(per_round["static"][s])
                      for s in range(S_SEEDS)])   # (S, 20)
    for qi in themes:
        cols = [i for i, sc in enumerate(scene_of) if sc == qi]
        dv = arr[:, cols].mean()
        tag = "ext" if qi >= 5 else "orig"
        print(f"  q{qi} ({tag}): {dv:+.3f}")

    print("\n诚实边界：奖励=GT 模拟；场景=5 原生+5 生成（同尺 GT）；种子=主题顺序置换；"
          "p 未做多重校正（3 主对比，Bonferroni 阈 0.0167）。")


if __name__ == "__main__":
    main()
