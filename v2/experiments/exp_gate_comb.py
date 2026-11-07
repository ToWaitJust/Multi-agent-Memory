"""gate+graph 组合臂显著性确认（exp_gate_comb，2026-11-07 队列①）。

背景链：
1. exp_significance：graph−static +0.027 p<0.001 首获显著；bandit 跨主题泄漏
   （复访 +0.063 p=.012 但首访 −0.067，净效应归零）——机制发现④；
2. exp_gate_gating：语义门控修法 τ=0.5 PASS（复访 +0.129、首访泄漏归零、
   全局 +0.066 p<0.001）——但那是 bandit 单臂级验证，未与 graph 叠加；
3. 本实验：**both_gate = graph 偏置 + 门控 bandit**——验证两个机制可组合：
   graph 管选源可达性（远距离项），门控 bandit 管复访信用（同域内），
   互不污染。

判据（事先写死，防调参凑分）：
- C1 组合全局有效：both_gate − static CI>0 且 p<0.0167（Bonferroni ×3 主对比）；
- C2 无泄漏：both_gate − static 首访 Δ≥0（CI 含 0 或为正）；
- C3 复访增益保持：both_gate 复访 Δ ≥ bandit 复访 Δ 的 50%；
- C4 不损失 graph：both_gate − graph 全局 Δ ≥ −0.01（显著为正 → 有协同读数）。

协议与 exp_significance 完全同尺：S=10 种子置换 × 10 场景 × 首访+复访
= 20 轮，paired bootstrap B=10000（seed=42），同随机源——对比可直接引用。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import exp_real_exam
from exp_multi_round import run_session, necessity_gt
from exp_real_exam import load
from gt_necessity import load_necessity_gt
from gt_necessity_ext import load_necessity_ext
from gen_queries import load_queries_ext
from exp_significance import paired_bootstrap, S_SEEDS

GATE_TAU = 0.5   # exp_gate_gating 标定的保守端（PASS 平台）


def main():
    items, vecs, calib = load()
    ext_q = load_queries_ext()
    ext_nec = load_necessity_ext()
    nec = {**load_necessity_gt()}
    for qi_s, vs in ext_nec.items():
        nec[str(qi_s)] = vs
    exp_real_exam.QUERIES.extend(ext_q)
    n_total = len(exp_real_exam.QUERIES)
    themes = list(range(n_total))
    ks_map = {qi: min(10, max(4, len(necessity_gt(nec, qi)))) for qi in themes}

    rng = np.random.default_rng(2026)   # 同源：perms 与 exp_significance 逐位一致
    perms = [rng.permutation(themes) for _ in range(S_SEEDS)]

    arms = ("static", "bandit", "graph", "both", "both_gate")
    per_round = {a: [] for a in arms}
    visit_of = None
    for s, perm in enumerate(perms):
        rounds, ks = [], []
        for qi in perm:
            rounds += [qi, qi]
            ks += [ks_map[qi], ks_map[qi]]
        if visit_of is None:
            visit_of = [0 if i % 2 == 0 else 1 for i in range(len(rounds))]
        for arm in arms:
            tau = GATE_TAU if arm == "both_gate" else None
            rec, _h = run_session(items, vecs, arm, rounds, ks, nec, gate_tau=tau)
            per_round[arm].append(rec)
    visit = np.asarray(visit_of * S_SEEDS)
    flat = {a: np.concatenate(per_round[a]) for a in arms}

    print(f"=== 组合臂验证（both_gate τ={GATE_TAU}；同 exp_significance 考场，"
          f"N={len(flat['static'])}）===")
    print(f"{'臂':>10} | {'Δ全':>7} {'95%CI':>16} {'p':>7} | "
          f"{'Δ复访':>14} {'Δ首访':>14}")
    bandit_ref_r = None
    for arm in arms:
        d = flat[arm] - flat["static"]
        m, lo, hi, p = paired_bootstrap(d)
        m_r, lo_r, hi_r, p_r = paired_bootstrap(d[visit == 1])
        m_f, lo_f, hi_f, p_f = paired_bootstrap(d[visit == 0])
        star = " **" if p < 0.05 else ""
        print(f"{arm:>10} | {m:>+7.3f} [{lo:>+.3f},{hi:>+.3f}] {p:>7.4f}{star} | "
              f"{m_r:>+6.3f}(p={p_r:.3f}) | {m_f:>+6.3f}(p={p_f:.3f})")
        if arm == "bandit":
            bandit_ref_r = float(d[visit == 1].mean())

    print(f"\n=== 判据核验（事先写死）===")
    d_bg = flat["both_gate"] - flat["static"]
    m_bg, lo_bg, hi_bg, p_bg = paired_bootstrap(d_bg)
    m_f_bg = float(d_bg[visit == 0].mean())
    m_r_bg = float(d_bg[visit == 1].mean())
    c1 = lo_bg > 0 and p_bg < 0.0167
    c2 = m_f_bg >= 0.0
    c3 = m_r_bg >= 0.5 * bandit_ref_r
    print(f"  C1 组合全局 p<0.0167 且 CI>0: p={p_bg:.4f} CI[{lo_bg:+.3f},{hi_bg:+.3f}] "
          f"→ {'PASS' if c1 else 'FAIL'}")
    print(f"  C2 首访无泄漏 Δ≥0: {m_f_bg:+.3f} → {'PASS' if c2 else 'FAIL'}")
    print(f"  C3 复访保持 ≥50% bandit 复访: {m_r_bg:+.3f} vs 线 "
          f"{0.5 * bandit_ref_r:+.3f} → {'PASS' if c3 else 'FAIL'}")
    d_gg = flat["both_gate"] - flat["graph"]
    m_gg, lo_gg, hi_gg, p_gg = paired_bootstrap(d_gg)
    c4 = m_gg >= -0.01
    syn = "（协同：显著为正）" if (lo_gg > 0 and p_gg < 0.05) else ""
    print(f"  C4 不损失 graph Δ≥-0.01: {m_gg:+.3f} [{lo_gg:+.3f},{hi_gg:+.3f}] "
          f"p={p_gg:.4f} → {'PASS' if c4 else 'FAIL'} {syn}")

    print("\n诚实边界：reward=GT 模拟；τ=0.5 取 exp_gate_gating 标定保守端；"
          "3 主对比 Bonferroni 阈 0.0167。")


if __name__ == "__main__":
    main()
