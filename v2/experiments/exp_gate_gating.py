"""bandit 跨主题泄漏修法验证：语义门控 gate_tau 扫描（02 §5.6 标定协议）。

机制发现④（exp_significance 实测）：u EMA 天级累积跨主题带偏——
bandit 臂复访 +0.063(p=.012) 但首访 −0.067，净效应归零。

修法（coordinator/feedback 已落地）：u 存储附来源查询锚，bias_map 按
cos(当前查询, 来源查询) ≥ tau 门控——信用只在语义同域生效。

判据（事先写死，防调参凑分）：
- 修复成立 = gate 臂首访 Δ≥0（CI 含 0 或为正）且复访 Δ ≥ bandit 臂复访 Δ 的 50%；
- tau 标定 = 满足判据的保守端（最小 tau 或扫描区间内的稳定平台）。

协议与 exp_significance 完全同尺：S=10 种子置换 × 20 轮 × 10 场景，
paired bootstrap B=10000（seed=42），同单位同随机源——对比可直接引用。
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

TAUS = (0.3, 0.5, 0.7)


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

    rng = np.random.default_rng(2026)   # 与 exp_significance 同源：perms 逐位一致
    perms = [rng.permutation(themes) for _ in range(S_SEEDS)]

    arms = [("static", None), ("bandit", None)] + [(f"gate{t}", t) for t in TAUS]
    per_round = {name: [] for name, _ in arms}
    visit_of = None
    for s, perm in enumerate(perms):
        rounds, ks = [], []
        for qi in perm:
            rounds += [qi, qi]
            ks += [ks_map[qi], ks_map[qi]]
        if visit_of is None:
            visit_of = [0 if i % 2 == 0 else 1 for i in range(len(rounds))]
        for name, tau in arms:
            rec, _h = run_session(items, vecs, "gate" if tau is not None else name,
                                  rounds, ks, nec, gate_tau=tau)
            per_round[name].append(rec)
    visit = np.asarray(visit_of * S_SEEDS)

    flat = {name: np.concatenate(per_round[name]) for name, _ in arms}
    print(f"=== 泄漏修法验证（gate_tau 扫描；同 exp_significance 考场，"
          f"N={len(flat['static'])}）===")
    print(f"{'臂':>9} | {'Δ全':>7} {'95%CI':>15} {'p':>6} | "
          f"{'Δ复访':>14} {'Δ首访':>14}")
    bandit_ref = None
    for name, _tau in arms:
        d = flat[name] - flat["static"]
        m, lo, hi, p = paired_bootstrap(d)
        m_r, lo_r, hi_r, p_r = paired_bootstrap(d[visit == 1])
        m_f, lo_f, hi_f, p_f = paired_bootstrap(d[visit == 0])
        star = " **" if p < 0.05 else ""
        print(f"{name:>9} | {m:>+7.3f} [{lo:>+.3f},{hi:>+.3f}] {p:>6.3f}{star} | "
              f"{m_r:>+6.3f}(p={p_r:.3f}) | {m_f:>+6.3f}(p={p_f:.3f})")
        if name == "bandit":
            bandit_ref = m_r

    print(f"\n=== 判据核验（事先写死：首访 Δ≥0 且复访保留 ≥ bandit 复访的 50%）===")
    print(f"bandit 复访基线 Δ = {bandit_ref:+.3f} → 保留线 = {0.5 * bandit_ref:+.3f}")
    for name, tau in arms:
        if tau is None:
            continue
        d = flat[name] - flat["static"]
        m_f, _, _, _ = paired_bootstrap(d[visit == 0])
        m_r = float(d[visit == 1].mean())
        ok_f = m_f >= 0.0
        ok_r = m_r >= 0.5 * bandit_ref
        verdict = "PASS" if (ok_f and ok_r) else "FAIL"
        print(f"  {name}: 首访 {m_f:+.3f} ({'ok' if ok_f else 'X'})  "
              f"复访 {m_r:+.3f} ({'ok' if ok_r else 'X'})  → {verdict}")

    print("\n诚实边界：reward=GT 模拟（泄漏部分是考场伪象，真机验证留后）；"
          "tau 标定取满足判据的保守端，标定依据落盘本输出。")


if __name__ == "__main__":
    main()
