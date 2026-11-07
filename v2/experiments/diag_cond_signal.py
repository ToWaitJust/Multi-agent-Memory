"""E5 前置诊断：蒸馏信号的条件可分性（07 设计 §4.1，判据树①先定罪信号）。

条件化 MLP 的表达力前提：**同一记忆的价值随条件（主题）变化**——若
distill target = cos(emb(item), emb(q)) 跨条件几乎不变，条件化没有可学的
东西（信号死），E5 换信号源前不实施。

量化：
- 每条记忆跨 10 条件（query）的 target 极差分布；
- 条件间方差 / 总方差（η²，条件对 target 变异的解释力）；
- 对照：随机打乱条件下 η²（应≈0）。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import exp_real_exam
from exp_real_exam import load
from gen_queries import load_queries_ext

exp_real_exam.QUERIES.extend(load_queries_ext())


def main():
    items, vecs, _ = load()
    emb = exp_real_exam.DashScopeEmbedder()
    qs = [q["q"] for q in exp_real_exam.QUERIES]
    qv = emb.embed(qs)
    qv /= np.linalg.norm(qv, axis=1, keepdims=True) + 1e-9
    V = np.asarray(vecs, np.float32)          # (M, d)
    T = V @ qv.T                              # (M, Q) target 矩阵：记忆×条件
    M, Q = T.shape
    print(f"[信号矩阵] {M} 条记忆 × {Q} 个条件（query）")

    # 1) 逐记忆跨条件极差
    rng_t = T.max(axis=1) - T.min(axis=1)
    print(f"\n[逐记忆 target 跨条件极差] mean={rng_t.mean():.3f} "
          f"median={np.median(rng_t):.3f} p10={np.percentile(rng_t, 10):.3f} "
          f"p90={np.percentile(rng_t, 90):.3f}")
    n_flat = int((rng_t < 0.05).sum())
    print(f"  极差<0.05（跨条件几乎无差异，条件化无杠杆）的记忆: "
          f"{n_flat}/{M} = {n_flat/M:.1%}")

    # 2) η²：条件对 target 变异的解释力（描述性；对照见下方交互检验——
    #    逐列内置换会保持列均值，η² 置换对照无信息，2026-11-08 修正）
    grand = T.mean()
    ss_between = M * ((T.mean(axis=0) - grand) ** 2).sum()   # 条件均值离总均值
    ss_total = ((T - grand) ** 2).sum()
    eta2 = ss_between / max(ss_total, 1e-12)
    print(f"\n[η² 条件解释力·描述性] {eta2:.3f}"
          f"（其余 {(1-eta2):.3f} 为记忆间变异——检索信号主体）")

    # 2b) ★ 交互效应检验（条件化的真正前提）：同一记忆的价值排序随条件
    #     变化、且不能被「记忆总质量 + 条件总体难度」的可加结构解释。
    #     双中心化残差 R = T − 行均值 − 列均值 + 总均值；R 范数 vs 随机重排
    #     （同值集合随机填入，边际近似不变）的残差范数零分布。
    row_m = T.mean(axis=1, keepdims=True)
    col_m = T.mean(axis=0, keepdims=True)
    R = T - row_m - col_m + grand
    ss_int_real = float((R ** 2).sum())
    vals = T.flatten().copy()
    rng = np.random.default_rng(42)
    ss_int_perm = []
    for _ in range(200):
        rng.shuffle(vals)
        Tp = vals.reshape(M, Q)
        Rp = Tp - Tp.mean(axis=1, keepdims=True) - Tp.mean(axis=0, keepdims=True) + Tp.mean()
        ss_int_perm.append(float((Rp ** 2).sum()))
    pct = float((np.asarray(ss_int_perm) >= ss_int_real).mean())
    print(f"[交互效应] 实测 SS_int={ss_int_real:.3f} vs 随机零分布 "
          f"mean={np.mean(ss_int_perm):.3f} p95={np.percentile(ss_int_perm, 95):.3f}")
    print(f"  置换 p={pct:.3f} → 交互结构 "
          f"{'显著存在（条件化有可学信号）' if pct < 0.05 else '不显著（信号死，条件化无杠杆）'}")
    # 交互幅度直观读数：残差 std 与 target std 之比
    print(f"  交互残差 std={R.std():.3f} vs target std={T.std():.3f} "
          f"(比值 {R.std()/max(T.std(),1e-9):.2f})")

    # 3) GT 条目（necessary）单独看——条件化的收益只在 GT 上有用
    from gt_necessity import load_necessity_gt
    from gt_necessity_ext import load_necessity_ext
    nec = {**load_necessity_gt()}
    for k, v in load_necessity_ext().items():
        nec[str(k)] = v
    gt_mask = np.zeros(M, bool)
    per_q_gt = {}
    for qi_s, entries in nec.items():
        for kk, v in entries.items():
            if v.get("verdict") == "necessary":
                gt_mask[int(kk)] = True
                per_q_gt.setdefault(int(qi_s), set()).add(int(kk))
    print(f"\n[GT 条目 {int(gt_mask.sum())} 条的跨条件 target] "
          f"mean={rng_t[gt_mask].mean():.3f} median={np.median(rng_t[gt_mask]):.3f}")
    # 主题内区分度：条件 q 下，GT 条目 vs 非 GT 的 target 均值差
    margins = []
    for qi in range(Q):
        gts = per_q_gt.get(qi, set())
        if not gts:
            continue
        g = list(gts)
        ng = [i for i in range(M) if i not in gts]
        margins.append(T[g, qi].mean() - T[ng, qi].mean())
    print(f"[主题内区分度] GT 均值 − 非GT 均值 = {np.mean(margins):+.3f} "
          f"（跨 {len(margins)} 条件）")

    print("\n判读：极差<0.05 的记忆占比高 / η² 低 → 信号死（条件化换信号源）；"
          "否则信号可分，E5 可实施。")


if __name__ == "__main__":
    main()
