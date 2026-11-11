"""D-084 S-W 权重敏感考场结构验证（独立于管线的机制级检查）。

对每条 S-W 链的三个竞争者（GT/语义陷阱/时间陷阱）：
  - time  s = exp(-0.01 * hours)          （与 attention.py LAMBDA_TIME 一致）
  - semantic  s = 0.5 * cos(query, mem)   （W_COS=0.5；vector/bm25 基座在管线里另计，
                                            本脚本偏保守——管线中 BM25 会进一步放大语义陷阱）
  - task/freq 对同 tag、零访问的全体恒等 → 抵消，不参与
扫 w_sem/w_time 网格，输出每条链的 rank-1 胜者 → 验证"赢家由权重比值决定"。

判据（事先写死）：
  ① 平衡配比（w_sem=0.35, w_time=0.25 即 DEFAULT 的 s/t 比 1.4）→ GT rank-1 ≥ 6/8；
  ② 全语义（ratio=∞）→ 语义陷阱 rank-1 ≥ 6/8；全时间（ratio=0）→ 时间陷阱 ≥ 6/8；
  ③ 至少 5/8 条链存在"GT 赢/输的翻转边界"落在 [0.3, 10] 区间内（对分配敏感、非全有全无）。
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from srtp_memory.attention import LAMBDA_TIME, W_COS  # 真实常量，单一真源

RATIOS = [0.0, 0.1, 0.3, 0.5, 0.786, 1.0, 1.4, 2.0, 3.5, 7.0, 15.0, 50.0, 1e9]
# ratio = w_sem / w_time（权重归一化前比值；1.4 ≈ DEFAULT 0.35/0.25）


def main() -> None:
    eps = [json.loads(l) for l in open("data/graph_dataset.jsonl", encoding="utf-8")]
    sw = [e for e in eps if e["scene"] == "SW_tug"]
    assert len(sw) == 8, f"S-W 应有 8 集，实际 {len(sw)}"

    # 真实 embedding（缓存命中零成本；新 S-W 文本首扫，~24 条）
    # 用根管线同款插件（embed.dashscope，缓存 data/embed_cache/）保证与管线同源向量
    import os
    from srtp_memory.plugins.infra.embedding_impls import DashScopeEmbedding
    load_dotenv = None
    try:
        from analysis.run_graph_ablation import load_dotenv_simple
        load_dotenv_simple()
    except Exception:
        pass
    emb = DashScopeEmbedding(cache_dir=os.path.join("data", "embed_cache"))

    # ⚠️ episodes 共享同一 corpus 列表对象 —— 必须按 memory_id 去重建唯一索引，
    #    再按 id 精确取本链三竞争者（GT 由 relevant[0] 给出，陷阱 id 由 gt 推导）。
    uniq: dict[str, dict] = {}
    for m in sw[0]["corpus"]:
        if m.get("kind", "").startswith("sw"):
            uniq[m["memory_id"]] = m

    q_texts = [e["query"] for e in sw]
    plan: list[tuple[int, str, str]] = []  # (chain_idx, role, mem_id)
    for ci, e in enumerate(sw):
        gt_id = e["relevant"][0]
        plan.append((ci, "sw_gt", gt_id))
        plan.append((ci, "sw_trap_s", gt_id.replace("gt", "s")))
        plan.append((ci, "sw_trap_t", gt_id.replace("gt", "t")))
        for _ci, _role, mid in plan[-3:]:
            assert mid in uniq, f"缺少 S-W 记忆: {mid}"

    mem_texts = [uniq[mid]["text"] for _ci, _role, mid in plan]

    q_vecs = np.asarray([emb.encode(t) for t in q_texts], np.float32)
    m_vecs = np.asarray([emb.encode(t) for t in mem_texts], np.float32)
    q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-9
    m_vecs /= np.linalg.norm(m_vecs, axis=1, keepdims=True) + 1e-9

    print(f"向量: {len(q_texts)} 查询 + {len(mem_texts)} 记忆（缓存命中为主）\n")

    # 逐链打分（只含本链三竞争者）
    chains: dict[int, dict[str, dict]] = {}
    for k, (ci, role, mid) in enumerate(plan):
        e = sw[ci]
        now = e["now"]
        ts = uniq[mid]["timestamp"]
        t_h = max(0.0, (now - ts) / 3600.0)
        s_time = math.exp(-LAMBDA_TIME * t_h)
        q = q_vecs[ci]
        cos = float(np.dot(q, m_vecs[k]))
        chains.setdefault(ci, {"rows": []})
        chains[ci]["rows"].append({"role": role, "cos": cos,
                                   "time": s_time, "sem": W_COS * cos})

    # 表头：逐链 time/sem/cos
    print("=== 三竞争者原始分 ===")
    print(f"{'链':>6} | {'角色':>10} | {'time':>6} | {'cos':>6} | {'sem':>6}")
    for ci in sorted(chains):
        for r in sorted(chains[ci]["rows"], key=lambda x: x["role"]):
            role = {"sw_gt": "GT", "sw_trap_s": "语义陷阱", "sw_trap_t": "时间陷阱"}[r["role"]]
            print(f"sw_{ci+1:02d} | {role:>10} | {r['time']:>6.3f} | {r['cos']:>6.3f} | {r['sem']:>6.3f}")
        print()

    # 扫比值网格
    print("=== rank-1 胜者 × w_sem/w_time 比值 ===")
    header = " | ".join(f"{r:>7.1f}" if r < 1e8 else f"{'全语义':>7}" for r in RATIOS)
    print(f"{'链':>6} | {header}")
    flip_in_window = 0
    for ci in sorted(chains):
        row = []
        winners_by_ratio = {}
        for ratio in RATIOS:
            w_t, w_s = 1.0, ratio  # 归一化前的相对权重
            best, best_v = None, -1.0
            for r in chains[ci]["rows"]:
                v = w_t * r["time"] + w_s * r["sem"]
                if v > best_v:
                    best, best_v = r["role"], v
            winners_by_ratio[ratio] = best
            row.append({"sw_gt": "GT", "sw_trap_s": "S!", "sw_trap_t": "T!"}[best])
        print(f"sw_{ci+1:02d} | " + " | ".join(f"{x:>7}" for x in row))
        # 判据③：GT 胜/负的翻转边界（相邻比值对）几何均值落在 [0.3, 10]
        flips = [(a, b) for a, b in zip(RATIOS[:-1], RATIOS[1:])
                 if (winners_by_ratio[a] == "sw_gt") != (winners_by_ratio[b] == "sw_gt")]
        if flips:
            boundary = math.sqrt(flips[0][0] * flips[0][1])
            if 0.3 <= boundary <= 10:
                flip_in_window += 1

    # 判据汇总
    print("\n=== 判据（事先写死）===")
    bal = [1 for ci in sorted(chains)
           if max(chains[ci]["rows"], key=lambda r: 1.4 * r["sem"] + r["time"])["role"] == "sw_gt"]
    all_s = [1 for ci in sorted(chains)
             if max(chains[ci]["rows"], key=lambda r: r["sem"])["role"] == "sw_trap_s"]
    all_t = [1 for ci in sorted(chains)
             if max(chains[ci]["rows"], key=lambda r: r["time"])["role"] == "sw_trap_t"]
    c1, c2, c3 = len(bal) >= 6, len(all_s) >= 6 and len(all_t) >= 6, flip_in_window >= 5
    print(f"① 平衡配比 GT 胜 {len(bal)}/8（需 ≥6）: {'PASS' if c1 else 'FAIL'}")
    print(f"② 极端配比陷阱各胜全场：语义 {len(all_s)}/8、时间 {len(all_t)}/8（需各 ≥6）: "
          f"{'PASS' if c2 else 'FAIL'}")
    print(f"③ 翻转边界落在 [0.3,10] 的链数 {flip_in_window}/8（需 ≥5）: {'PASS' if c3 else 'FAIL'}")
    print("\n结论：" + ("结构有效，可进管线对比 ckpt vs 随机"
                       if (c1 and c2 and c3) else "结构需调整（见上表逐链胜者）"))


if __name__ == "__main__":
    main()
