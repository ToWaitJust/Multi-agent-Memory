"""W-010 路线 A：A vs C 单变量对的配对 bootstrap 显著性检验。

读 `data/metrics/w010_seed_sweep_76ep_4arms.jsonl`（4 组 × 76 episode 的逐条留档），
按 episode_id 配对，对 MRR / nDCG / recall 做 B=10000 的配对 bootstrap，报 CI 与 p。

判据（跑前写死）：**Δ 的 95% CI 不含 0 且 p<0.05 才算「有差异」**；
否则如实写「−0.0065 在噪声内，不能主张增益或损失」。
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/metrics/w010_seed_sweep_76ep_4arms.jsonl"
ARM_A = "graph_g4_w010_s7_A"
ARM_C = "graph_g4_w010_s7_C"
B = 10000
SEED = 42


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paired(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    by_group: dict[str, dict[str, float]] = {}
    scenes: dict[str, str] = {}
    for r in rows:
        g = r.get("group", "")
        eid = r.get("episode_id", "")
        if not g or not eid:
            continue
        by_group.setdefault(g, {})[eid] = float(r.get(key, 0.0) or 0.0)
        scenes.setdefault(eid, r.get("scene", "?"))
    a, c = by_group.get(ARM_A, {}), by_group.get(ARM_C, {})
    ids = sorted(set(a) & set(c))
    return (np.array([a[i] for i in ids]), np.array([c[i] for i in ids]),
            [scenes[i] for i in ids])


def bootstrap(a: np.ndarray, c: np.ndarray, rng: np.random.Generator) -> dict:
    d = a - c
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    means = d[idx].mean(axis=1)
    obs = float(d.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    # 双侧 bootstrap p：以 0 为原假设，看重采样均值越过 0 的比例
    p = float(2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"n": n, "delta": round(obs, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)],
            "p": round(min(p, 1.0), 4),
            "significant": bool(lo > 0 or hi < 0)}


def main() -> int:
    if not ARCHIVE.exists():
        print(f"FATAL: 缺留档 {ARCHIVE}（先跑 runner 并用 srtp_lab_archive 归档）")
        return 1
    rows = load_rows(ARCHIVE)
    rng = np.random.default_rng(SEED)

    print(f"留档 {ARCHIVE.name}：{len(rows)} 行，B={B}，seed={SEED}")
    print(f"配对：{ARM_A}  vs  {ARM_C}\n")

    print(f"{'指标':<14}{'n':>4}{'Δ(A−C)':>12}{'95% CI':>26}{'p':>9}  结论")
    out = {}
    for key, label in (("mrr", "MRR"), ("ndcg_at_k", "nDCG@K"), ("recall_kept", "recall"),
                       ("source_hit_rate", "src_hit")):
        a, c, _ = paired(rows, key)
        if len(a) == 0:
            print(f"{label:<14}  无配对样本")
            continue
        res = bootstrap(a, c, rng)
        out[key] = res
        ci = f"[{res['ci95'][0]:+.4f}, {res['ci95'][1]:+.4f}]"
        verdict = "显著" if res["significant"] else "不显著（噪声内）"
        print(f"{label:<14}{res['n']:>4}{res['delta']:>+12.4f}{ci:>26}{res['p']:>9.4f}  {verdict}")

    # 按场景分层
    print("\n按场景分层（MRR）：")
    a, c, scenes = paired(rows, "mrr")
    scene_arr = np.array(scenes)
    for sc in sorted(set(scenes)):
        m = scene_arr == sc
        if m.sum() < 2:
            continue
        res = bootstrap(a[m], c[m], rng)
        ci = f"[{res['ci95'][0]:+.4f}, {res['ci95'][1]:+.4f}]"
        print(f"  {sc:<10} n={res['n']:>3}  Δ={res['delta']:+.4f}  CI={ci}  p={res['p']:.4f}"
              f"  {'显著' if res['significant'] else '不显著'}")

    print("\n=== 结论 ===")
    sig = [k for k, v in out.items() if v["significant"]]
    if sig:
        print(f"以下指标差异显著：{sig} —— 可以主张 A 与 C 有真实差异。")
    else:
        print("**全部指标差异均不显著**（95% CI 全部跨 0）→")
        print("  W-010 的 −0.0065 是噪声，不能写成「路线 A 有害」，也不能写成「有效」。")
        print("  归因结论（压缩在融合不在学生）仍然成立，因为它是机制级测量，不依赖这项配对检验。")

    outp = ROOT / "data/runs/w010_significance.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps({"schema": "srtp-significance/1.0", "archive": ARCHIVE.name,
                                "arms": [ARM_A, ARM_C], "B": B, "seed": SEED,
                                "metrics": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n落档 -> {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
