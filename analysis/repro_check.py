"""D-066 可复现性探针：同一配置连跑 N 次（**独立子进程**），对比结果是否逐位一致。

背景（D-052 遗留问题）：同一配置两次跑 recall 0.4532 / 0.4500、multi_hop 0.2232 / 0.2054。
确定性链路不该波动 —— 这不是"噪声"，是**环境条件有缺陷**的信号。
按第一性原则：正确的算法必须坚持，要修的是它的运行环境/条件。

用法：
  python -m analysis.repro_check --dataset data/locomo_conv0.jsonl --groups graph_g4_sem5 \
      --runs 3 --n 20 --real --warmup --tier fast

输出：每次运行的 per-episode 指纹（sources / kept_ids / 分数），以及**两两 diff 摘要**。
全一致 → 确定性 OK；不一致 → 打印首个差异 episode 的明细，供定位。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_once(args: argparse.Namespace, idx: int) -> dict:
    """跑一次消融（子进程 → 全新 PYTHONHASHSEED / 全新 set 迭代顺序）。"""
    out = ROOT / "data" / "runs" / f"_repro_{idx}.json"
    cmd = [
        sys.executable, "-m", "analysis.run_graph_ablation",
        "--dataset", args.dataset,
        "--n", str(args.n),
        "--groups", *args.groups,
        "--injection-cap", str(args.injection_cap),
        "--out", out.name,
    ]
    if args.real:
        cmd.append("--real")
    if args.warmup:
        cmd.append("--warmup")
    if args.tier:
        cmd += ["--tier", args.tier]

    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    dt = time.time() - t0
    if not out.exists():
        print(f"  运行 {idx} 失败（exit={p.returncode}）：{p.stderr[-400:]}")
        return {}
    data = json.loads(out.read_text(encoding="utf-8"))
    return {"t": round(dt, 1), "raw": data}


def _fingerprint(raw: dict) -> dict:
    """从结果里提取可对比指纹：每组全部聚合标量 + by_scene 分层指标。

    ⚠ runner 的 JSON 里没有 per-episode rows（`--out` 只写 summaries），
    所以最细粒度就是 by_scene（single_hop / multi_hop / temporal …）——
    恰好 D-052 的波动（recall 0.4532/0.4500、multi_hop 0.2232/0.2054）
    正是出现在这个层级，用它做指纹足够灵敏。
    """
    # ⚠ latency 必须排除：墙钟耗时是物理抖动（CPU 调度/磁盘），不是算法非确定性。
    #   第一版探针把 latency 也算进指纹 → 明明指标全一致却报"非确定性"（假阳性）。
    SKIP = {"perf_tier", "notes"}
    fp: dict = {}
    for grp, body in (raw.get("groups") or {}).items():
        if not isinstance(body, dict):
            continue
        agg = {k: round(v, 10) if isinstance(v, float) else v
               for k, v in body.items()
               if k not in SKIP and k != "by_scene" and "latency" not in k}
        fp[grp] = {"agg": agg,
                   "scene": body.get("by_scene") or {}}
    return fp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/locomo_conv0.jsonl")
    ap.add_argument("--groups", nargs="+", default=["graph_g4_sem5"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--injection-cap", type=int, default=3)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--tier", default="fast")
    args = ap.parse_args()

    print(f"=== D-066 可复现性探针 ===\n"
          f"dataset={args.dataset} groups={args.groups} n={args.n} runs={args.runs}\n")

    snaps = []
    for i in range(1, args.runs + 1):
        print(f"-- run {i}/{args.runs} ...", flush=True)
        r = _run_once(args, i)
        if not r:
            continue
        print(f"   done in {r['t']}s")
        snaps.append(_fingerprint(r["raw"]))

    if len(snaps) < 2:
        print("有效运行不足 2 次，无法对比")
        return 1

    base = snaps[0]
    diffs = 0
    scene_diffs = 0
    for i, s in enumerate(snaps[1:], start=2):
        for grp in sorted(s):
            b_, c_ = base.get(grp, {}), s.get(grp, {})
            if b_.get("agg") != c_.get("agg"):
                diffs += 1
                print(f"  ✗ run{i} 组 {grp} 聚合指标不一致：")
                b, c = b_.get("agg", {}), c_.get("agg", {})
                for k in sorted(set(b) | set(c)):
                    if b.get(k) != c.get(k):
                        print(f"      {k}: {b.get(k)}  vs  {c.get(k)}")
            bs, cs = b_.get("scene", {}), c_.get("scene", {})
            for k in sorted(set(bs) | set(cs)):
                a1 = {kk: vv for kk, vv in (bs.get(k) or {}).items() if "latency" not in kk}
                b1 = {kk: vv for kk, vv in (cs.get(k) or {}).items() if "latency" not in kk}
                if a1 == b1:
                    continue
                scene_diffs += 1
                print(f"  ✗ run{i} 组 {grp} by_scene[{k}] 不一致：")
                for kk in sorted(set(a1) | set(b1)):
                    if a1.get(kk) != b1.get(kk):
                        print(f"        {kk}: {a1.get(kk)}  vs  {b1.get(kk)}")

    ok = (diffs == 0 and scene_diffs == 0)
    print("\n" + ("✅ 确定性 OK：多次运行逐位一致" if ok
                  else f"❌ 存在非确定性：{diffs} 组聚合差异、{scene_diffs} 项分层差异"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
