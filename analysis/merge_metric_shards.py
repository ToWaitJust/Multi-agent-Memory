"""D-075 收尾：把 10 个对话的 per-episode 结果按组合并，供配对 bootstrap 使用。

为什么要合并：`run_graph_ablation` 每次运行会**覆盖** `data/metrics/graph_schedule.jsonl`，
所以每组×每 conv 都单独留档（`data/metrics/d075_c<c>_<group>.jsonl`）。
合并时**严格按 conv 0→9 顺序 cat**，保证两个组的行序一一对应 ——
配对 bootstrap 依赖这种严格配对。

用法：
    python -m analysis.merge_metric_shards --out-suffix d075
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", default="data/metrics")
    ap.add_argument("--prefix", default="d075_c", help="留档文件名前缀")
    ap.add_argument("--convs", type=int, default=10)
    ap.add_argument("--out", default="data/metrics/d075_merged")
    args = ap.parse_args()

    mdir = Path(args.metrics_dir)
    files = sorted(mdir.glob(f"{args.prefix}*.jsonl"))
    if not files:
        print(f"FATAL: 没有匹配 {args.prefix}*.jsonl 的留档")
        return 1

    # group -> {conv: path}
    by_group: dict[str, dict[int, Path]] = {}
    pat = re.compile(rf"^{re.escape(args.prefix)}(\d+)_(.+)\.jsonl$")
    for f in files:
        m = pat.match(f.name)
        if not m:
            print(f"  skip（命名不符）: {f.name}")
            continue
        by_group.setdefault(m.group(2), {})[int(m.group(1))] = f

    print(f"发现 {len(by_group)} 组：")
    for g, per_conv in sorted(by_group.items()):
        have = sorted(per_conv)
        missing = [c for c in range(args.convs) if c not in per_conv]
        out = Path(f"{args.out}_{g}.jsonl")
        n_rows = 0
        with out.open("w", encoding="utf-8") as w:
            for c in have:                      # 严格升序，保证各组行序一致
                lines = per_conv[c].read_text(encoding="utf-8").splitlines()
                for ln in lines:
                    if ln.strip():
                        w.write(ln + "\n")
                        n_rows += 1
        print(f"  {g}: conv{have} → {out.name}  ({n_rows} episodes)"
              + (f"  ⚠️ 缺 conv{missing}" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
