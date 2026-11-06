"""压缩披露的诚实口径：截断版是否保留 GT 关键证据？

当前 C@B(全部) 把 240 字符截断版当完整披露——虚高。诚实判定：
condensed 命中 = 截断版 content[:240] 仍含 gt_kw 关键词对（证据未丢）。
本脚本量化：各 query 的 GT 条目在 240/160/320 截断下的证据保留率，
决定 C@B 分级口径（full / 含证据压缩 / 纯占位）。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "harness")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import json
from exp_real_exam import QUERIES, load
from gt_necessity import load_necessity_gt
from exp_multi_round import necessity_gt

CUTS = [160, 240, 320, 480]


def main():
    items, vecs, calib = load()
    nec = load_necessity_gt()
    print(f"{'query':>6} | " + " | ".join(f"截断{c}" for c in CUTS) + " | 条目数")
    for qi, q in enumerate(QUERIES):
        gt = sorted(necessity_gt(nec, qi))
        rates = []
        for cut in CUTS:
            keep = 0
            for g in gt:
                c = items[g]["content"][:cut]
                if all(all(k in c for k in pair) for pair in q["gt_kw"]):
                    keep += 1
            rates.append(keep / max(1, len(gt)))
        print(f"q{qi:>5} | " + " | ".join(f"{r:>7.2f}" for r in rates) +
              f" | {len(gt)}")


if __name__ == "__main__":
    main()
