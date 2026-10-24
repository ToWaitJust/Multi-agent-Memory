"""D-066 二分定位：同进程 vs 跨进程，per-episode 粒度对齐。

repro_check 只能用 by_scene（runner 的 JSON 不落 rows），粒度不够。
这里**直接调用 run_group** 拿到 per-episode rows，同一进程内连跑两次，
逐条比对 kept_ids / selected_sources / 各项分数 —— 差异会精确落在某个 episode 上。

用法：
  python -m analysis.diag_inproc_compare [--same-process | --cross-process]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CMP_KEYS = ["selected_sources", "kept_ids", "cand_ids", "mrr", "ndcg_at_k",
            "recall_kept", "source_hit", "multi_source_ratio"]


def load_dotenv_simple():
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def run_once(dataset: str, n: int, group: str, cap: int) -> list[dict]:
    from analysis.run_graph_ablation import load_episodes, _build_pre_encoder, run_group
    eps = load_episodes(ROOT / dataset, n)
    gf = ROOT / "config" / "ablation" / f"{group}.yaml"
    pre = _build_pre_encoder(eps, gf, str(ROOT / "data" / "embed_cache"), False)
    return run_group(group, gf, eps, str(ROOT / "data" / "embed_cache"),
                     False, injection_cap=cap, pre_emb=pre,
                     warmup=True, warmup_n=3, tier_override="fast")


def compare(rows1: list[dict], rows2: list[dict], tag: str) -> int:
    print(f"\n--- {tag} ---")
    if len(rows1) != len(rows2):
        print(f"  行数不同：{len(rows1)} vs {len(rows2)}")
        return 1
    nd = 0
    for i, (a, b) in enumerate(zip(rows1, rows2)):
        diffs = {k: (a.get(k), b.get(k)) for k in CMP_KEYS if a.get(k) != b.get(k)}
        if diffs:
            nd += 1
            if nd <= 3:
                print(f"  ✗ ep{i} {a.get('episode_id') or a.get('idx')} scene={a.get('scene')}")
                for k, (va, vb) in diffs.items():
                    sa, sb = str(va)[:70], str(vb)[:70]
                    print(f"      {k}: {sa}  <-A\n         {sb}  <-B")
    print(f"  差异 episode：{nd}/{len(rows1)}")
    return nd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["same", "cross"], default="same")
    ap.add_argument("--dataset", default="data/locomo_conv0.jsonl")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--group", default="graph_g4_sem5")
    ap.add_argument("--cap", type=int, default=3)
    args = ap.parse_args()

    load_dotenv_simple()

    if args.mode == "same":
        r1 = run_once(args.dataset, args.n, args.group, args.cap)
        r2 = run_once(args.dataset, args.n, args.group, args.cap)
        nd = compare(r1, r2, "同进程两次 run_group")
        print("\n" + ("✅ 同进程确定" if nd == 0 else "❌ 同进程内就已不确定 → 进程内有状态泄漏"))
        return 0 if nd == 0 else 1

    # 跨进程：子进程各跑一次，把 rows 序列化回来比对
    def spawn(tag: str) -> list[dict]:
        p = subprocess.run(
            [sys.executable, "-c", f"""
import json,sys
sys.path.insert(0,r'{ROOT}')
from analysis.diag_inproc_compare import run_once, load_dotenv_simple
load_dotenv_simple()
rows=run_once({args.dataset!r},{args.n},{args.group!r},{args.cap})
print('ROWS '+json.dumps(rows,ensure_ascii=False,default=str))
"""], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        line = [l for l in p.stdout.splitlines() if l.startswith("ROWS ")]
        if not line:
            print(p.stderr[-500:])
            raise SystemExit(f"子进程 {tag} 失败")
        return json.loads(line[0][5:])

    print("跨进程模式：起两个独立子进程 ...")
    r1 = spawn("A")
    r2 = spawn("B")
    nd = compare(r1, r2, "跨进程两次 run_group")
    print("\n" + ("✅ 跨进程确定" if nd == 0 else "❌ 跨进程不确定 → 有进程级随机源（hash/set/env）"))
    return 0 if nd == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
