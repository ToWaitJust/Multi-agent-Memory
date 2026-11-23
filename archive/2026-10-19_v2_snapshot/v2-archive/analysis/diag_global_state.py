"""D-066 通用泄漏探针：快照所有 srtp_memory 模块的全局变量，跑一次后看谁变了。

思路：前面逐个假设（哈希随机化 / embedding 精度 / faiss / 插件单例 / 就地改入参）
都被排除了，但 run_group 连跑 4 次得到 [0.5,0.5,1.0,1.0] 的**累积漂移**，
说明一定有某个容器在调用之间被持续修改。与其继续猜，不如全域扫描。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv_simple():
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)

        import os
        os.environ.setdefault(k.strip(), v.strip())


def snap_globals():
    """对所有 srtp_memory 模块的 dict/list/set/计数器做深度快照。"""
    out = {}
    for name, mod in sorted(sys.modules.items()):
        if not (name == "srtp_memory" or name.startswith("srtp_memory.")):
            continue
        for attr, val in vars(mod).items():
            if attr.startswith("__"):
                continue
            if isinstance(val, (dict, list, set)):
                try:
                    out[f"{name}.{attr}"] = (type(val).__name__,
                                             len(val),
                                             repr(val)[:200])
                except Exception:
                    pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/locomo_conv0.jsonl")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--group", default="graph_g4_sem5")
    args = ap.parse_args()

    load_dotenv_simple()
    from analysis.run_graph_ablation import load_episodes, run_group, _build_pre_encoder

    eps = load_episodes(ROOT / args.dataset, args.n)
    gf = ROOT / "config" / "ablation" / f"{args.group}.yaml"
    pre = _build_pre_encoder(eps, gf, str(ROOT / "data" / "embed_cache"), False)

    # 预热一次（隔离"首次 import / lazy init"带来的干扰，只看稳态漂移）
    run_group(args.group, gf, eps, str(ROOT / "data" / "embed_cache"), False,
              injection_cap=3, pre_emb=pre, warmup=True, warmup_n=3, tier_override="fast")

    before = snap_globals()
    rows = run_group(args.group, gf, eps, str(ROOT / "data" / "embed_cache"), False,
                     injection_cap=3, pre_emb=pre, warmup=True, warmup_n=3,
                     tier_override="fast")
    after = snap_globals()

    changed = {k: (before.get(k), after.get(k))
               for k in after if before.get(k) != after.get(k)}
    print(f"\n=== 全局容器发生变化的表项：{len(changed)} ===")
    for k, (b, a) in list(changed.items())[:15]:
        print(f"\n  {k}\n    before: {b}\n    after : {a}")
    if not changed:
        print("  （无）→ 泄漏不在模块级全局容器里，可能是类属性或实例被复用")

    print(f"\n本次 mrr={[round(r.get('mrr', -1), 4) for r in rows]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
