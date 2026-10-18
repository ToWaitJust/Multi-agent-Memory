"""D-080：离线蒸馏 LLM 先验 → 让「LLMs 可学习权重」真正落地。

## 为什么必须做（这是课题第二个创新点，此前**零证据**）

课题标题：「基于注意力引导和 **LLMs 可学习权重**的多智能体记忆共享调度方法研究」。
混合公式 `w = α·LLM先验 + β·MLP`（α=0.6 / β=0.4）里的 β 项占四成，
但 D-066 实测发现：MLP 从来**没有被训练过**，`fast` 档用的就是随机初始化的网络。
（实测随机初始化的输出 ≈ {time 0.246, semantic 0.318, frequency 0.187, task 0.250}
 —— 接近均匀分布，与"权重"无关。）

所以「可学习权重」三个字此前是**空的**。本脚本把它填上：

    1. 采集：对真实 query 调 LLM 先验（`_make_real_llm_prior`，与推理同源）
    2. 蒸馏：`_ConditionedMLP.fit`（MSE + Adam，D-066 已保证确定性）
    3. 存盘：`save_ckpt` → 推理侧用 `config.mlp_ckpt` 加载
    4. 验收：报告 **MLP 与 LLM 先验的一致性**（逼近度）+ 训练收敛曲线

## 论文口径（三段论证据）

| 主张 | 对应指标 |
|---|---|
| MLP 学到了 LLM 的判断 | 测试集上 MLP 输出 vs LLM 先验的相关系数 / 平均绝对误差 |
| 线上可用（零 LLM 成本） | `fast` 档延迟 ~4ms vs `full` 档 ~1.5s |
| 不牺牲效果 | 下游 recall/MRR（见 D-081 的 fast+MLP vs fast+随机 对照） |

## 用法

    # 训练集 conv0 500 条 / 测试 conv1 200 条（跨对话，检验泛化）
    python -m analysis.pretrain_mlp --train data/locomo_conv0.jsonl --n-train 500 \
        --test data/locomo_conv1.jsonl --n-test 200 --epochs 80 \
        --out data/mlp_ckpt/llm_prior_seed42.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass


def _read_queries(paths: list[Path], n: int | None) -> list[dict]:
    """读取一个或多个数据集的 query（`--train a.jsonl,b.jsonl`）。"""
    out = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            out.append({
                "query": ep.get("query", ""),
                "user_id": ep.get("user_id", "u"),
                "scenario_id": ep.get("scenario", "s"),
                "business_id": ep.get("business", "b"),
            })
            if n and len(out) >= n:
                return out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/locomo_conv0.jsonl",
                    help="训练集 jsonl，可用逗号分隔多个")
    ap.add_argument("--test", default="data/locomo_conv1.jsonl",
                    help="测试集 jsonl（用**未参与训练**的对话，检验跨对话泛化）")
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/mlp_ckpt/llm_prior_seed42.pt")
    ap.add_argument("--samples", type=int, default=1, help="每条 query 采样的先验次数（取平均）")
    ap.add_argument("--cache", default="data/cache/llm_prior_queries.json",
                    help="先验采集缓存（key=query，避免重复调 LLM）")
    args = ap.parse_args()

    _load_dotenv()
    import sys
    sys.path.insert(0, str(ROOT))

    from srtp_memory.condition import ConditionKey
    from srtp_memory.middleware import _make_real_llm_prior
    from srtp_memory.plugins.registry import get_plugin
    from srtp_memory.weights import DEFAULT_WEIGHTS, HybridWeightCalculator

    embed = get_plugin("embed.dashscope")

    train_qs = _read_queries([ROOT / p for p in args.train.split(",")], args.n_train)
    test_qs = _read_queries([ROOT / p for p in args.test.split(",")], args.n_test)
    if not train_qs or not test_qs:
        print("FATAL: 训练集或测试集为空")
        return 1
    print(f"训练 {len(train_qs)} 条 / 测试 {len(test_qs)} 条")

    # ---- ① 采集 LLM 先验（带缓存，跨轮复用）----
    cpath = ROOT / args.cache
    cache: dict[str, dict] = {}
    if cpath.exists():
        try:
            cache = json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    prior_fn = _make_real_llm_prior("model.dashscope")
    if prior_fn is None:
        print("FATAL: 拿不到真实 LLM 先验函数（检查 DASHSCOPE_API_KEY / model.dashscope 插件）")
        return 1

    def prior_of(q: str) -> dict:
        if q in cache:
            return cache[q]
        acc = None
        for _ in range(max(1, args.samples)):
            w = prior_fn(q)
            if acc is None:
                acc = {k: float(v) for k, v in w.items()}
            else:
                for k in acc:
                    acc[k] += float(w.get(k, 0.0))
        s = sum(acc.values()) or 1.0
        acc = {k: v / s for k, v in acc.items()}
        cache[q] = acc
        return acc

    todo = [q["query"] for q in train_qs + test_qs if q["query"] not in cache]
    print(f"需采集先验 {len(todo)} 条（已缓存 {len(cache)} 条）…", flush=True)
    t0 = time.time()
    for i, q in enumerate(todo, 1):
        prior_of(q)
        if i % 50 == 0 or i == len(todo):
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"  {i}/{len(todo)}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- ② 组装蒸馏数据集（embedding 必须与推理同源）----
    def build(qs: list[dict]):
        ds, priors = [], []
        for it in qs:
            qv = np.asarray(embed.encode(it["query"]), dtype=np.float32)
            if qv is None or qv.size == 0:
                continue
            cond = ConditionKey(user_id=it["user_id"], scenario_id=it["scenario_id"],
                                business_id=it["business_id"])
            tgt = prior_of(it["query"])
            ds.append((qv, cond, tgt))
            priors.append(np.array([tgt["time"], tgt["semantic"],
                                    tgt["frequency"], tgt["task"]], dtype=np.float32))
        return ds, priors

    tr_ds, tr_priors = build(train_qs)
    te_ds, te_priors = build(test_qs)
    if not tr_ds:
        print("FATAL: 蒸馏训练集为空")
        return 1
    P = np.stack(tr_priors)
    print(f"蒸馏样本 {len(tr_ds)}，测试 {len(te_ds)}")
    print("训练集先验分布：均值 " + " ".join(f"{k}={v:.3f}" for k, v in
          zip(("time", "semantic", "frequency", "task"), P.mean(0))) +
          f"｜std " + " ".join(f"{s:.3f}" for s in P.std(0)))

    # ---- ③ 蒸馏训练 ----
    w = HybridWeightCalculator(mlp_seed=args.seed)
    res = w.pretrain_distill(tr_ds, batch_size=args.batch_size, epochs=args.epochs,
                             lr=args.lr, val_split=args.val_split)
    print(f"蒸馏完成：train_loss {res['final_train_loss']:.6f}"
          + (f"｜val_loss {res['final_val_loss']:.6f}" if res.get("final_val_loss") else ""))

    # ---- ④ 验收：MLP 逼近 LLM 先验的程度 ----
    def agree(ds, priors):
        A, B = [], []
        for (qv, cond, _), p in zip(ds, priors):
            ce = w.condition_store.embed(cond)      # condition_emb 由 store 统一生成
            A.append([w.mlp.forward(qv, ce)[k] for k in ("time", "semantic", "frequency", "task")])
            B.append(list(p))
        A, B = np.asarray(A), np.asarray(B)
        mae = float(np.abs(A - B).mean())
        cors = [float(np.corrcoef(A[:, i], B[:, i])[0, 1]) for i in range(4)]
        return mae, cors

    tr_mae, tr_cor = agree(tr_ds, tr_priors)
    te_mae, te_cor = agree(te_ds, te_priors) if te_ds else (float("nan"), [float("nan")] * 4)
    dims = ("time", "semantic", "frequency", "task")
    print(f"训练集  MAE={tr_mae:.4f}  各维相关 " + " ".join(f"{d}={c:.3f}" for d, c in zip(dims, tr_cor)))
    print(f"测试集  MAE={te_mae:.4f}  各维相关 " + " ".join(f"{d}={c:.3f}" for d, c in zip(dims, te_cor)))
    print(f"（对照：DEFAULT_WEIGHTS={DEFAULT_WEIGHTS}；均匀分布={1/4:.3f}/维）")

    # ---- ⑤ 存盘 ----
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    w.save_ckpt(str(out))
    print(f"ckpt -> {out}")
    print("在 YAML 里加 `mlp_ckpt: %s` 即可让推理侧加载。" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
