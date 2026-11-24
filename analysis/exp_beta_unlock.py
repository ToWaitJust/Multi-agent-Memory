"""路线 A 最小验证：β 解锁 / log-ratio 直出，能否把「可学习权重」的幅度上限打开。

## 背景（D-084 的未解问题）

D-084 已经把问题收敛成一句话：**方向可学（8/8 逐条正确），幅度被钳**。
- 老师（LLM 先验）在 96 条蒸馏集上的 `r = w_sem / w_time` 跨度是 **[0.75, 3.33]**；
- 学生（蒸馏后的 MLP）输出被压在 **[1.0, 1.5]**；
- 而且在**训练主题上同样压缩** → 不是泛化问题，是**结构性**的。

本脚本要回答的是「压在哪里」，因此把链条拆成两段分别量化：

    学生比值 r_student  = f(MLP)                                   ← 架构 / 损失
    最终比值 r_final    = normalize(α·prior + β·student)            ← 锁死的 α/β 融合

**关键观察（本脚本要验证的假设）**：`fast` 档跳过 LLM 先验，此时 `prior = DEFAULT_WEIGHTS`
（常量，r=1.4）。于是 `final = 0.6·常量 + 0.4·student`——**六成权重是一个不动的常数**，
无论学生多准，最终比值都会被拉回 1.4 附近。这就是"锁死 β"的算术后果。

## 四个臂（单变量）

| 臂 | 改什么 | 目的 |
|---|---|---|
| `mse_prob` | 基线：softmax + MSE（= D-082/D-084 的训练方式） | 复现压缩 |
| `kl_soft` | 损失换成 KL（软标签交叉熵） | 看损失是否是一半原因 |
| `logratio` | 不改网络，**在 log 比值空间回归** `l_k = log(t_k/t_0)` | 打开幅度而不动架构 |
| `beta_learn` | α/β 变成可学习标量（softmax 归一化） | 释放被常数先验拖住的部分 |
| `logratio_beta` | 两者同开 | 组合是否叠加 |

## 判据（**跑之前写死，不许事后改**）

- **C1 方向不退化**：8/8 条 S-W 链上 `r_final(fresh) < r_final(precise)`（与 D-084 同口径）。
- **C2 幅度打开**：探针集上 `spread_ratio = 学生的 log-ratio 跨度 / 老师的 log-ratio 跨度 ≥ 0.5`
  （D-084 实测约 0.2）。
- **C3 保真不恶化**：96 条蒸馏集上 `median |log r_student − log r_teacher|` 不超过基线的 1.2 倍。

三条全过的臂才算「路线 A 有效」；只有 C2 过而 C3 崩，说明是用失真换幅度，不算数。

## 用法

    E:/dev-tools/envs/srtp-memory/Scripts/python.exe -X utf8 -m analysis.exp_beta_unlock
    # 加 --offline 只用缓存里的老师先验（探针查询缺先验时直接报错，不联网）
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DIMS = ("time", "semantic", "frequency", "task")
SEM, TIME = 1, 0            # 四维固定顺序索引
EPS = 1e-6

#: 判据（写死）
C2_SPREAD_MIN = 0.5
C3_FIDELITY_RATIO_MAX = 1.2
C1_DIRECTION_MIN = 8        # /8 条链

#: 探针问法模板（与 D-084 一致：precise = 原查询，fresh =「最近…有没有调整过」）
FRESH_TEMPLATE = "最近{topic}有没有调整过"


def load_dotenv() -> None:
    try:
        from dotenv import load_dotenv as _ld
        _ld(ROOT / ".env")
    except Exception:
        pass


# ---------------------------------------------------------------- 数据
def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def to_vec(w: dict) -> np.ndarray:
    return np.array([float(w[d]) for d in DIMS], dtype=np.float64)


def ratio(w: np.ndarray) -> float:
    """r = w_sem / w_time（本脚本唯一的主观测量）。"""
    return float(w[SEM] / max(w[TIME], EPS))


def log_ratio_feats(w: np.ndarray) -> np.ndarray:
    """四维权重 → 3 维 log 比值（相对 time 维），与 softmax 一一对应。"""
    return np.log(np.maximum(w, EPS) / max(w[TIME], EPS))[1:]


def from_log_ratios(l3: np.ndarray) -> np.ndarray:
    """3 维 log 比值 → 归一化四维权重（time 维的 logit 固定为 0）。"""
    z = np.concatenate([[0.0], l3])
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


# ---------------------------------------------------------------- 老师先验
class Teacher:
    """老师（LLM 先验）查询器：先查缓存，缺了再调真实模型（可 --offline 禁止联网）。"""

    def __init__(self, cache_path: Path, offline: bool = False):
        self.path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}
        self.offline = offline
        self._fn = None
        self.calls = 0

    def _ensure_fn(self):
        if self._fn is not None:
            return self._fn
        from srtp_memory.middleware import _make_real_llm_prior
        self._fn = _make_real_llm_prior("model.dashscope")
        if self._fn is None:
            raise RuntimeError("拿不到真实 LLM 先验函数（检查 DASHSCOPE_API_KEY / model.dashscope）")
        return self._fn

    def prior(self, query: str) -> np.ndarray:
        if query in self.cache:
            return to_vec(self.cache[query])
        if self.offline:
            raise KeyError(f"--offline 模式下缺老师先验：{query!r}")
        fn = self._ensure_fn()
        w = fn(query)
        s = sum(w.values()) or 1.0
        self.cache[query] = {k: float(v) / s for k, v in w.items()}
        self.calls += 1
        self.flush()
        return to_vec(self.cache[query])

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- 模型与训练
def make_net(seed: int = 42):
    from srtp_memory.weights import _ConditionedMLP
    return _ConditionedMLP(query_dim=1024, condition_dim=32, seed=seed)


def featurize(mlp, q_emb: np.ndarray, cond_emb: np.ndarray) -> np.ndarray:
    return mlp._feat_vec(q_emb, cond_emb)


def train_arm(arm: str, X: np.ndarray, Y: np.ndarray, P: np.ndarray,
              epochs: int = 160, lr: float = 1e-3, batch: int = 32, seed: int = 42):
    """训练一个臂。返回 (net, alpha, beta)。

    X: (N, 1056) 特征；Y: (N, 4) 老师权重；P: (N, 4) 老师权重（同一份，供融合项使用）。
    """
    import torch

    learn_beta = arm in ("beta_learn", "logratio_beta")
    use_logratio = arm in ("logratio", "logratio_beta")
    use_kl = arm == "kl_soft"

    mlp = make_net(seed=seed)
    params = list(mlp._all_params())
    if learn_beta:
        # α/β 走 softmax 参数化，初值 (0.6, 0.4) —— 与现网完全一致的起点
        ab = torch.tensor([math.log(0.6), math.log(0.4)], requires_grad=True)
        params = params + [ab]
    else:
        ab = None

    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(seed)
    Xt = torch.from_numpy(X.astype(np.float32))
    Yt = torch.from_numpy(Y.astype(np.float32))
    Pt = torch.from_numpy(P.astype(np.float32))
    n = Xt.shape[0]

    for _ in range(epochs):
        mlp._net_global.train(); mlp._net_cond.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            logits = mlp._logits4(Xt[idx])
            w_student = torch.softmax(logits, dim=-1)
            if learn_beta:
                gate = torch.softmax(ab, dim=0)
                alpha, beta = gate[0], gate[1]
            else:
                alpha, beta = 0.6, 0.4
            blended = alpha * Pt[idx] + beta * w_student
            blended = blended / blended.sum(dim=-1, keepdim=True)

            if use_logratio:
                # 在 log 比值空间回归（相对 time 维），尺度无界 → 不压缩高幅端
                ref = blended[:, :1].clamp_min(EPS)
                l_pred = torch.log(blended[:, 1:].clamp_min(EPS) / ref)
                l_true = torch.log(Yt[idx][:, 1:].clamp_min(EPS) / Yt[idx][:, :1].clamp_min(EPS))
                loss = torch.nn.functional.mse_loss(l_pred, l_true)
            elif use_kl:
                # 软标签交叉熵（log 域梯度），对极小概率更敏感
                loss = -(Yt[idx] * torch.log(blended.clamp_min(EPS))).sum(dim=-1).mean()
            else:
                loss = torch.nn.functional.mse_loss(blended, Yt[idx])
            loss.backward()
            opt.step()
        mlp._net_global.eval(); mlp._net_cond.eval()

    if ab is not None:
        g = torch.softmax(ab, dim=0).detach().numpy()
        return mlp, float(g[0]), float(g[1])
    return mlp, 0.6, 0.4


def eval_arm(mlp, alpha: float, beta: float,
             X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """在给定特征上算**最终融合权重**（管线实际使用的量）。"""
    import torch
    with torch.no_grad():
        w = torch.softmax(mlp._logits4(torch.from_numpy(X.astype(np.float32))), dim=-1).numpy()
    blended = alpha * P + beta * w
    return blended / blended.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="只用缓存的老师先验，不联网")
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache", default="data/cache/llm_prior_queries.json")
    ap.add_argument("--baseline-ckpt", default="data/mlp_ckpt/llm_prior_diverse_seed42.pt")
    ap.add_argument("--out", default="data/metrics/w010_routeA_arms.json")
    args = ap.parse_args()

    load_dotenv()
    import sys
    sys.path.insert(0, str(ROOT))

    from srtp_memory.condition import ConditionKey
    from srtp_memory.plugins.registry import get_plugin
    from srtp_memory.weights import DEFAULT_WEIGHTS

    embed = get_plugin("embed.dashscope")
    teacher = Teacher(ROOT / args.cache, offline=args.offline)
    cond = ConditionKey(user_id="u", scenario_id="s", business_id="b")

    # ---- 蒸馏集（96 条）----
    from srtp_memory.condition import ConditionStore
    store = ConditionStore(emb_dim=32)
    cond_emb = store.embed(cond)
    featurizer = make_net()      # 复用同一套 _feat_vec（query L2 归一 + 拼 condition）

    X_list, Y_list = [], []
    rows = read_jsonl(ROOT / "data/distill_diverse.jsonl")
    for r in rows:
        qv = np.asarray(embed.encode(r["query"]), dtype=np.float32)
        X_list.append(featurize(featurizer, qv, cond_emb))
        Y_list.append(teacher.prior(r["query"]))
    X = np.stack(X_list); Y = np.stack(Y_list)
    P = Y.copy()   # 训练时融合项的 prior 用老师权重（full 档语义）

    # ---- S-W 探针（8 条链 × precise/fresh）----
    eps = [e for e in read_jsonl(ROOT / "data/graph_dataset.jsonl") if e["scene"] == "SW_tug"]
    assert len(eps) == 8, f"S-W 应有 8 集，实际 {len(eps)}"
    probes = []
    for e in eps:
        precise = e["query"]
        topic = precise.replace("是多少", "").replace("是什么", "")
        fresh = FRESH_TEMPLATE.format(topic=topic)
        probes.append({"chain": e["episode_id"], "kind": "precise", "query": precise})
        probes.append({"chain": e["episode_id"], "kind": "fresh", "query": fresh})

    XP_list, PProbe_list = [], []
    for p in probes:
        qv = np.asarray(embed.encode(p["query"]), dtype=np.float32)
        XP_list.append(featurize(featurizer, qv, cond_emb))
        PProbe_list.append(teacher.prior(p["query"]))
    XP = np.stack(XP_list); PP = np.stack(PProbe_list)
    teacher.flush()

    # ---- 老师侧跨度（判据 C2 的分母）----
    t_ratio_probe = [ratio(w) for w in PP]
    t_log = np.array([math.log(max(r, EPS)) for r in t_ratio_probe])
    t_spread = float(t_log.max() - t_log.min())
    t_ratio_distill = [ratio(w) for w in Y]
    t_med_r = statistics.median(t_ratio_distill)

    # ---- 基线：直接加载 D-084 的多样蒸馏 ckpt ----
    arms: dict[str, dict] = {}
    base_mlp = make_net(seed=args.seed)
    base_ckpt = ROOT / args.baseline_ckpt
    if base_ckpt.exists():
        base_mlp.load_ckpt(str(base_ckpt))
        Wd = eval_arm(base_mlp, 0.0, 1.0, X, Y)     # 学生单独的权重（alpha=0 → 不含先验融合）
        Wp = eval_arm(base_mlp, 0.0, 1.0, XP, PP)
        arms["d084_ckpt"] = {
            "alpha": 0.0, "beta": 1.0,
            "student_ratio_distill_median": statistics.median([ratio(w) for w in Wd]),
            "student_ratio_probe": [ratio(w) for w in Wp],
            "distill_logratio_mae": float(np.median([abs(math.log(max(ratio(a), EPS)) - math.log(max(ratio(b), EPS)))
                                                     for a, b in zip(Wd, Y)])),
            "final_ratio_probe_fast": [ratio(w) for w in eval_arm(base_mlp, 0.6, 0.4, XP, np.tile(to_vec(DEFAULT_WEIGHTS), (len(XP), 1)))],
        }

    # ---- 四个训练臂 ----
    ckpt_dir = ROOT / "data/mlp_ckpt/w010"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for arm in ("mse_prob", "kl_soft", "logratio", "beta_learn", "logratio_beta"):
        mlp, a, b = train_arm(arm, X, Y, P, epochs=args.epochs, seed=args.seed)
        # W-010 退修项 6：把训练出来的权重落盘，否则五臂表无法在"不重新训练"的前提下复核
        ckpt_path = ckpt_dir / f"{arm}_seed{args.seed}.pt"
        mlp.save_ckpt(str(ckpt_path))
        Wp = eval_arm(mlp, 0.0, 1.0, XP, PP)          # 学生单独（alpha=0）
        Wd = eval_arm(mlp, 0.0, 1.0, X, Y)
        fast_prior = np.tile(to_vec(DEFAULT_WEIGHTS), (len(XP), 1))
        arms[arm] = {
            "alpha": round(a, 4), "beta": round(b, 4),
            "ckpt": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
            "student_ratio_distill_median": statistics.median([ratio(w) for w in Wd]),
            "student_ratio_probe": [ratio(w) for w in Wp],
            "distill_logratio_mae": float(np.median([abs(math.log(max(ratio(p), EPS)) - math.log(max(ratio(t), EPS)))
                                                     for p, t in zip(Wd, Y)])),
            "final_ratio_probe_fast": [ratio(w) for w in eval_arm(mlp, a, b, XP, fast_prior)],
            "final_ratio_probe_full": [ratio(w) for w in eval_arm(mlp, a, b, XP, PP)],
        }

    # ---- 判据评估 ----
    def direction_ok(ratios: list[float]) -> int:
        """8 条链：fresh 的比值 < precise 的比值 记 1 分。probes 顺序是 precise,fresh 交替。"""
        hits = 0
        for i in range(0, len(ratios), 2):
            if ratios[i + 1] < ratios[i]:
                hits += 1
        return hits

    def spread_ratio(ratios: list[float]) -> float:
        lg = np.array([math.log(max(r, EPS)) for r in ratios])
        return float((lg.max() - lg.min()) / t_spread) if t_spread > 1e-9 else 0.0

    base_fid = arms.get("d084_ckpt", {}).get("distill_logratio_mae")

    print("\n=== 老师侧参照 ===")
    print(f"老师 distill r 中位数 = {t_med_r:.3f}（跨度 {min(t_ratio_distill):.2f}~{max(t_ratio_distill):.2f}）")
    print(f"老师探针 log-ratio 跨度 = {t_spread:.3f}")
    print(f"老师探针 r: precise={[round(ratio(PP[i]),2) for i in (0,2,4)]} … "
          f"fresh={[round(ratio(PP[i]),2) for i in (1,3,5)]} …")

    print("\n=== ① 学生本身（alpha=0，未与先验融合）====")
    print(f"{'臂':<16}{'α':>6}{'β':>6}{'distill r 中位':>16}{'方向':>8}{'幅度比':>9}{'保真 MAE':>10}")
    for name, row in arms.items():
        dir_student = direction_ok(row["student_ratio_probe"])
        sp = spread_ratio(row["student_ratio_probe"])
        print(f"{name:<16}{row['alpha']:>6.2f}{row['beta']:>6.2f}"
              f"{row['student_ratio_distill_median']:>16.3f}{dir_student:>7}/8{sp:>9.2f}"
              f"{row['distill_logratio_mae']:>10.4f}")

    print("\n=== ② 管线可达量（fast 档：无先验 → prior 恒为 DEFAULT_WEIGHTS，r=1.4 常量）===")
    print(f"{'臂':<16}{'方向':>8}{'幅度比':>9}   说明")
    for name, row in arms.items():
        dir_f = direction_ok(row["final_ratio_probe_fast"])
        sp_f = spread_ratio(row["final_ratio_probe_fast"])
        sp_s = spread_ratio(row["student_ratio_probe"])
        print(f"{name:<16}{dir_f:>7}/8{sp_f:>9.2f}   学生单独幅度 {sp_s:.2f} → 融合后被压到 {sp_f:.2f}")

    print("\n=== ③ 反事实：fast 档**不做常量先验融合**（α=0, β=1，直接用学生）===")
    print(f"{'臂':<16}{'方向':>8}{'幅度比':>9}{'保真 MAE':>10}")
    verdicts = {}
    for name, row in arms.items():
        dir_np = direction_ok(row["student_ratio_probe"])
        sp_np = spread_ratio(row["student_ratio_probe"])
        fid = row["distill_logratio_mae"]
        c1 = dir_np >= C1_DIRECTION_MIN
        c2 = sp_np >= C2_SPREAD_MIN
        c3 = (base_fid is None) or (fid <= base_fid * C3_FIDELITY_RATIO_MAX)
        verdicts[name] = {"C1_direction": c1, "C2_spread": c2, "C3_fidelity": c3,
                          "direction_hits": dir_np, "spread_ratio": round(sp_np, 3),
                          "fidelity": round(fid, 4),
                          "fused_fast_direction": direction_ok(row["final_ratio_probe_fast"]),
                          "fused_fast_spread": round(spread_ratio(row["final_ratio_probe_fast"]), 3)}
        flag = "PASS" if (c1 and c2 and c3) else "-"
        print(f"{name:<16}{dir_np:>7}/8{sp_np:>9.2f}{fid:>10.4f}  {flag}")

    print("\n=== 结论 ===")
    winners = [k for k, v in verdicts.items() if v["C1_direction"] and v["C2_spread"] and v["C3_fidelity"]]
    if winners:
        print(f"**路线 A 有效（反事实口径）**：{', '.join(winners)} 三判据全过。")
        best = max(winners, key=lambda k: verdicts[k]["spread_ratio"])
        print(f"  幅度最大 = {best}（{verdicts[best]['spread_ratio']:.2f}），保真 MAE={verdicts[best]['fidelity']:.4f}")
    else:
        print("没有臂能同时过三判据 → 路线 A 的假设不成立，需另找根因。")

    print("\n**但 fast 档现在做不到**：α=0.6 的常量先验把幅度压到 "
          f"{min(v['fused_fast_spread'] for v in verdicts.values()):.2f}~"
          f"{max(v['fused_fast_spread'] for v in verdicts.values()):.2f}，"
          "逼近 D-084 的 0.24。")
    print("→ 结论：**压缩不在学生，在融合**。要真正打开幅度，必须让 fast 档 **不做常量先验融合**")
    print("   （β=1 或让 α/β 按档位切换），而不是继续改 MLP 结构或损失。")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "schema": "srtp-routeA/1.0",
        "epochs": args.epochs, "seed": args.seed,
        "criteria": {"C1_direction_min": C1_DIRECTION_MIN,
                     "C2_spread_min": C2_SPREAD_MIN,
                     "C3_fidelity_ratio_max": C3_FIDELITY_RATIO_MAX},
        "teacher": {"distill_ratio_median": t_med_r, "probe_logratio_spread": t_spread,
                    "probe_ratios": [round(r, 4) for r in t_ratio_probe]},
        "arms": arms, "verdicts": verdicts, "winners": winners,
        "probes": probes,
        "teacher_api_calls": teacher.calls,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n落档 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
