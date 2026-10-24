"""D-066 精确到数值：对单个 episode 连跑两次 schedule_once，比对候选明细。

diag_inproc_compare 只能看到"结果翻转"，这里追问"哪个数值先变"：
逐候选打印 final score（12 位小数）+ 四维分量，定位到具体环节
（embedding / 向量索引 / attention / selector）。
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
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
        os.environ.setdefault(k.strip(), v.strip())


def build_and_run(ep: dict, group: str, cap: int, tag: str) -> dict:
    from srtp_memory.condition import ConditionKey
    from srtp_memory.config import SchedulingConfig
    from srtp_memory.middleware import MemorySchedulingMiddleware

    cfg = SchedulingConfig.load(ROOT / "config" / "ablation" / f"{group}.yaml")
    cfg.embedding_cache_dir = str(ROOT / "data" / "embed_cache")
    cfg.max_shared = cap
    cfg.top_k = cap
    cfg.budget.default_tier = "fast"
    cfg.graph.auto_link = False

    tmp = tempfile.mkdtemp()
    mid = MemorySchedulingMiddleware(
        config=cfg, user_id=ep["user_id"], session_id="s",
        resident_pool_path=os.path.join(tmp, "rp.jsonl"),
        shared_pool_path=os.path.join(tmp, "sp.json"),
        log_path=os.path.join(tmp, "m.jsonl"),
        graph_dir=os.path.join(tmp, "graph"),
    )
    for nd in ep["nodes"]:
        node = mid.graph.create_node(topic=nd["topic"], summary=nd["summary"], node_id=nd["node_id"])
        node.emb = mid.edge_builder.embed(f"{nd['topic']} {nd['summary']}")
    for ed in ep["edges"]:
        mid.graph.add_edge(ed["src"], ed["dst"], ed["type"], evidence="dataset:ground_truth_graph")
    mid.graph.persist()
    for m in ep["corpus"]:
        mid.add_memory(text=m["text"], memory_id=m["memory_id"],
                       task_tag=m["task_tag"], node_id=m["owner_node"],
                       timestamp=m.get("timestamp"), persist=False)
    mid.resident_pool.persist()

    mid.use_node(ep["cur_node"])
    cond = ConditionKey.parse(f"{ep['user_id']}|{ep['scenario']}|{ep['business']}")

    # warmup（与 run_group 保持一致）
    by_id = {m["memory_id"]: m for m in ep["corpus"]}
    ep_now = ep.get("now") or 0.0
    for k, rid in enumerate(ep["relevant"][:3], 1):
        txt = (by_id.get(rid) or {}).get("text")
        if not txt:
            continue
        mid.schedule_once(txt, task_tag=ep["task_tag"], condition=cond,
                          now=ep_now - 3600.0 * k)
    mid.refresh_edge_strength()

    res = mid.schedule_once(ep["query"], task_tag=ep["task_tag"],
                            condition=cond, now=ep_now)
    out = {
        "sources": [s["node_id"] for s in res.sources],
        "kept": [m.memory_id for m in res.kept],
        "src_scores": ({k: round(float(v), 12) for k, v in res.src_scores.items()}
                       if isinstance(getattr(res, "src_scores", None), dict) else None),
        "weights": ({k: round(float(v), 12) for k, v in res.weights.items()}
                    if isinstance(getattr(res, "weights", None), dict) else None),
        "cands": [],
    }
    # 首次运行顺带报一下 res 上有哪些字段，便于取到真实分数容器
    if os.environ.get("DW_SHOW_FIELDS") == "1":
        print("res fields:", sorted(vars(res).keys()) if hasattr(res, "__dict__") else dir(res))
        for k in ("scored", "scores", "ranked", "pool"):
            v = getattr(res, k, None)
            if v is not None:
                try:
                    head = v[0]
                    print(f"  res.{k}[0] type={type(head).__name__}")
                    print("  sample:", repr(head)[:300])
                except Exception as e:
                    print(f"  res.{k} = {repr(v)[:200]} ({e})")

    sc_list = getattr(res, "scored", None)
    if sc_list:
        rows_src = sc_list
    else:
        rows_src = res.candidates
    for c in rows_src[:12]:
        if isinstance(c, dict):
            mem = c.get("memory")
            cid = getattr(mem, "memory_id", None) or c.get("memory_id")
            sc = c.get("score") or {}
        else:
            cid = getattr(c, "memory_id", None)
            sc = getattr(c, "score", None) or {}
        sc = dict(sc) if hasattr(sc, "get") else {}
        out["cands"].append({
            "id": cid,
            "final": round(float(sc.get("final", 0.0)), 12),
            "dims": {k: round(float(v), 10) for k, v in sc.items() if k != "final"},
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/locomo_conv0.jsonl")
    ap.add_argument("--episode", default="lc0_0008")
    ap.add_argument("--group", default="graph_g4_sem5")
    ap.add_argument("--cap", type=int, default=3)
    args = ap.parse_args()

    load_dotenv_simple()
    ep = None
    for line in (ROOT / args.dataset).read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("episode_id") == args.episode or d.get("idx") == args.episode:
            ep = d
            break
    if ep is None:
        raise SystemExit(f"找不到 episode {args.episode}")

    a = build_and_run(ep, args.group, args.cap, "A")
    b = build_and_run(ep, args.group, args.cap, "B")

    print(f"sources A={a['sources']}\n        B={b['sources']}")
    print(f"kept    A={a['kept']}\n        B={b['kept']}")
    print("\n候选明细（前 12，按 final 降序）")
    ndiff = 0
    for i, (ca, cb) in enumerate(zip(a["cands"], b["cands"])):
        same = (ca["id"] == cb["id"]) and abs((ca["final"] or 0) - (cb["final"] or 0)) < 1e-12
        flag = "  " if same else "✗ "
        ndiff += 0 if same else 1
        print(f"{flag}{i:2d} A {ca['id'][:14]:<14} final={ca['final']}  dims={ca['dims']}")
        if not same:
            print(f"   B {cb['id'][:14]:<14} final={cb['final']}  dims={cb['dims']}")
    print(f"\n候选差异行数：{ndiff}/{len(a['cands'])}")
    return 0 if ndiff == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
