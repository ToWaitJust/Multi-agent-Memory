# -*- coding: utf-8 -*-
"""Q4 run_manifest 生成器。

为五组消融实验生成结构化可复现档案：脚本、关键参数、判据（事先写死）、
主结果、输入数据 sha256 指纹、落盘 commit。输出 data/run_manifest.json。

设计原则：
- 主结果数字为收口时人工核对值（来源=实验 stdout + 06 消融叙事文档），
  manifest 里标注 provenance；
- 数据指纹覆盖实验的全部输入（语料/GT/缓存），重跑前可先比对指纹判断
  语料是否漂移；
- commit 取各脚本文件在 git 中的最后提交，与实验实际运行时的 commit 可能
  有细微差异（实验后文档提交），如实标注。
"""
import hashlib
import json
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, ".."))
OUT = os.path.join(ROOT, "docs", "thesis", "run_manifest.json")  # data/ 被 gitignore, 档案入 docs


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(rel_path: str) -> str:
    try:
        r = subprocess.run(
            ["git", "log", "-1", "--format=%h %ad", "--date=short", "--", rel_path],
            cwd=ROOT, capture_output=True, text=True, timeout=15)
        return r.stdout.strip() or "uncommitted"
    except Exception as e:  # noqa: BLE001
        return f"error:{e}"


def fp(rel: str) -> dict:
    """数据文件指纹。"""
    p = os.path.join(ROOT, rel)
    if not os.path.isfile(p):
        return {"path": rel, "missing": True}
    return {"path": rel, "sha256": sha256_file(p),
            "bytes": os.path.getsize(p)}


# ---------------- 五组消融档案 ----------------
EXPERIMENTS = [
    {
        "id": "ablation-1-graph-source-selection",
        "title": "graph 跨会话选源（图偏置 vs 静态基线）",
        "script": "experiments/exp_significance.py",
        "key_params": {"S_seeds": 10, "scenes": 10, "rounds": 20,
                       "bootstrap": {"B": 10000, "unit": "seed_x_round",
                                     "N": 200, "method": "paired"},
                       "correction": "Bonferroni 0.0167 (3 主对比)"},
        "criteria_prefixed": "graph-static >0 且 p<0.05（Bonferroni 校正后仍过）",
        "main_result": {"delta": 0.027, "ci95": [0.016, 0.039], "p": "<0.001",
                        "stratified": {"revisit": "+0.053 p<0.001",
                                       "first_visit": "+0.000"}},
        "inputs": ["data/real_corpus/corpus.jsonl",
                   "data/real_exam/gt_necessity.json",
                   "data/real_exam/queries_ext.json",
                   "data/real_exam/gt_necessity_ext.json"],
        "provenance": "stdout + 06_ablation_narrative.md §2",
    },
    {
        "id": "ablation-2-bandit-semantic-gating",
        "title": "bandit 跨主题泄漏 + 语义门控修法（τ 扫描）",
        "script": "experiments/exp_gate_gating.py",
        "key_params": {"tau_scan": [0.3, 0.5, 0.7], "scene": "significance 考场",
                       "N": 200},
        "criteria_prefixed": "τ 档 PASS 判据=首访泄漏归零 且 复访增益不低于无门控",
        "main_result": {"tau_pass": [0.5, 0.7],
                        "tau05_revisit": "+0.129 (无门控 2 倍)",
                        "first_visit_leak": "归零",
                        "global": "+0.066 p<0.001"},
        "inputs": ["data/real_corpus/corpus.jsonl",
                   "data/real_exam/gt_necessity.json",
                   "data/real_exam/queries_ext.json",
                   "data/real_exam/gt_necessity_ext.json"],
        "provenance": "stdout + 02 文档 §5.6 + 06 文档 §3",
    },
    {
        "id": "ablation-3-gate-graph-combination",
        "title": "gate+graph 组合臂协同确认（both_gate）",
        "script": "experiments/exp_gate_comb.py",
        "key_params": {"S_seeds": 10, "scenes": 10, "rounds": 20, "N": 200,
                       "tau": 0.5, "arms": ["static", "graph", "bandit",
                                            "both", "both_gate"]},
        "criteria_prefixed": ("C1 组合>static p<0.05；C2 组合>最强单臂；"
                              "C3 首访无泄漏；C4 组合>graph（协同）"),
        "main_result": {"both_gate-static": {"delta": 0.084,
                                             "ci95": [0.065, 0.103],
                                             "p": "<0.001"},
                        "both_gate-graph": {"delta": 0.058,
                                            "ci95": [0.042, 0.074],
                                            "p": "<0.001"},
                        "both-static": "+0.001 n.s.（裸组合对照）",
                        "revisit": "+0.163", "first_visit": "+0.005"},
        "inputs": ["data/real_corpus/corpus.jsonl",
                   "data/real_exam/gt_necessity.json",
                   "data/real_exam/queries_ext.json",
                   "data/real_exam/gt_necessity_ext.json"],
        "provenance": "stdout + 06 文档 §3",
    },
    {
        "id": "ablation-4-compression-disclosure-long",
        "title": "压缩披露形态（诚实口径 C@B，长语料考场）",
        "script": "experiments/exp_e7_long.py",
        "key_params": {"corpus": "corpus_long-v1 (32 docs, 零幻觉拼接)",
                       "budget_tokens": [3000, 6000, 10000, 16000],
                       "condense": "qaw960 (query-aware)",
                       "metric": "C@B 诚实口径 (evidence-long-v1 retain)"},
        "criteria_prefixed": ("qaw_fixed>static 各档 p<0.05；"
                              "16000 档预期无差异（预算充裕对照）"),
        "main_result": {"3000": "+0.246 p<0.001 (8.5x)",
                        "6000": "+0.168 p<0.001",
                        "10000": "+0.201 p<0.001",
                        "16000": "无差异（一致性合理）",
                        "negative_subresult": "跨轮展开零增益（信号-收益错位，入册）"},
        "inputs": ["data/real_corpus/corpus.jsonl",
                   "data/real_corpus/corpus_long.jsonl",
                   "data/real_corpus/corpus_long_meta.json",
                   "data/real_corpus/summaries_long.json",
                   "data/real_exam/gt_evidence_long.json",
                   "data/real_exam/gt_necessity.json",
                   "data/real_exam/queries_ext.json",
                   "data/real_exam/gt_necessity_ext.json"],
        "provenance": "stdout + 06 文档 §4-§5 + commit 6da413a",
    },
    {
        "id": "ablation-5-conditioned-precheck",
        "title": "条件化信号两级预检（余弦代理 + LLM 先验）",
        "script": "experiments/diag_cond_signal_llm.py",
        "key_params": {"method": "双中心化残差交互检验 + 同值重排零分布",
                       "matrix": "232 memories x 10 conditions",
                       "llm_calls": 240},
        "criteria_prefixed": "交互 SS 显著大于重排零分布（p<0.05）才实施四臂",
        "main_result": {"cosine_proxy": "SS_int 14.81 << 18.75 (p=1.0)",
                        "llm_prior": "SS_int 6973 << 7453 (p=1.0)",
                        "verdict": "考场无翻转结构 → 离线线关闭，立项 E5-conflict"},
        "inputs": ["data/real_corpus/corpus.jsonl",
                   "data/real_exam/cond_llm_scores.json"],
        "provenance": "stdout + 07_e5_conditioned_design.md §4.2",
    },
]


def embedding_env() -> dict:
    """embedding 环境指纹：模型名 + 向量缓存快照聚合哈希。

    防两类漂移（2026-11-09）：① 跨模型坐标系混用（缓存 key 含模型名隔离）；
    ② **厂商静默更新同名模型权重**——落盘缓存即当时快照，聚合哈希可检测
    缓存文件是否被意外增删改。"""
    import glob as _glob
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from infra.embedding import DashScopeEmbedder
    emb = DashScopeEmbedder()
    d = str(emb.cache_dir)
    files = sorted(_glob.glob(os.path.join(d, "*.npy")))
    agg = hashlib.sha1()
    for f in files:
        agg.update(hashlib.sha1(open(f, "rb").read()).hexdigest().encode())
    return {"model": emb.model, "cache_dir": d, "n_vectors": len(files),
            "snapshot_digest": agg.hexdigest()[:16],
            "note": "同名模型可能被厂商静默更新；快照哈希不一致 = 向量已非当时版本"}


def main():
    entries = []
    for exp in EXPERIMENTS:
        e = dict(exp)
        e["script_commit"] = git_commit(exp["script"])
        e["input_fingerprints"] = [fp(rel) for rel in exp["inputs"]]
        entries.append(e)

    manifest = {
        "schema": "srtp-v2-run-manifest/1.0",
        "generated_note": "主结果为收口人工核对值; 数据指纹可重跑前比对漂移",
        "embedding_env": embedding_env(),
        "experiments": entries,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    n_ok = sum(1 for e in entries
               for fpd in e["input_fingerprints"] if not fpd.get("missing"))
    n_total = sum(len(e["input_fingerprints"]) for e in entries)
    print(f"manifest -> {OUT}")
    print(f"experiments: {len(entries)}, fingerprints: {n_ok}/{n_total} ok")
    for e in entries:
        miss = [d["path"] for d in e["input_fingerprints"] if d.get("missing")]
        print(f"  {e['id']}: script_commit={e['script_commit']}"
              + (f" MISSING={miss}" if miss else ""))


if __name__ == "__main__":
    main()
