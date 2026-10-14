"""D-066 元凶定位：embedding 数值是否在「API 直得 / 落盘再读回 / 跨进程」之间逐位一致。

三组对照：
  A. 同一进程内连续两次 API 调用（cache_dir=None）→ 检验 **DashScope API 自身是否稳定**
  B. 落盘 → 重新实例化读回 → 与 API 值逐位比较 → 检验 **缓存读写是否有损**
  C. 全新进程再读同一份缓存 → 检验 **跨进程一致性**

只要任一环节不一致，后续的余弦相似度就会有尾数抖动 → 并列分数 tie-break 翻转 →
MRR/NDCG 在多次运行间波动（D-052 遗留现象）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXTS_FILE = ROOT / "data" / "runs" / "_embed_probe_texts.json"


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


def sample_texts(n: int = 8):
    """从 LoCoMo 语料里取若干条真实文本做探针。"""
    p = ROOT / "data" / "locomo_conv0.jsonl"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            ep = json.loads(line)
        except Exception:
            continue
        for m in (ep.get("corpus") or [])[:3]:
            t = m.get("text") or ""
            if 6 < len(t) < 120:
                out.append(t)
        if len(out) >= n:
            break
    return out[:n]


def run():
    load_dotenv_simple()
    from srtp_memory.plugins.infra.embedding_impls import DashScopeEmbedding

    texts = sample_texts()
    TEXTS_FILE.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    print(f"探针文本 {len(texts)} 条\n")

    # A. API 自身稳定性（无缓存实例，连续两次真实调用）
    e_nocache = DashScopeEmbedding(dim=1024, cache_dir=None)
    a1 = [e_nocache.encode(t) for t in texts]
    a2 = [e_nocache.encode(t) for t in texts]   # 二次调用（不走缓存 → 真发请求）
    dA = [int((x.tobytes() != y.tobytes())) for x, y in zip(a1, a2)]
    print(f"A. 同进程两次 API 调用 bit 差异条数 = {sum(dA)}/{len(dA)}")

    # B. 落盘 → 读回
    probe_dir = ROOT / "data" / "embed_cache_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    for f in probe_dir.glob("*.jsonl"):
        os.remove(f)
    e_w = DashScopeEmbedding(dim=1024, cache_dir=str(probe_dir))
    w1 = [e_w.encode(t) for t in texts]
    e_r = DashScopeEmbedding(dim=1024, cache_dir=str(probe_dir))
    r1 = [e_r.encode(t) for t in texts]
    dB = [int((x.tobytes() != y.tobytes())) for x, y in zip(w1, r1)]
    print(f"B. 落盘→读回 bit 差异条数 = {sum(dB)}/{len(dB)}")
    if sum(dB):
        i = dB.index(1)
        diff = (w1[i].astype("float64") - r1[i].astype("float64"))
        print(f"   首条最大绝对误差 = {abs(diff).max():.3e}（float32 ULP 量级 = 1e-7）")

    # 打印本次基准供子进程比对
    sig = [float(v.astype("float64").sum()) for v in r1]
    print(f"   读回向量求和指纹 = {[round(s, 10) for s in sig[:4]]} ...")


def child_read():
    """子进程：只读缓存，打印同样的指纹。"""
    from srtp_memory.plugins.infra.embedding_impls import DashScopeEmbedding
    texts = json.loads(TEXTS_FILE.read_text(encoding="utf-8"))
    probe_dir = ROOT / "data" / "embed_cache_probe"
    e = DashScopeEmbedding(dim=1024, cache_dir=str(probe_dir))
    vs = [e.encode(t) for t in texts]
    sig = [round(float(v.astype("float64").sum()), 10) for v in vs]
    print("CHILD_SIG " + json.dumps(sig))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        load_dotenv_simple()
        child_read()
    else:
        run()
        # C. 跨进程
        p = subprocess.run([sys.executable, __file__, "--child"],
                           cwd=str(ROOT), capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        line = [l for l in p.stdout.splitlines() if l.startswith("CHILD_SIG")]
        if line:
            print("C. 子进程读回指纹 = " + line[0][len("CHILD_SIG "):][:90] + " ...")
        else:
            print("C. 子进程失败：", p.stderr[-300:])
