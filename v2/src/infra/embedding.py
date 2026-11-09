"""DashScope text-embedding-v4 封装 + 落盘缓存（可复现）。

缓存 key = sha1(model + text)；命中读 .npy，miss 调 API 后落盘。
真实 embedding，非占位向量。DASHSCOPE_API_KEY 从环境变量/.env 读取。
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List, Optional

import numpy as np

DEFAULT_MODEL = os.environ.get("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4")
# 模型切换说明（2026-11-09）：缓存 key 含模型名，天然隔离不互扰。
# - 旧实验（文档向量已缓存 v4）：查询必须同 v4，否则查询/文档跨语义空间、余弦排序失效；
# - 全新语料的新实验：可 DASHSCOPE_EMBEDDING_MODEL=qwen3.7-text-embedding-flash
#   走免费额度（实测存在，dim=1024 与 v4 同维）。
DEFAULT_DIM = 1024


class DashScopeEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL, dim: int = DEFAULT_DIM,
                 cache_dir: str = None):
        self.model = model
        self.dim = dim
        if cache_dir is None:
            # 绝对路径钉死到项目根：相对路径在 cwd 漂移时会 miss 全量重扫，
            # 一次事故就是 232 条×N 的额度（2026-11-08 额度告警后加固）
            cache_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", ".cache", "embeddings"))
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._api_key = self._resolve_api_key()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _resolve_api_key() -> Optional[str]:
        """优先环境变量，缺失时从项目根 .env 加载（不依赖 python-dotenv）。"""
        key = os.environ.get("DASHSCOPE_API_KEY")
        if key:
            return key
        d = Path(os.getcwd())
        for _ in range(5):
            envf = d / ".env"
            if envf.exists():
                for line in envf.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("DASHSCOPE_API_KEY="):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
            if d.parent == d:
                break
            d = d.parent
        return None

    def _cache_path(self, text: str) -> Path:
        h = hashlib.sha1(f"{self.model}|{text}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{h}.npy"

    def _call_api(self, texts: List[str]) -> np.ndarray:
        import dashscope
        from dashscope import TextEmbedding
        if self._api_key:
            dashscope.api_key = self._api_key
        resp = TextEmbedding.call(model=self.model, input=texts)
        if resp.status_code != 200:
            raise RuntimeError(f"DashScope embedding failed: {resp.code} {resp.message}")
        embs = [e["embedding"] for e in resp.output["embeddings"]]
        return np.asarray(embs, dtype=np.float32)

    def embed(self, texts: List[str]) -> np.ndarray:
        texts = list(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        miss_idx, miss_texts = [], []
        for i, t in enumerate(texts):
            p = self._cache_path(t)
            if p.exists():
                out[i] = np.load(p)
                self._hits += 1
            else:
                miss_idx.append(i)
                miss_texts.append(t)
        # DashScope 单次批量上限 10 条；内部自动分批，调用方无需关心
        CHUNK = 10
        for s in range(0, len(miss_texts), CHUNK):
            chunk_texts = miss_texts[s:s + CHUNK]
            chunk_idx = miss_idx[s:s + CHUNK]
            arr = self._call_api(chunk_texts)
            for j, i in enumerate(chunk_idx):
                out[i] = arr[j]
                np.save(self._cache_path(chunk_texts[j]), arr[j])
                self._misses += 1
        return out

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def stats(self) -> dict:
        return {"hits": self._hits, "misses": self._misses}
