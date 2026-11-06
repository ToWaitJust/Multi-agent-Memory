"""最小 LLM 客户端（DeepSeek OpenAI 兼容接口）。

教训全部继承（D-059/D-060 实测，勿重犯）：
- 模型名只有 `deepseek-flash` / `deepseek-v4-pro`（其他名 HTTP 400）；
- deepseek-flash 默认开深度思考，思考 token 吃光 max_tokens → content 空串，
  必须传 extra_body={"thinking": {"type": "disabled"}}（本后端专用参数名，
  DashScope 是 thinking_enable，两者不兼容、传错静默忽略）。
- key 缺失：raise 明确错误（GT 标注是强依赖，不静默降级——标注错不如不跑）。

身份登记（02 §5.8 参数户口）：本模块 0 可调参数（模型/温度=标注协议的一部分，
随 gt_necessity 协议落盘，不属调度器超参）。
"""
from __future__ import annotations

import json
import os
import sys
from typing import List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(_ROOT, "..", ".env"))


class DeepSeekLLM:
    def __init__(self, model: str = "deepseek-flash",
                 api_key_env: str = "DEEPSEEK_API_KEY",
                 base_url: str = "https://api.deepseek.com"):
        from openai import OpenAI  # 延迟 import，避免无 key 环境启动即炸
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(
                f"{api_key_env} 未配置：necessity GT 标注是强依赖 LLM 的任务，"
                "按纪律不静默降级（标注错误比不标注更糟）。")
        self.client = OpenAI(api_key=key, base_url=base_url)
        self.model = model
        self.n_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def chat(self, system: str, user: str, max_tokens: int = 512,
             temperature: float = 0.0) -> str:
        """单轮补全。temperature=0 + 落盘协议 = 确定性标注（可复核）。"""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body={"thinking": {"type": "disabled"}},  # D-060：防思考吃光 token
        )
        self.n_calls += 1
        if resp.usage:
            self.total_prompt_tokens += resp.usage.prompt_tokens
            self.total_completion_tokens += resp.usage.completion_tokens
        content = resp.choices[0].message.content or ""
        if not content.strip():
            raise RuntimeError("LLM 返回空 content（检查 thinking 参数是否生效，D-060）")
        return content

    def chat_json(self, system: str, user: str, max_tokens: int = 512) -> dict:
        """JSON 模式补全：解析失败直接抛错（不静默吞，标注任务坏一个都不行）。"""
        raw = self.chat(system, user, max_tokens=max_tokens)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"LLM JSON 解析失败: {e}\n原始输出: {raw[:500]}")

    def stats(self) -> dict:
        return {"n_calls": self.n_calls,
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens}
