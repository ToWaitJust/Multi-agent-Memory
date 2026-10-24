#!/usr/bin/env bash
# SRTP v2 依赖安装入口（国内阿里云镜像源，规避默认 PyPI 超时）
# 用法：bash v2/scripts/install_deps.sh
# 说明：沙箱/国内网络直连 pypi.org 会超时，必须带阿里云镜像源。
set -euo pipefail

PY="E:/dev-tools/envs/srtp-memory/Scripts/python.exe"
UV="E:/dev-tools/tools/uv/uv.exe"
INDEX="https://mirrors.aliyun.com/pypi/simple/"

echo ">>> [1/2] 使用阿里云镜像源安装 SRTP v2 依赖到 srtp-memory env"
"$UV" pip install --python "$PY" --index-url "$INDEX" \
  agentscope==2.0.6 \
  jieba scipy scikit-learn \
  numpy torch faiss-cpu dashscope

echo ">>> [2/2] 验证全部 import"
"$PY" -c "import numpy,torch,faiss,dashscope,agentscope,jieba,scipy,sklearn; print('ALL SRTP DEPS OK')"
echo ">>> done."
