#!/usr/bin/env bash
# D-081 可学习权重评估：必须串行 —— data/metrics/graph_schedule.jsonl 是共享覆盖文件。
#   C 组（full 档）  : 验证 D-081 的 lambda 修复是否让 full 档回到正轨
#   合成集 ckpt 组   : 四维在合成集上有信号，才是检验 MLP 下游价值的地方
#   B 组全量 10 conv : fast + 已蒸馏 MLP，与 A 组（D-075 mu20）配对做显著性
set -u
PY="E:/dev-tools/envs/srtp-memory/Scripts/python.exe"
cd "$(dirname "$0")/.." || exit 1

echo "=== C: full 档（在线 LLM 先验）conv0 $(date +%H:%M:%S) ==="
"$PY" -m analysis.run_graph_ablation --dataset data/locomo_conv0.jsonl --real --warmup \
  --injection-cap 3 --groups graph_g4_sem8_lam0_mu20_full --out d081_C2.json \
  > data/runs/d081_C2.log 2>&1
cp data/metrics/graph_schedule.jsonl data/metrics/d081_C2.jsonl
grep -E "^    recall=" data/runs/d081_C2.log

echo "=== 合成集 fast+蒸馏MLP $(date +%H:%M:%S) ==="
"$PY" -m analysis.run_graph_ablation --dataset data/graph_dataset.jsonl --real --warmup --tier fast \
  --injection-cap 3 --groups graph_g4_sem8_lam07_mu10_ckpt --out d081_syn_ckpt.json \
  > data/runs/d081_syn_ckpt.log 2>&1
cp data/metrics/graph_schedule.jsonl data/metrics/d081_syn_ckpt.jsonl
grep -E "^    recall=" data/runs/d081_syn_ckpt.log

for c in 0 1 2 3 4 5 6 7 8 9; do
  echo "=== B conv$c $(date +%H:%M:%S) ==="
  "$PY" -m analysis.run_graph_ablation --dataset "data/locomo_conv${c}.jsonl" --real --warmup --tier fast \
    --injection-cap 3 --groups graph_g4_sem8_lam0_mu20_ckpt --out "d081_c${c}.json" \
    > "data/runs/d081_c${c}.log" 2>&1
  cp data/metrics/graph_schedule.jsonl "data/metrics/d081_c${c}.jsonl"
  echo "  rows=$(wc -l < data/metrics/d081_c${c}.jsonl)"
done
echo "ALL DONE $(date +%H:%M:%S)"
