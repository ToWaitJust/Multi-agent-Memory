#!/usr/bin/env bash
# D-069: semantic source expansion x lambda x graph-neighborhood decisive ablation
# Each group runs separately so that graph_schedule.jsonl can be archived per group
# (run_graph_ablation OVERWRITES graph_schedule.jsonl on every run -- see D-050).
set -u
PY="E:/dev-tools/envs/srtp-memory/Scripts/python.exe"
cd "$(dirname "$0")/.." || exit 1

# NOTE: do NOT name this GROUPS -- bash has a builtin GROUPS array (group ids).
G_LIST="graph_g4_sem8_lam0 graph_g4_sem8_lam0_nog graph_g4_sem5_fill graph_g4_sem5_fill_lam3 graph_g4_sem5_lam0"

for g in $G_LIST; do
  echo "=== $g start $(date +%H:%M:%S) ==="
  "$PY" -m analysis.run_graph_ablation \
    --dataset data/locomo_conv0.jsonl --real --warmup --tier fast \
    --injection-cap 3 --groups "$g" --out "d069_${g}.json" \
    > "data/runs/d069_${g}.log" 2>&1
  rc=$?
  cp data/metrics/graph_schedule.jsonl "data/metrics/d069_${g}.jsonl"
  echo "=== $g done rc=$rc $(date +%H:%M:%S) ==="
done
echo "ALL DONE $(date +%H:%M:%S)"
