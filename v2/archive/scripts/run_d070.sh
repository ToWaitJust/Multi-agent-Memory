#!/usr/bin/env bash
# D-070: memory-level source relevance vs topic-level
# NOTE: do NOT name the loop var GROUPS -- bash has a builtin GROUPS array (group ids).
set -u
PY="E:/dev-tools/envs/srtp-memory/Scripts/python.exe"
cd "$(dirname "$0")/.." || exit 1

G_LIST="graph_g4_sem5_lam0 graph_g4_sem5_lam0_memmax graph_g4_sem5_lam0_memtop3 graph_g4_sem5_fill_lam3 graph_g4_sem8_lam0_nog_memmax"

for g in $G_LIST; do
  echo "=== $g start $(date +%H:%M:%S) ==="
  "$PY" -m analysis.run_graph_ablation \
    --dataset data/locomo_conv0.jsonl --real --warmup --tier fast \
    --injection-cap 3 --groups "$g" --out "d070_${g}.json" \
    > "data/runs/d070_${g}.log" 2>&1
  rc=$?
  cp data/metrics/graph_schedule.jsonl "data/metrics/d070_${g}.jsonl"
  echo "=== $g done rc=$rc $(date +%H:%M:%S) ==="
done
echo "ALL DONE $(date +%H:%M:%S)"
