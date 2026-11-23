#!/usr/bin/env bash
# D-073: push quota_mu further (D-072 proved mu is the right lever) + st8+mu combination
# NOTE: do NOT name the loop var GROUPS -- bash has a builtin GROUPS array (group ids).
set -u
PY="E:/dev-tools/envs/srtp-memory/Scripts/python.exe"
cd "$(dirname "$0")/.." || exit 1

G_LIST="graph_g4_sem8_lam0_mu15 graph_g4_sem8_lam0_mu20 graph_g4_sem8_lam0_mu30 graph_g4_sem8_lam0_mu50 graph_g4_sem8_lam0_st8_mu10"

for g in $G_LIST; do
  echo "=== $g start $(date +%H:%M:%S) ==="
  "$PY" -m analysis.run_graph_ablation \
    --dataset data/locomo_conv0.jsonl --real --warmup --tier fast \
    --injection-cap 3 --groups "$g" --out "d073_${g}.json" \
    > "data/runs/d073_${g}.log" 2>&1
  rc=$?
  cp data/metrics/graph_schedule.jsonl "data/metrics/d073_${g}.jsonl"
  echo "=== $g done rc=$rc $(date +%H:%M:%S) ==="
done
echo "ALL DONE $(date +%H:%M:%S)"
