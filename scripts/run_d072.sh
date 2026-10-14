#!/usr/bin/env bash
# D-072: source_topk x quota_mu scan on the current best working point (lambda=0, sem pool 8)
# Hypothesis: after picking the right source there is still loss, because memories from
# WRONG sources occupy the K=3 slots (oracle scope is clean -> recall 0.8185, ours 0.3839).
# NOTE: do NOT name the loop var GROUPS -- bash has a builtin GROUPS array (group ids).
set -u
PY="E:/dev-tools/envs/srtp-memory/Scripts/python.exe"
cd "$(dirname "$0")/.." || exit 1

G_LIST="graph_g4_sem8_lam0_st5 graph_g4_sem8_lam0_st8 graph_g4_sem8_lam0_mu05 graph_g4_sem8_lam0_mu10"

for g in $G_LIST; do
  echo "=== $g start $(date +%H:%M:%S) ==="
  "$PY" -m analysis.run_graph_ablation \
    --dataset data/locomo_conv0.jsonl --real --warmup --tier fast \
    --injection-cap 3 --groups "$g" --out "d072_${g}.json" \
    > "data/runs/d072_${g}.log" 2>&1
  rc=$?
  cp data/metrics/graph_schedule.jsonl "data/metrics/d072_${g}.jsonl"
  echo "=== $g done rc=$rc $(date +%H:%M:%S) ==="
done
echo "ALL DONE $(date +%H:%M:%S)"
