#!/usr/bin/env bash
# D-074: clean staircase ablation on the final working point (lambda=0, sem pool 8).
#   2x2 design: {single source st=1, multi source st=3} x {mu=0.2, mu=1.0}
#   -> isolates the "multi-source beats one-to-one" claim with ONE variable.
#   Plus g1 (all graph neighbours, uniform quota) as the no-algorithm baseline,
#   plus the "graph-neighbours-off" group as the diagnostic upper bound.
# NOTE: do NOT name the loop var GROUPS -- bash has a builtin GROUPS array (group ids).
set -u
PY="E:/dev-tools/envs/srtp-memory/Scripts/python.exe"
cd "$(dirname "$0")/.." || exit 1

G_LIST="graph_g1 graph_g2_sem8_lam0 graph_g2_sem8_lam0_mu20 graph_g4_sem8_lam0 graph_g4_sem8_lam0_mu20 graph_g4_sem8_lam0_nog"

for g in $G_LIST; do
  echo "=== $g start $(date +%H:%M:%S) ==="
  "$PY" -m analysis.run_graph_ablation \
    --dataset data/locomo_conv0.jsonl --real --warmup --tier fast \
    --injection-cap 3 --groups "$g" --out "d074_${g}.json" \
    > "data/runs/d074_${g}.log" 2>&1
  rc=$?
  cp data/metrics/graph_schedule.jsonl "data/metrics/d074_${g}.jsonl"
  echo "=== $g done rc=$rc $(date +%H:%M:%S) ==="
done

echo "=== ORACLE on final config start $(date +%H:%M:%S) ==="
"$PY" -m analysis.run_graph_ablation \
  --dataset data/locomo_conv0.jsonl --real --warmup --tier fast \
  --injection-cap 3 --with-oracle --groups graph_g4_sem8_lam0_mu20 \
  --out d074_oracle.json > data/runs/d074_oracle.log 2>&1
cp data/metrics/graph_schedule.jsonl data/metrics/d074_oracle.jsonl
echo "=== ORACLE done $(date +%H:%M:%S) ==="
echo "ALL DONE $(date +%H:%M:%S)"
