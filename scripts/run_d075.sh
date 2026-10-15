#!/usr/bin/env bash
# D-075: scale up the decisive 2-group contrast to all 10 LoCoMo conversations.
#   Why: on conv0 alone (n=155) the multi-source vs single-source gap was
#   +4.5pt but p=0.087 -- direction consistent, statistical power insufficient.
#   10 conversations -> ~1600 episodes gives the paired bootstrap real power.
#   Groups: g2 (single source, st=1) vs g4 (multi source, st=3), both at mu=2.0,
#   so source_topk is the ONLY variable.
# NOTE: do NOT name the loop var GROUPS -- bash has a builtin GROUPS array (group ids).
set -u
PY="E:/dev-tools/envs/srtp-memory/Scripts/python.exe"
cd "$(dirname "$0")/.." || exit 1

for c in 0 1 2 3 4 5 6 7 8 9; do
  for g in graph_g2_sem8_lam0_mu20 graph_g4_sem8_lam0_mu20; do
    echo "=== conv$c $g start $(date +%H:%M:%S) ==="
    "$PY" -m analysis.run_graph_ablation \
      --dataset "data/locomo_conv${c}.jsonl" --real --warmup --tier fast \
      --injection-cap 3 --groups "$g" --out "d075_c${c}_${g}.json" \
      > "data/runs/d075_c${c}_${g}.log" 2>&1
    rc=$?
    cp data/metrics/graph_schedule.jsonl "data/metrics/d075_c${c}_${g}.jsonl"
    echo "=== conv$c $g done rc=$rc $(date +%H:%M:%S) ==="
  done
done
echo "ALL DONE $(date +%H:%M:%S)"
