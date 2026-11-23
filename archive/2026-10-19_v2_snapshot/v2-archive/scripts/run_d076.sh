#!/usr/bin/env bash
# D-076: full-scale (10 conversations) verification of the OTHER half of the claim:
#   (a) quota_mu contribution -- multi-source mu=0.2 vs mu=2.0
#       (D-074 showed that without mu, multi-source does NOT beat single-source on MRR)
#   (b) G1 no-scheduling baseline vs the final config (the "method works at all" axis)
# Groups already covered by D-075 (g2_mu20 / g4_mu20) are NOT re-run.
# NOTE: do NOT name the loop var GROUPS -- bash has a builtin GROUPS array (group ids).
# NOTE: MUST stay serial -- data/metrics/graph_schedule.jsonl is a single shared file
#       that every run OVERWRITES; parallel runs would cross-contaminate the archives.
set -u
PY="E:/dev-tools/envs/srtp-memory/Scripts/python.exe"
cd "$(dirname "$0")/.." || exit 1

for g in graph_g4_sem8_lam0 graph_g1; do
  for c in 0 1 2 3 4 5 6 7 8 9; do
    echo "=== $g conv$c start $(date +%H:%M:%S) ==="
    "$PY" -m analysis.run_graph_ablation \
      --dataset "data/locomo_conv${c}.jsonl" --real --warmup --tier fast \
      --injection-cap 3 --groups "$g" --out "d076_c${c}_${g}.json" \
      > "data/runs/d076_c${c}_${g}.log" 2>&1
    rc=$?
    cp data/metrics/graph_schedule.jsonl "data/metrics/d076_c${c}_${g}.jsonl"
    n=$(wc -l < "data/metrics/d076_c${c}_${g}.jsonl" 2>/dev/null || echo 0)
    echo "=== $g conv$c done rc=$rc rows=$n $(date +%H:%M:%S) ==="
  done
done
echo "ALL DONE $(date +%H:%M:%S)"