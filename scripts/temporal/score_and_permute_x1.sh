#!/bin/bash
# One-off, 2026-11-27: x1_widest was stopped by decision at epoch 160 of 200. Score its best-validation
# checkpoint on test lidar and stations, then run per-feature permutation importance on validation.
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
R=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/x1_widest
cd "$(dirname "$0")"
rm -f $R/STEP_DONE_*
$PY -u compare_released_vs_temporal.py --run x1_widest > $R/eval_lidar.log 2>&1
$PY -u evaluate_snotel.py --run x1_widest --out /tmp/unused.png > $R/eval_stations.log 2>&1
touch $R/STEP_DONE_score
$PY -u permutation_importance.py --run x1_widest --features > $R/permutation_features.log 2>&1
touch $R/STEP_DONE_permutation
