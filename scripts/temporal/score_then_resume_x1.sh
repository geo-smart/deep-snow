#!/bin/bash
# One-off, 2026-11-27: score the paused x1_widest best checkpoint on test lidar and stations, then resume training.
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
R=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/x1_widest
cd "$(dirname "$0")"
$PY -u compare_released_vs_temporal.py --run x1_widest > $R/eval_lidar_pause.log 2>&1
$PY -u evaluate_snotel.py --run x1_widest --out /tmp/unused.png > $R/eval_stations_pause.log 2>&1
echo "$(date '+%m-%d %T') scored paused x1_widest; resuming" >> $R/../queue_1127.log
setsid nohup bash run_1127.sh >> $R/../queue_1127.log 2>&1 &
