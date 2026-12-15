#!/bin/bash
# 2026-12-06: XGBoost in place of the per-pixel network in two cells of the experiment matrix (train_xgb.py):
#   x_snone_tnone   as m_snone_tnone (no context)
#   x_seng_teng     as m_seng_teng (engineered spatial and temporal context)
# Each is trained on the training cubes (early stopping on validation) and scored on the 157 test tile-flights.
# Usage: setsid nohup bash run_xgb.sh >> <root>/runs/queue_xgb.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
for lv in none eng; do
    name=x_s${lv}_t${lv}
    say "start $name"; mkdir -p "$RUNS/$name"
    $PY -u train_xgb.py --name $name --spatial $lv --temporal $lv --px 300 > "$RUNS/$name/stdout.log" 2>&1
    say "trained $name (exit $?)"
    if [ -f "$RUNS/$name/xgb.json" ]; then
        $PY -u compare_released_vs_temporal.py --run $name > "$RUNS/$name/eval_lidar.log" 2>&1
        say "evaluated $name (exit $?)"
    fi
done
say "QUEUE FINISHED"
