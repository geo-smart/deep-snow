#!/bin/bash
# 2026-11-28: rescore the sixteen experiment-matrix models on test lidar with the widened rules of
# compare_released_vs_temporal.py (157 tile-flights). Previous outputs (77 tile-flights) are kept
# with the suffix _77. Log: runs/rescore_matrix_1128.log
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
for s in none eng nat nateng; do for t in none eng nat nateng; do
    r="m_s${s}_t${t}"; d="$RUNS/$r"
    if [ ! -f "$d/eval_lidar_77.log" ]; then
        cp "$d/eval_lidar.log" "$d/eval_lidar_77.log"; cp "$d/residuals.npz" "$d/residuals_77.npz"
        cp "$d/released_vs_temporal_flights.csv" "$d/released_vs_temporal_flights_77.csv"
        cp "$d/released_vs_temporal_by_depth.csv" "$d/released_vs_temporal_by_depth_77.csv"
    fi
    echo "$(date '+%m-%d %H:%M:%S') start $r" >> "$RUNS/rescore_matrix_1128.log"
    $PY -u compare_released_vs_temporal.py --run "$r" > "$d/eval_lidar_new.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && mv "$d/eval_lidar_new.log" "$d/eval_lidar.log"
    echo "$(date '+%m-%d %H:%M:%S') done $r (exit $rc)" >> "$RUNS/rescore_matrix_1128.log"
done; done
echo "RESCORE FINISHED" >> "$RUNS/rescore_matrix_1128.log"
