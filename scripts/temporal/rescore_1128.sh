#!/bin/bash
# 2026-11-28: rescore the candidate models on test lidar with the widened rules of
# compare_released_vs_temporal.py (whole-pixel grid alignment, no minimum tile-flight size).
# The previous outputs (77 tile-flights) are kept with the suffix _77.
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
for r in f3_trainval_widest_last f3_trainval_widest x1_widest w1_wider_snodas c2_full_snodas r2_deep_drop8; do
    d="$RUNS/$r"
    if [ ! -f "$d/eval_lidar_77.log" ]; then
        cp "$d/eval_lidar.log" "$d/eval_lidar_77.log"; cp "$d/residuals.npz" "$d/residuals_77.npz"
        cp "$d/released_vs_temporal_flights.csv" "$d/released_vs_temporal_flights_77.csv"
        cp "$d/released_vs_temporal_by_depth.csv" "$d/released_vs_temporal_by_depth_77.csv"
    fi
    echo "$(date '+%m-%d %H:%M:%S') start $r" >> "$RUNS/rescore_1128.log"
    $PY -u compare_released_vs_temporal.py --run "$r" > "$d/eval_lidar_new.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && mv "$d/eval_lidar_new.log" "$d/eval_lidar.log"
    echo "$(date '+%m-%d %H:%M:%S') done $r (exit $rc)" >> "$RUNS/rescore_1128.log"
done
echo "RESCORE FINISHED" >> "$RUNS/rescore_1128.log"
