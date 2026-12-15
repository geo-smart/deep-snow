#!/bin/bash
# Overnight queue, 2026-11-24: candidate best models (docs/decisions/candidate-models-1124.md).
# All: CNN + terrain derivatives + filter bank + memory, season totals, snow disappearance date
# (median, NMAD), weight averaging (EMA 0.999), gradient clipping.
#   c1_full_nosnodas      new normalization, augmentation, 120 epochs, no SNODAS
#   c2_full_snodas        the same with SNODAS depth and SWE
#   c3_fallback_nosnodas  old normalization, no augmentation, 40 epochs, no SNODAS
# Each run is scored on test lidar and stations when it ends. Safe to restart (finished runs are
# skipped, a partial run resumes). A run with a SKIP file in its folder is not (re)trained.
# Status: bash queue_status.sh   Stop: bash queue_stop.sh [skip]
# Usage: setsid nohup bash run_overnight_1124.sh >> <root>/runs/overnight_1124.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }

job() {  # name, training arguments
    name=$1; shift
    if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null; then
        say "skip training $name (finished)"
    elif [ -f "$RUNS/$name/SKIP" ]; then
        say "skip training $name (SKIP file)"
    else
        say "start $name"
        mkdir -p "$RUNS/$name"
        $PY -u train_temporal.py --name "$name" --resume "$@" >> "$RUNS/$name/stdout.log" 2>&1
        say "done $name (exit $?)"
    fi
    if [ ! -f "$RUNS/$name/best.pt" ]; then say "no checkpoint for $name, not evaluated"; return; fi
    $PY -u compare_released_vs_temporal.py --run "$name" > "$RUNS/$name/eval_lidar.log" 2>&1
    $PY -u evaluate_snotel.py --run "$name" --out /tmp/unused.png > "$RUNS/$name/eval_stations.log" 2>&1
    say "evaluated $name"
}

# redraw the status figure every five minutes while the queue runs
( while kill -0 $$ 2>/dev/null; do $PY queue_status.py --plot-only > /dev/null 2>&1; sleep 300; done ) &

BASE="--spatial nateng --temporal nateng --sdd --ema 0.999"
job c1_full_nosnodas     $BASE --drop snodas --norm v2 --augment --epochs 120
job c2_full_snodas       $BASE               --norm v2 --augment --epochs 120
job c3_fallback_nosnodas $BASE --drop snodas
say "QUEUE FINISHED"
$PY queue_status.py --plot-only > /dev/null 2>&1
