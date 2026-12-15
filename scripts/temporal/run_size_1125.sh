#!/bin/bash
# Network-size test, 2026-11-25: the SNODAS candidate (c2_full_snodas) with a larger network.
# Same data, inputs, schedule and selection as c2 (train cubes, best epoch on validation, 120 epochs).
#   d1_deeper_snodas   five levels: 32, 64, 128, 256, 256 filters (a level at 800 m, without memory)
#   w1_wider_snodas    1.5 times the filters: 48, 96, 192, 384
# Waits for any training already running, then runs both. Status: bash queue_status.sh  Stop: bash queue_stop.sh [skip]
# Usage: setsid nohup bash run_size_1125.sh >> <root>/runs/size_1125.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
job() {  # name, widths
    name=$1
    if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null || [ -f "$RUNS/$name/SKIP" ]; then
        say "skip training $name"
    else
        say "start $name"; mkdir -p "$RUNS/$name"
        $PY -u train_temporal.py --name $name --resume --spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment \
            --epochs 120 --widths $2 >> "$RUNS/$name/stdout.log" 2>&1
        say "done $name (exit $?)"
    fi
    if [ ! -f "$RUNS/$name/best.pt" ]; then say "no checkpoint for $name, not evaluated"; return; fi
    $PY -u compare_released_vs_temporal.py --run $name > "$RUNS/$name/eval_lidar.log" 2>&1
    $PY -u evaluate_snotel.py --run $name --out /tmp/unused.png > "$RUNS/$name/eval_stations.log" 2>&1
    say "evaluated $name"
}
say "waiting for the run in progress"
while pgrep -f 'run_fina[l]_1125.sh' > /dev/null || pgrep -f 'train_temporal.py --nam[e]' > /dev/null; do sleep 60; done
( while kill -0 $$ 2>/dev/null; do $PY queue_status.py --plot-only > /dev/null 2>&1; sleep 300; done ) &
job d1_deeper_snodas 32,64,128,256,256
job w1_wider_snodas 48,96,192,384
say "QUEUE FINISHED"
$PY queue_status.py --plot-only > /dev/null 2>&1
