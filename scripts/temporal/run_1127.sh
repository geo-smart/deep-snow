#!/bin/bash
# 2026-11-27: resume x1_widest (stopped by decision at epoch 111 of 200) to the end of its 200-epoch schedule,
# with the early-stopping rule off. Same arguments as in run_1126.sh otherwise; no deep-snow sampling.
# The test scores of its epoch-107 checkpoint are kept as eval_*_epoch107.log in its folder.
# Status: bash queue_status.sh   Stop: bash queue_stop.sh [skip]
# Usage: setsid nohup bash run_1127.sh >> <root>/runs/queue_1127.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
DROP=srad,tmean,pdd,sdd_nmad,sf,prism,s1_snowoff_vv,s1_snowoff_vh
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
( while kill -0 $$ 2>/dev/null; do $PY queue_status.py --plot-only > /dev/null 2>&1; sleep 300; done ) &
name=x1_widest
if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null || [ -f "$RUNS/$name/SKIP" ]; then
    say "skip training $name"
else
    say "resume $name"
    $PY -u train_temporal.py --name $name --resume --spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment \
        --drop $DROP --epochs 200 --patience 0 --widths 64,128,256,512 --batch 6 >> "$RUNS/$name/stdout.log" 2>&1
    say "done $name (exit $?)"
fi
$PY -u compare_released_vs_temporal.py --run $name > "$RUNS/$name/eval_lidar.log" 2>&1
$PY -u evaluate_snotel.py --run $name --out /tmp/unused.png > "$RUNS/$name/eval_stations.log" 2>&1
say "evaluated $name"
say "QUEUE FINISHED"
$PY queue_status.py --plot-only > /dev/null 2>&1
