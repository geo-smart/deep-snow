#!/bin/bash
# 2026-11-27: best current configuration retrained under the released model's protocol, for a like-for-like
# comparison with it: validation cubes folded into training, stopping epoch chosen on the test cubes.
# Configuration as x1_widest (the best on the test tiles): widths 64/128/256/512, batch 6, eight inputs dropped,
# SNODAS included, uniform crop sampling; 120-epoch schedule, no early stopping.
#   f3_trainval_widest        best.pt = epoch with the lowest loss on the test cubes
#   f3_trainval_widest_last   best.pt = copy of final.pt, the last epoch (no selection on test)
# Both are scored on test lidar and stations. Replaces the queued f2 (w1 configuration), which was never started.
# Status: bash queue_status.sh   Stop: bash queue_stop.sh [skip]
# Usage: setsid nohup bash run_f3.sh >> <root>/runs/queue_f3.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
DROP=srad,tmean,pdd,sdd_nmad,sf,prism,s1_snowoff_vv,s1_snowoff_vh
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
score() {
    $PY -u compare_released_vs_temporal.py --run "$1" > "$RUNS/$1/eval_lidar.log" 2>&1
    $PY -u evaluate_snotel.py --run "$1" --out /tmp/unused.png > "$RUNS/$1/eval_stations.log" 2>&1
    say "evaluated $1"
}
( while kill -0 $$ 2>/dev/null; do $PY queue_status.py --plot-only > /dev/null 2>&1; sleep 300; done ) &
name=f3_trainval_widest
if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null || [ -f "$RUNS/$name/SKIP" ]; then
    say "skip training $name"
else
    say "start $name"; mkdir -p "$RUNS/$name"
    $PY -u train_temporal.py --name $name --resume --spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment \
        --drop $DROP --epochs 120 --widths 64,128,256,512 --batch 6 --train-split train+val --val-split test >> "$RUNS/$name/stdout.log" 2>&1
    say "done $name (exit $?)"
fi
if [ -f "$RUNS/$name/best.pt" ]; then score $name; fi
if [ -f "$RUNS/$name/final.pt" ]; then
    mkdir -p "$RUNS/${name}_last"; cp "$RUNS/$name/final.pt" "$RUNS/${name}_last/best.pt"; cp "$RUNS/$name/history.jsonl" "$RUNS/${name}_last/"
    score ${name}_last
fi
say "QUEUE FINISHED"
$PY queue_status.py --plot-only > /dev/null 2>&1
