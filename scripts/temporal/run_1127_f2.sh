#!/bin/bash
# 2026-11-27: w1 retrained under the released model's protocol, for a like-for-like comparison with it:
# validation cubes folded into training, stopping epoch chosen on the test cubes. Network, inputs and schedule as w1
# (widths 48/96/192/384, all inputs, SNODAS, 120 epochs, no early stopping).
#   f2_trainval_wider        best.pt = epoch with the lowest loss on the test cubes
#   f2_trainval_wider_last   best.pt = copy of final.pt, the last epoch (no selection on test)
# Both are scored on test lidar and stations. Waits for the x1 queue (run_1127.sh) and any training to end first.
# Status: bash queue_status.sh   Stop: bash queue_stop.sh [skip]
# Usage: setsid nohup bash run_1127_f2.sh >> <root>/runs/queue_1127_f2.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
score() {
    $PY -u compare_released_vs_temporal.py --run "$1" > "$RUNS/$1/eval_lidar.log" 2>&1
    $PY -u evaluate_snotel.py --run "$1" --out /tmp/unused.png > "$RUNS/$1/eval_stations.log" 2>&1
    say "evaluated $1"
}
say "waiting for the x1 queue"
while pgrep -f 'run_112[7]\.sh' > /dev/null || pgrep -f 'train_temporal.py --nam[e]' > /dev/null \
      || pgrep -f 'compare_released_vs_tempora[l].py' > /dev/null || pgrep -f 'evaluate_snote[l].py' > /dev/null; do sleep 60; done
( while kill -0 $$ 2>/dev/null; do $PY queue_status.py --plot-only > /dev/null 2>&1; sleep 300; done ) &
name=f2_trainval_wider
if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null || [ -f "$RUNS/$name/SKIP" ]; then
    say "skip training $name"
else
    say "start $name"; mkdir -p "$RUNS/$name"
    $PY -u train_temporal.py --name $name --resume --spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment \
        --epochs 120 --widths 48,96,192,384 --train-split train+val --val-split test >> "$RUNS/$name/stdout.log" 2>&1
    say "done $name (exit $?)"
fi
if [ -f "$RUNS/$name/best.pt" ]; then score $name; fi
if [ -f "$RUNS/$name/final.pt" ]; then
    mkdir -p "$RUNS/${name}_last"; cp "$RUNS/$name/final.pt" "$RUNS/${name}_last/best.pt"; cp "$RUNS/$name/history.jsonl" "$RUNS/${name}_last/"
    score ${name}_last
fi
say "QUEUE FINISHED"
$PY queue_status.py --plot-only > /dev/null 2>&1
