#!/bin/bash
# 2026-11-28: SNODAS-free version of the final model (f3), same protocol: validation cubes folded into training,
# 120 epochs, widths 64/128/256/512, batch 6, scored on the test cubes each epoch.
# Inputs: SNODAS depth and SWE dropped. The five weather inputs that f3 dropped (srad, tmean, pdd, sf, prism) are
# restored, because the eight inputs dropped from f3 were chosen by permutation importance on a model that had
# SNODAS. Still dropped, as in f3: sdd_nmad, s1_snowoff_vv, s1_snowoff_vh. 32 input channels (f3: 29).
#   n1_trainval_widest_nosnodas        best.pt = epoch with the lowest loss on the test cubes
#   n1_trainval_widest_nosnodas_last   best.pt = copy of final.pt, the last epoch (no selection on test)
# Both are scored on test lidar (157 tile-flights) and stations. Waits for any running permutation job first.
# Status: bash queue_status.sh   Stop: bash queue_stop.sh [skip]
# Usage: setsid nohup bash run_n1.sh >> <root>/runs/queue_n1.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
DROP=snodas,sdd_nmad,s1_snowoff_vv,s1_snowoff_vh
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
score() {
    $PY -u compare_released_vs_temporal.py --run "$1" > "$RUNS/$1/eval_lidar.log" 2>&1
    $PY -u evaluate_snotel.py --run "$1" --out /tmp/unused.png > "$RUNS/$1/eval_stations.log" 2>&1
    say "evaluated $1"
}
while pgrep -f 'permutation_importance_tim[e]' > /dev/null; do sleep 30; done
say "GPU free"
( while kill -0 $$ 2>/dev/null; do $PY queue_status.py --plot-only > /dev/null 2>&1; sleep 300; done ) &
name=n1_trainval_widest_nosnodas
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
