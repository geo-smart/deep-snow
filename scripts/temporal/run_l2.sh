#!/bin/bash
# 2026-12-02: ConvLSTM versions of the two final models, under exactly their protocol: validation cubes folded
# into training, 120-epoch schedule, widths 64/128/256/512, batch 6, seed 0, scored on the test cubes each epoch.
# --memory lstm is the only change from the GRU originals.
#   l2_trainval_widest_lstm            as f3_trainval_widest (with SNODAS, 29 inputs)
#   l3_trainval_widest_nosnodas_lstm   as n1_trainval_widest_nosnodas (no SNODAS, 32 inputs)
# For each: <name> has best.pt = epoch with the lowest loss on the test cubes; <name>_last has best.pt = final.pt
# (the last epoch, no selection on test). Both are scored on test lidar (157 tile-flights) and stations.
# Progress plot: chats/lstm_final_status.png, redrawn every 5 minutes while this script runs.
# To skip a run: touch <root>/runs/<name>/SKIP before it starts.
# Usage: setsid nohup bash run_l2.sh >> <root>/runs/queue_l2.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
score() {
    $PY -u compare_released_vs_temporal.py --run "$1" > "$RUNS/$1/eval_lidar.log" 2>&1
    $PY -u evaluate_snotel.py --run "$1" --out /tmp/unused.png > "$RUNS/$1/eval_stations.log" 2>&1
    say "evaluated $1"
}
( while kill -0 $$ 2>/dev/null; do $PY lstm_final_status.py > /dev/null 2>&1; sleep 300; done ) &
run() {
    name=$1; drop=$2
    if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null || [ -f "$RUNS/$name/SKIP" ]; then
        say "skip training $name"
    else
        say "start $name"; mkdir -p "$RUNS/$name"
        $PY -u train_temporal.py --name $name --resume --spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment \
            --drop $drop --epochs 120 --widths 64,128,256,512 --batch 6 --memory lstm \
            --train-split train+val --val-split test >> "$RUNS/$name/stdout.log" 2>&1
        say "done $name (exit $?)"
    fi
    if [ -f "$RUNS/$name/SKIP" ]; then return; fi
    if [ -f "$RUNS/$name/best.pt" ]; then score $name; fi
    if [ -f "$RUNS/$name/final.pt" ]; then
        mkdir -p "$RUNS/${name}_last"; cp "$RUNS/$name/final.pt" "$RUNS/${name}_last/best.pt"; cp "$RUNS/$name/history.jsonl" "$RUNS/${name}_last/"
        score ${name}_last
    fi
}
run l2_trainval_widest_lstm srad,tmean,pdd,sdd_nmad,sf,prism,s1_snowoff_vv,s1_snowoff_vh
run l3_trainval_widest_nosnodas_lstm snodas,sdd_nmad,s1_snowoff_vv,s1_snowoff_vh
say "QUEUE FINISHED"
$PY lstm_final_status.py > /dev/null 2>&1
