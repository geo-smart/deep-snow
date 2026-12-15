#!/bin/bash
# 2026-12-03: repeat seeds of the final configurations, to measure seed-to-seed variation where the comparisons
# are made (f3 against l3, l2 and n1 are one seed each so far). Protocol identical to the seed-0 runs: validation
# cubes folded into training, 120 epochs, widths 64/128/256/512, batch 6, scored on the test cubes each epoch.
# Order chosen by the user:
#   f3_trainval_widest_s1                 as f3_trainval_widest (GRU, with SNODAS), seed 1
#   l3_trainval_widest_nosnodas_lstm_s1   as l3_trainval_widest_nosnodas_lstm (LSTM, no SNODAS), seed 1
#   f3_trainval_widest_s2                 as f3_trainval_widest, seed 2
# For each: <name> has best.pt = epoch with the lowest loss on the test cubes; <name>_last has best.pt = final.pt.
# Both are scored on test lidar (157 tile-flights) and stations.
# Progress plot: chats/seeds_status.png, redrawn every 5 minutes. To skip a run: touch <root>/runs/<name>/SKIP.
# Usage: setsid nohup bash run_seeds.sh >> <root>/runs/queue_seeds.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
F3DROP=srad,tmean,pdd,sdd_nmad,sf,prism,s1_snowoff_vv,s1_snowoff_vh
N1DROP=snodas,sdd_nmad,s1_snowoff_vv,s1_snowoff_vh
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
score() {
    $PY -u compare_released_vs_temporal.py --run "$1" > "$RUNS/$1/eval_lidar.log" 2>&1
    $PY -u evaluate_snotel.py --run "$1" --out /tmp/unused.png > "$RUNS/$1/eval_stations.log" 2>&1
    say "evaluated $1"
}
( while kill -0 $$ 2>/dev/null; do $PY seeds_status.py > /dev/null 2>&1; sleep 300; done ) &
run() {
    name=$1; drop=$2; memory=$3; seed=$4
    if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null || [ -f "$RUNS/$name/SKIP" ]; then
        say "skip training $name"
    else
        say "start $name (memory $memory, seed $seed)"; mkdir -p "$RUNS/$name"
        $PY -u train_temporal.py --name $name --resume --spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment \
            --drop $drop --epochs 120 --widths 64,128,256,512 --batch 6 --memory $memory --seed $seed \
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
run f3_trainval_widest_s1 $F3DROP gru 1
run l3_trainval_widest_nosnodas_lstm_s1 $N1DROP lstm 1
run f3_trainval_widest_s2 $F3DROP gru 2
say "QUEUE FINISHED"
$PY seeds_status.py > /dev/null 2>&1
