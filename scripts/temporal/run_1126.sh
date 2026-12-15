#!/bin/bash
# Queue of 2026-11-26. Starting model: w1_wider_snodas (widths 48/96/192/384, best validation RMSE 0.328 m).
#   r2_deep_drop8   w1 with (a) eight inputs dropped that permutation importance showed to be unused or nearly so,
#                   (b) deep-snow sampling: half the training crops centred on the deepest 10% of labelled 1 km cells,
#                   (c) a 200-epoch schedule, stopped when validation loss has made no new minimum for 20 epochs.
#   x1_widest       the released model's widths (64/128/256/512), batch 6, same inputs and stopping rule. It uses
#                   deep-snow sampling only if r2 reaches a lower best validation loss than w1 (decided here, logged).
# Both train on the train cubes and are selected on validation. Each is scored on test lidar and stations.
# Status: bash queue_status.sh   Stop: bash queue_stop.sh [skip]
# Usage: setsid nohup bash run_1126.sh >> <root>/runs/queue_1126.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
DROP=srad,tmean,pdd,sdd_nmad,sf,prism,s1_snowoff_vv,s1_snowoff_vh
COMMON="--spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment --drop $DROP --epochs 200 --patience 20"
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
job() {  # name, extra flags
    name=$1; shift
    if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null || [ -f "$RUNS/$name/SKIP" ]; then
        say "skip training $name"
    else
        say "start $name: $COMMON $*"; mkdir -p "$RUNS/$name"
        $PY -u train_temporal.py --name $name --resume $COMMON "$@" >> "$RUNS/$name/stdout.log" 2>&1
        say "done $name (exit $?)"
    fi
    if [ ! -f "$RUNS/$name/best.pt" ]; then say "no checkpoint for $name, not evaluated"; return; fi
    $PY -u compare_released_vs_temporal.py --run $name > "$RUNS/$name/eval_lidar.log" 2>&1
    $PY -u evaluate_snotel.py --run $name --out /tmp/unused.png > "$RUNS/$name/eval_stations.log" 2>&1
    say "evaluated $name"
}
best() { $PY -c "import json,sys; print(min(json.loads(l)['val_loss'] for l in open('$RUNS/$1/history.jsonl')))"; }
( while kill -0 $$ 2>/dev/null; do $PY queue_status.py --plot-only > /dev/null 2>&1; sleep 300; done ) &

job r2_deep_drop8 --widths 48,96,192,384 --deep-frac 0.5

# x1 keeps the choice made at its first start (recorded in its folder), so a restart does not change it
mkdir -p "$RUNS/x1_widest"
if [ ! -f "$RUNS/x1_widest/DEEP_DECISION" ]; then
    r2=$(best r2_deep_drop8); w1=$(best w1_wider_snodas)
    if $PY -c "import sys; sys.exit(0 if $r2 < $w1 else 1)"; then d="--deep-frac 0.5"; else d=""; fi
    echo "r2 best validation loss $r2, w1 $w1 -> deep-snow sampling ${d:-off}" > "$RUNS/x1_widest/DEEP_DECISION"
    echo "$d" > "$RUNS/x1_widest/DEEP_FLAGS"
fi
say "x1_widest: $(cat "$RUNS/x1_widest/DEEP_DECISION")"
job x1_widest --widths 64,128,256,512 --batch 6 $(cat "$RUNS/x1_widest/DEEP_FLAGS")
say "QUEUE FINISHED"
$PY queue_status.py --plot-only > /dev/null 2>&1
