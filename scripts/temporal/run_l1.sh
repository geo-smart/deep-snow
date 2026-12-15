#!/bin/bash
# 2026-12-01: ConvLSTM in place of ConvGRU, otherwise the final model's (f3) parameters, but trained on the
# training cubes only and selected on the validation cubes (the validation cubes are NOT folded in):
# 120 epochs, widths 64/128/256/512, batch 6, same eight inputs dropped, seed 0. --memory lstm is the only change.
#   l1_widest_lstm   best.pt = epoch with the lowest validation loss; scored on test lidar (157 tile-flights) and stations
# GRU reference trained on the training cubes only: x1_widest (same inputs and widths, but a 200-epoch schedule
# stopped at epoch 160), so not an exact like-for-like; a 120-epoch GRU run (l0_widest_gru) would be.
# Usage: setsid nohup bash run_l1.sh >> <root>/runs/queue_l1.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
DROP=pdd,prism,s1_snowoff_vh,s1_snowoff_vv,sdd_nmad,sf,srad,tmean
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }
name=${1:-l1_widest_lstm}; memory=${2:-lstm}
say "start $name (memory $memory)"; mkdir -p "$RUNS/$name"
$PY -u train_temporal.py --name $name --resume --spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment \
    --drop $DROP --epochs 120 --widths 64,128,256,512 --batch 6 --memory $memory >> "$RUNS/$name/stdout.log" 2>&1
say "done $name (exit $?)"
if [ -f "$RUNS/$name/best.pt" ] && grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null; then
    $PY -u compare_released_vs_temporal.py --run $name > "$RUNS/$name/eval_lidar.log" 2>&1
    $PY -u evaluate_snotel.py --run $name --out /tmp/unused.png > "$RUNS/$name/eval_stations.log" 2>&1
    say "evaluated $name"
fi
say "QUEUE FINISHED"
