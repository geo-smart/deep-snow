#!/bin/bash
# Stop the overnight queue.
#   bash queue_stop.sh        stop everything (queue and the current training run)
#   bash queue_stop.sh skip   end only the current training run; the queue scores it and moves on
# Checkpoints are saved every epoch. Restarting the queue resumes a stopped run, but not a skipped one.
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cur=$(pgrep -af 'train_temporal.py --nam[e]' | head -n 1 | sed 's/.*--name \([^ ]*\).*/\1/')
if [ "$1" == "skip" ]; then
    if [ -z "$cur" ]; then echo "no training run is active"; exit 1; fi
    touch "$RUNS/$cur/SKIP"; pkill -f 'train_temporal.py --nam[e]'
    echo "ended $cur; the queue will score its best checkpoint and continue"
else
    pkill -f 'run_112[67]'; pkill -f 'run_f[3]'; pkill -f 'run_n[1]'; sleep 1; pkill -f 'train_temporal.py --nam[e]'
    pkill -f 'compare_released_vs_tempora[l].py'; pkill -f 'evaluate_snote[l].py'
    echo "queue stopped${cur:+ (was training $cur)}"
fi
