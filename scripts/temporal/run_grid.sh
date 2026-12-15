#!/bin/bash
# Experiment matrix, run unattended one job at a time (one GPU).
# 4 x 4 cells: spatial context x temporal context, each none / eng / nat / nateng
# (none, engineered, natural = learned, natural and engineered). Definitions are in
# docs/decisions/experiment-matrix.md and scripts/temporal/temporal_model.py.
# Run names: m_s<spatial>_t<temporal>, in <root>/runs/.
#
# After each run the best checkpoint is scored against lidar on the test tiles (vs. the released
# ensemble) and against stations: <run>/eval_lidar.log and <run>/eval_stations.log.
# Safe to restart: finished runs and evaluations are skipped, a partial run resumes.
# Usage: setsid nohup bash run_grid.sh >> <root>/runs/grid.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }

evaluate() {
    name=$1
    if [ ! -f "$RUNS/$name/best.pt" ]; then say "no checkpoint for $name, not evaluated"; return; fi
    if ! grep -q "by site" "$RUNS/$name/eval_lidar.log" 2>/dev/null; then
        $PY -u compare_released_vs_temporal.py --run "$name" > "$RUNS/$name/eval_lidar.log" 2>&1
    fi
    if ! grep -q "per station-year" "$RUNS/$name/eval_stations.log" 2>/dev/null; then
        $PY -u evaluate_snotel.py --run "$name" --out /tmp/unused.png > "$RUNS/$name/eval_stations.log" 2>&1
    fi
    say "evaluated $name"
}

cell() {  # spatial level, temporal level
    name="m_s$1_t$2"
    if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null; then
        say "skip training $name (finished)"
    else
        say "start $name"
        mkdir -p "$RUNS/$name"
        $PY -u train_temporal.py --name "$name" --resume --spatial "$1" --temporal "$2" >> "$RUNS/$name/stdout.log" 2>&1
        say "done $name (exit $?)"
    fi
    evaluate "$name"
}

# a run started earlier may still be training: wait for it instead of sharing the GPU
while pgrep -f "train_temporal.py --name" > /dev/null; do sleep 30; done

# earlier runs (CNN with terrain derivatives but no filter bank): kept as references
for r in g1_cnn_tnone_nosnodas run02_notemporal run01; do evaluate $r; done

# the diagonal first, so every model type is exercised early; then row by row
cell none none; cell eng eng; cell nat nat; cell nateng nateng
for s in none eng nat nateng; do for t in none eng nat nateng; do cell $s $t; done; done
say "GRID FINISHED"
