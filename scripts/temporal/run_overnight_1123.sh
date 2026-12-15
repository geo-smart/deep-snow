#!/bin/bash
# Overnight queue, 2026-11-23: is SNODAS needed, and how large is seed-to-seed noise?
# Three configurations, all CNN + terrain derivatives + filter bank + memory, differing only in
# engineered history:
#   m_snateng_tnat             no totals, no SNODAS      (matrix cell, seed 0 exists)
#   m_snateng_tnateng          totals and SNODAS         (matrix cell, seed 0 exists)
#   m_snateng_tnateng_nosnodas totals, no SNODAS         (new)
# Seed 0 keeps the plain name; other seeds get the suffix _s<seed>.
# Safe to restart. Usage: setsid nohup bash run_overnight_1123.sh >> <root>/runs/overnight_1123.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
say() { echo "$(date '+%m-%d %T') $*"; }

job() {  # name, seed, extra training arguments
    name=$1; seed=$2; shift 2
    if grep -q FINISHED "$RUNS/$name/train.log" 2>/dev/null; then
        say "skip training $name (finished)"
    else
        say "start $name"
        mkdir -p "$RUNS/$name"
        $PY -u train_temporal.py --name "$name" --resume --seed "$seed" "$@" >> "$RUNS/$name/stdout.log" 2>&1
        say "done $name (exit $?)"
    fi
    if [ ! -f "$RUNS/$name/best.pt" ]; then say "no checkpoint for $name, not evaluated"; return; fi
    if ! grep -q "robust statistics" "$RUNS/$name/eval_lidar.log" 2>/dev/null; then
        $PY -u compare_released_vs_temporal.py --run "$name" > "$RUNS/$name/eval_lidar.log" 2>&1
    fi
    if ! grep -q "per station-year" "$RUNS/$name/eval_stations.log" 2>/dev/null; then
        $PY -u evaluate_snotel.py --run "$name" --out /tmp/unused.png > "$RUNS/$name/eval_stations.log" 2>&1
    fi
    say "evaluated $name"
}

while pgrep -f "train_temporal.py --name" > /dev/null; do sleep 30; done

NAT="--spatial nateng --temporal nat"
BOTH="--spatial nateng --temporal nateng"
job m_snateng_tnat_s1 1 $NAT
job m_snateng_tnateng_nosnodas 0 $BOTH --drop snodas
job m_snateng_tnateng_s1 1 $BOTH
job m_snateng_tnateng_nosnodas_s1 1 $BOTH --drop snodas
job m_snateng_tnat_s2 2 $NAT
job m_snateng_tnateng_s2 2 $BOTH
job m_snateng_tnateng_nosnodas_s2 2 $BOTH --drop snodas
say "OVERNIGHT FINISHED"
