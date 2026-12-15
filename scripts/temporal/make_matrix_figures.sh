#!/bin/bash
# Scores and figures for every cell of the experiment matrix (docs/implementation/experiment-matrix.md)
# against the recommended single released model (deep_snow.resources.get_default_single_model_path):
#   <run>/eval_lidar.log, <run>/eval_stations.log   re-made if they were scored against the old ensemble baseline
#   chats/experiment_matrix/<run>/test_tile_predictions.png   released model vs. this model on five test tile-flights
#   chats/experiment_matrix/<run>/snotel_timeseries.png       station time series in three test tile-years
# The same tile-flights and tile-years as chats/temporal_run01_vs_released_test_tiles.png and
# chats/temporal_run01_snotel_timeseries.png. The three reference runs are rescored too (no figures).
# Loops until run_grid.sh has finished and every finished cell is done; safe to restart.
# Usage: setsid nohup bash make_matrix_figures.sh >> <root>/runs/figures.log 2>&1 &
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python
RUNS=/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs
cd "$(dirname "$0")"
OUT=$(cd ../../chats && pwd)/experiment_matrix
MARK="released baseline: single model"
PLOT="Kings_utm11n_tile119_wy2019 WindyGap_utm13n_tile87_wy2022 Kings_utm11n_tile119_wy2023"
say() { echo "$(date '+%m-%d %T') $*"; }

rescore_lidar() {
    name=$1
    if ! grep -q "$MARK" "$RUNS/$name/eval_lidar.log" 2>/dev/null || ! grep -q "robust statistics" "$RUNS/$name/eval_lidar.log"; then
        nice $PY -u compare_released_vs_temporal.py --run "$name" > "$RUNS/$name/eval_lidar.tmp" 2>&1 \
            && mv "$RUNS/$name/eval_lidar.tmp" "$RUNS/$name/eval_lidar.log"
        say "$name lidar rescored (exit $?)"
    fi
}

stations() {  # run name, figure path
    nice $PY -u evaluate_snotel.py --run "$1" --out "$2" --plot $PLOT > "$RUNS/$1/eval_stations.tmp" 2>&1 \
        && mv "$RUNS/$1/eval_stations.tmp" "$RUNS/$1/eval_stations.log"
    say "$1 stations (exit $?)"
}

figures() {
    name=$1; d="$OUT/$name"; mkdir -p "$d"
    rescore_lidar "$name"
    if [ ! -s "$d/test_tile_predictions.png" ]; then
        nice $PY -u make_tile_comparison_figure_temporal.py --run "$name" --out "$d/test_tile_predictions.png" \
            ASO_50M_SD_Feather_20230206_clean:Feather_utm10n_tile266_wy2023 \
            ASO_50M_SD_USCAKC_20190326_clean:Kings_utm11n_tile119_wy2019 \
            ASO_50M_SD_USCAKN_20190417_clean:Kings_utm11n_tile119_wy2019 \
            ASO_50M_SD_WindyGap_20220526_clean:WindyGap_utm13n_tile87_wy2022 \
            ASO_50M_SD_Kings_20230528_clean:Kings_utm11n_tile119_wy2023 > "$d/test_tile_predictions.log" 2>&1
        say "$name test tiles (exit $?)"
    fi
    [ -s "$d/snotel_timeseries.png" ] || stations "$name" "$d/snotel_timeseries.png"
}

for r in run01 run02_notemporal g1_cnn_tnone_nosnodas; do
    rescore_lidar $r
    grep -q "$MARK" "$RUNS/$r/eval_stations.log" 2>/dev/null || stations $r /tmp/unused_$r.png
done

while true; do
    missing=0
    for s in none eng nat nateng; do for t in none eng nat nateng; do
        name="m_s${s}_t${t}"
        # wait for the queue's own scoring of the run, so two jobs never write its files at once
        if grep -q "evaluated $name\$" "$RUNS/grid.log" 2>/dev/null; then
            figures "$name"
        fi
        [ -s "$OUT/$name/test_tile_predictions.png" ] && [ -s "$OUT/$name/snotel_timeseries.png" ] || missing=$((missing + 1))
    done; done
    if [ $missing -eq 0 ]; then say "ALL FIGURES DONE"; break; fi
    if grep -q "GRID FINISHED" "$RUNS/grid.log" && [ "${last:-}" = done ]; then say "grid finished, $missing cells without figures"; break; fi
    grep -q "GRID FINISHED" "$RUNS/grid.log" && last=done
    sleep 120
done
