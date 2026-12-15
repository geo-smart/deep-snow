# Implementation: spatio-temporal model on `temporal_v0`

How the loader turns a cube into model inputs, how inputs are normalized, and how the first
model works. Written 2026-11-22 for the first training run (`run01`). The reasons behind the
choices are in [`docs/decisions/temporal-model.md`](../decisions/temporal-model.md); the cubes
themselves are described in [`temporal-dataset.md`](temporal-dataset.md).

**Sections "Samples" to "Training" describe that first version.** The code has since gained
options that the final models use; they are listed in
[Changes since the first version](#changes-since-the-first-version-to-2026-12-06) at the end, which
is the place to start for the current state.

Code, all in `scripts/temporal/`:

| File | Contents |
|---|---|
| `temporal_dataset.py` | `TemporalCubes` dataset, per-step feature construction, normalization constants, sample index |
| `temporal_model.py` | `TemporalUNet` and `ConvGRU` |
| `train_temporal.py` | training loop, validation metrics, checkpoints |

Runs are written to `data/temporal_v0/runs/<name>/` (`train.log`, `history.jsonl`, `last.pt`,
`best.pt`).

## Samples

A sample is one 128 × 128 px crop (6.4 km at 50 m) followed through all 22 fourteen-day steps:

| Tensor | Shape | Contents |
|---|---|---|
| `x` | 22, 35, 128, 128 | normalized inputs; missing values are 0 |
| `y` | 22, 128, 128 | lidar depth / 12 m; 0 where there is no label |
| `mask` | 22, 128, 128 | true where a flight gives a valid label at that step |

- **Labels.** Every flight of the cube is placed on its step (`flight_step`). Flights that share
  a step are averaged where both are valid.
- **Training crops.** `index_train.npz` lists every (flight, 1 km cell) pair in which at least
  25% of the cell is labelled. A sample picks one pair at random, centres the crop on that cell
  and shifts it by up to ±48 px, clamped to the tile. Sampling is therefore uniform over
  labelled area and flights.
- **Validation and test crops.** Every non-overlapping 128 px crop of a cube (5 × 5 per tile) that
  contains any label.
- **Augmentation.** Random crop position only; no flips or rotations.
- **Index sizes.** Train 298 cubes, 348,118 labelled pairs; val 44 cubes, 647 grid crops; test 46
  cubes, 516 grid crops. Rebuild with `python temporal_dataset.py --build-index`.

## Per-step features from the daily 1 km data

Daily gridMET, SNODAS and MODIS arrays are reduced to one value per 14-day bin
(`raw_coarse_bins`), normalized, and upsampled bilinearly from 1 km to 50 m. The upsampling
uses the cells under the crop plus a one-cell margin and matches a full-tile interpolation to
within 3e-7.

| Feature | How it is formed from the bin's 14 days |
|---|---|
| `tmean` | daily mean temperature = (tmmn + tmmx) / 2 in °C, averaged over the bin |
| `pdd` | positive degree-days: sum of the daily mean where it is above 0 °C |
| `cum_pdd` | running total of `pdd` from October 1 to the end of the bin |
| `pr` | precipitation sum, mm |
| `cum_pr` | running total of `pr` from October 1 to the end of the bin |
| `sf` | snowfall: sum of precipitation on days whose mean temperature is below 1 °C |
| `cum_sf` | running total of `sf` from October 1 to the end of the bin |
| `srad` | mean downward shortwave, W m⁻² |
| `snodas_sd`, `snodas_swe` | mean SNODAS depth and SWE, m |
| `modis_sc` | mean MODIS NDSI snow cover over days with a valid observation |
| `modis_valid_frac` | fraction of the bin's days with a valid observation |
| `prism` | PRISM annual precipitation normal (static, repeated at every step) |

Properties to keep in mind:

- **Causal.** Step k uses days up to the end of bin k only.
- **Whole-bin features.** A flight early in its bin sees weather from up to 13 days after it.
  For near-real-time use the prediction is made at the end of a bin.
- **No sub-bin timing.** The timing of a storm or warm spell within the two weeks is lost.
- **Crude snowfall.** One 1 °C threshold on the daily mean, not a rain/snow partitioning scheme.
- **Changeable without rebuilding.** The cubes hold the daily data; only the loader changes.

## Input channels and normalization

All constants are fixed (no per-sample or per-tile statistics). Missing values become 0 after
normalization.

| Channels | Treatment |
|---|---|
| `s1_vv`, `s1_vh` | dB, min-max with [−23, 6] and [−28, −5], clipped to [0, 1] |
| `s1_valid` | 1 where both polarizations are valid |
| `s1_snowoff_vv`, `s1_snowoff_vh` | same ranges as the snow-on images |
| `s2_blue` … `s2_swir2` (6) | subtract 1000 where `s2_baseline` ≥ 4.0, divide by 10,000, clip to [0, 1] |
| `s2_ndsi`, `s2_ndvi` | from the corrected reflectances, range [−1, 1] |
| `s2_valid` | 1 where the pixel has data and its scene class is not nodata, defective, cloud shadow, cloud (medium or high probability) or cirrus (classes 0, 1, 3, 8, 9, 10) |
| `elevation`, `slope`, `curvature`, `tpi` | min-max with [−87, 4422] m, [0, 90]°, [−4, 4], [−24, 28], clipped to [0, 1] |
| `northness`, `eastness` | cos and sin of aspect, range [−1, 1] |
| `fcf` | forest cover fraction as stored |
| `snodas_sd` | divided by 12 m and clipped to [0, 1] (same scale as the target) |
| `snodas_swe`, `tmean`, `pdd`, `cum_pdd`, `srad` | divided by 2 m, 20 °C, 400, 4000, 400 W m⁻²; not clipped |
| `pr`, `cum_pr`, `sf`, `cum_sf`, `prism` | divided by 400, 3000, 250, 1800, 3000 mm, then square root; not clipped |
| `modis_sc` | divided by 100 |
| `modis_valid_frac` | as is |
| `dowy` | day of water year of the bin centre / 365 |
| target | lidar depth divided by 12 m, clipped to [0, 1] |

- **Shared with the baseline.** The Sentinel-1, terrain and depth ranges are the 0.1–99.9
  percentile ranges of `deep_snow.dataset.norm_dict`.
- **New inputs.** Divisors are close to the 99th percentile of the training split and nothing is
  clipped above, so rarer extremes exceed 1. The percentiles are in
  `data/temporal_v0/coarse_stats_train.json` (`python temporal_dataset.py --stats`).
- **Sentinel-1 gaps.** The nine WY2016 cubes without Sentinel-1 give zeros with `s1_valid` = 0.
- **PRISM gaps.** The few coastal nodata cells are filled with 0; there is no validity channel.

### Known shortcomings

- **Zero is overloaded.** For min-max channels 0 is both "missing" and "lowest value". The
  validity channels disambiguate Sentinel-1 and Sentinel-2 only.
- **Clipping discards tails** of backscatter, curvature and TPI.
- **Skewed variables kept linear.** Degree-days, SNODAS depth and SWE, and the target.

What an ideal scheme would look like, by type of feature:

| Type | Ideal treatment |
|---|---|
| Naturally bounded (reflectance, indices, fractions, northness) | natural units (as now) |
| Roughly symmetric (temperature, backscatter, terrain, shortwave) | subtract training mean, divide by standard deviation |
| Heavy-tailed, non-negative (precipitation, snowfall, degree-days, SNODAS, PRISM) | square root or log, then scale |
| Target depth | square root, with SNODAS depth transformed the same way |

Two reformulations would also be worth testing: Sentinel-1 as change from the snow-off image,
and cumulative precipitation as a fraction of the PRISM normal.

## Model

`TemporalUNet`: a four-level 2D U-Net applied to every step with shared weights, plus
convolutional GRUs that carry state forward in time at the three coarser levels. 6.61 M
parameters.

```
step k input (35 ch, 128 px)
  │ encoder level 1 (32 ch, 128 px) ────────────────────────────► skip
  │ encoder level 2 (64 ch, 64 px)   + GRU state from step k-1 ──► skip
  │ encoder level 3 (128 ch, 32 px)  + GRU state from step k-1 ──► skip
  │ encoder level 4 (256 ch, 16 px)  + GRU state from step k-1
  ▼ decoder: upsample ×2, concatenate skip, convolve (three times)
1 × 1 convolution → depth map for step k
```

- **Encoder and decoder blocks.** Two 3 × 3 convolutions, each followed by group normalization
  (8 groups) and ReLU. Max-pooling down, bilinear upsampling up.
- **ConvGRU.** One per level 2–4. Gates and candidate state are 3 × 3 convolutions over the
  concatenated input and hidden state; the hidden state starts at zero at step 0. The GRU output
  is added to the level's features, and the sum feeds both the skip connection and the next
  encoder level.
- **No memory at full resolution.** Level 1 goes straight to the decoder, so information from
  earlier steps enters at 100 m or coarser. This was chosen to save GPU memory.
- **Causal.** GRUs run forward only; the output at step k depends on steps 0 to k.
- **Output.** One linear value per pixel and step, for all 22 steps. Predictions are clamped to
  [0, 1] (0–12 m) only when computing metrics.
- **Ablation.** `--no-temporal` builds the same network without the GRUs, so every step is
  predicted independently.

## Training

| Setting | Value |
|---|---|
| Loss | mean squared error on depth / 12 m over labelled steps and pixels only |
| Optimizer | AdamW, weight decay 1e-4, gradient norm clipped at 1.0 |
| Schedule | one-cycle, peak learning rate 3e-4, 5% warm-up, cosine decay |
| Batch | 8 crops (176 frames), bfloat16 mixed precision |
| Epoch | 3,000 random training crops; 40 epochs |
| Validation | all 647 val grid crops each epoch; best checkpoint by validation loss |

Each epoch logs the loss, RMSE, bias, MAE and R² in metres, and the same metrics for SNODAS
depth on the same pixels. On an RTX 3090 an epoch takes about 2 min 45 s and 13 GB of GPU
memory.

Consequences of sparse supervision:

- Steps without a flight get no direct loss; they matter only through the state they pass
  forward.
- Nothing constrains the predictions at unlabelled steps, so the season-long series is not
  guaranteed to be smooth or physically consistent.
- There is no mass-balance or accumulation/melt constraint.

## Changes since the first version (to 2026-12-06)

Everything below is an option of `train_temporal.py`; the defaults still reproduce `run01`. Reasons
and results are in the decisions documents named in the last column.

| Option | What it does | Record |
|---|---|---|
| `--spatial`, `--temporal` {`none`, `eng`, `nat`, `nateng`} | experiment-matrix levels; set `--pixel` (per-pixel network), `--bank` (fixed multi-scale window statistics), `--no-temporal`, and which inputs are given | [`experiment-matrix.md`](experiment-matrix.md) |
| `--drop a,b,…` | leaves out input channels or groups (`snodas`, `cum`, or channel names) | — |
| `--norm v2` | physical units, square root for accumulated amounts, standardized with training statistics (`compute_norm_stats.py`); replaces the fixed ranges in the table above | `candidate-models-1124.md` |
| `--augment` | random flips and 90° rotations of training crops (the same transform for every channel and the label; northness and eastness values are not changed, so they keep the true compass direction) | `candidate-models-1124.md` |
| `--sdd` | adds `sdd_median` and `sdd_nmad`, the MODIS snow disappearance date climatology (`compute_sdd.py`); 37 channels in all | `candidate-models-1124.md` |
| `--ema 0.999` | running average of the weights; the averaged model is validated and saved | `candidate-models-1124.md` |
| `--widths a,b,c,d` | filters per U-Net level, finest first; a fifth entry adds a level | `model-development-1125-1126.md` |
| `--train-split train+val`, `--val-split test` | cubes trained on, and cubes scored after every epoch (their best epoch becomes `best.pt`) | `model-development-1125-1126.md` |
| `--deep-frac`, `--patience` | deep-snow crop sampling (`compute_cell_depth.py`); early stopping. Tried, not used in the final models | `model-development-1125-1126.md` |
| `--memory {gru,lstm}` | recurrent cell (added 2026-12-01) | `model-development-1125-1126.md` |
| `--seed`, `--resume` | seed; continue from `last.pt` | — |

`--increment` (predict the change per step) exists and is not used.

### Memory cell

`temporal_model.MEMORY` maps `gru` to `ConvGRU` and `lstm` to `ConvLSTM`; both take and return
(batch, step, channel, y, x) and sit at U-Net levels 2–4 (kernel 3), or as one per-pixel cell
(kernel 1) in `PixelNet`.

- **ConvLSTM.** One convolution over the concatenated input and hidden state gives the input,
  forget and output gates and the candidate. `c = σ(f)·c + σ(i)·tanh(g)`, `h = σ(o)·tanh(c)`; the
  output is `h`. Both states start at zero; the forget-gate bias starts at 1.
- The module list is still called `gru` in the model so that old checkpoints load.
  `build_model` reads `memory` from the checkpoint's arguments and assumes `gru` when it is absent
  (checkpoints from before 2026-12-01).

### Final configurations

```
train_temporal.py --spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment \
    --epochs 120 --widths 64,128,256,512 --batch 6 \
    --train-split train+val --val-split test --drop <list> [--memory lstm]
```

| Run | `--drop` | Inputs | Memory | Parameters |
|---|---|---|---|---|
| `f3_trainval_widest` | `srad,tmean,pdd,sdd_nmad,sf,prism,s1_snowoff_vv,s1_snowoff_vh` | 29 | GRU | 26.4 M |
| `n1_trainval_widest_nosnodas` | `snodas,sdd_nmad,s1_snowoff_vv,s1_snowoff_vh` | 32 | GRU | 26.4 M |
| `l2_trainval_widest_lstm` | as f3 | 29 | LSTM | 32.6 M |
| `l3_trainval_widest_nosnodas_lstm` | as n1 | 32 | LSTM | 32.6 M |

Repeat seeds (2026-12-03 to 12-05, `--seed 1` or `2` as the only change): `f3_trainval_widest_s1`,
`f3_trainval_widest_s2`, `l3_trainval_widest_nosnodas_lstm_s1`. The seed sets the initial weights,
the crops drawn and the flips and rotations. Between seeds of one configuration, test NMAD differs
by up to 0.02 m and test RMSE by up to 0.012 m (three seeds of f3); quote a configuration as the
mean and range over its seeds.

- 342 training cubes; 500 updates per epoch (3,000 crops, batch 6); seed 0.
- On the RTX 3090: about 17.8 GB (17.9 GB with the LSTM) and 6.8 min per epoch (7.1 min), so
  roughly 14 hours per run.
- Each run directory holds `best.pt` (lowest loss on the `--val-split` cubes), `final.pt` (last
  epoch), `last.pt`, `history.jsonl`, `train.log`. `<run>_last/best.pt` is a copy of `final.pt`,
  so that the scoring scripts can score the last epoch under their usual interface.
- The per-epoch "val" numbers of these runs are on the test cubes.

### Run scripts and monitoring

| Script | Runs |
|---|---|
| `run_f3.sh`, `run_n1.sh` | the two final models (GRU), each followed by scoring |
| `run_l1.sh [name] [gru\|lstm]` | f3's configuration on the training cubes only, selected on validation (`l1_widest_lstm`) |
| `run_l2.sh` | `l2` then `l3`; redraws `chats/lstm_final_status.png` every 5 minutes; `touch runs/<name>/SKIP` skips a run |
| `run_seeds.sh` | repeat seeds of f3 and l3, in the order f3 seed 1, l3 seed 1, f3 seed 2; redraws `chats/seeds_status.png` |
| `lstm_status.py`, `lstm_final_status.py`, `seeds_status.py`, `queue_status.py` | progress plots (RMSE and bias on the scored cubes, training loss, against reference runs) |

All are started detached: `setsid nohup bash <script> >> runs/queue_<x>.log 2>&1 < /dev/null &`.

### Scoring

| Script | Output in `runs/<run>/` |
|---|---|
| `compare_released_vs_temporal.py --run <run>` | `eval_lidar.log`, `residuals.npz`, `released_vs_temporal_flights.csv`: the run and the released single model on the same pixels of 157 test tile-flights (rules in `model-development-1125-1126.md`, "Test-set rules widened") |
| `evaluate_snotel.py --run <run>` | `eval_stations.log`, `snotel_steps.csv`, `snotel_station_years.csv`: stations on the test tiles through the season |
| `permutation_importance.py`, `permutation_importance_time.py`, `permutation_importance_released.py` | `permutation_importance_*_test.json` |

### Boosted trees in place of the per-pixel network (2026-12-06)

`train_xgb.py --name <run> --spatial {none,eng} --temporal {none,eng}` fits an XGBoost regressor
on per-pixel rows, as a check that the experiment matrix does not depend on the per-pixel learner
(`PixelNet`). `run_xgb.sh` trains and scores `x_snone_tnone` and `x_seng_teng`.

- **Inputs.** Exactly those of the matching matrix cell (`m_snone_tnone`, `m_seng_teng`): the same
  channels of the first 35, v1 normalization (missing = 0), and for `eng` the 108 `FilterBank`
  window statistics computed on the 128 px crop. 25 and 143 features.
- **Rows.** 12,000 random training crops drawn as for the networks (seed 0, no augmentation); from
  each labelled step of a crop, 300 labelled pixels at random. Validation: every validation grid
  crop, same sampling, used for early stopping only.
- **Model.** Squared error on depth in metres; `hist` trees, depth 8, learning rate 0.05,
  row and column subsampling 0.8, minimum child weight 20, up to 4,000 rounds, stop after 100
  without improvement on validation. Common defaults, not tuned.
- **Scoring.** `tree_model.TreeModel` gives the booster the call interface of the networks, so
  `compare_released_vs_temporal.py --run <run>` scores it unchanged (it detects `xgb.json` in the
  run directory and predicts only the steps that have flights).
- **Installation.** XGBoost is not in the conda environment; it is installed with
  `pip install --no-deps --target <root>/pylibs xgboost nvidia-nccl-cu12` and added to the path by
  `tree_model.py`. That build does not see the GPU on this machine, so it runs on 32 CPU threads.
- **Size and time as run.** 13.5 M training rows and 0.6 M validation rows; about 5 min to assemble
  the rows; training 13 min for 25 features (best round 1543) and 37 min for 143 features (best
  round 3993 of 4000, so the round limit was reached before early stopping); scoring 3 and 7 min.
  Results are in the decisions document.

### Whole-tile inference for figures

The scoring script predicts a 640 px tile in 2 × 2 windows with a hard cut, which leaves a faint
seam. The figure scripts in `chats/agu_figures/` blend overlapping windows instead:

- `make_tile_prediction_figure.py`: 384 px windows.
- `make_lidar_vs_predicted.py`: `--win` 192 px windows every 64 px, weights tapering linearly to
  the window edge; `--device cuda` caps the process at 18% of GPU memory
  (`torch.cuda.set_per_process_memory_fraction`) so it can run beside a training job (384 px
  windows do not fit under that cap); the prediction is cached in `/tmp`.

Both set `td.NORM` from the checkpoint and `td.CROP = td.TILE`, build the model with
`build_model(len(ck["channels"]), ck["args"], keep=ck.get("keep"))`, and read the step from the
cube's `flight_step`.

### Figure scripts

`chats/agu_figures/make_*.py`, one per figure, each writing PNG and PDF beside itself; listed in
`model-development-1125-1126.md` (two tables of figures).

## Not yet done (as of 2026-11-22; since resolved)

All three items were done: the like-for-like test comparison (`compare_released_vs_temporal.py`),
the no-memory ablation (the experiment matrix; a square-root target was not pursued, `--norm v2`
changed the inputs only), and the snow disappearance date (`--sdd`). The original list:

- Evaluation on the test tiles restricted to the original 233 flights, for a like-for-like
  comparison with the single-date baseline.
- The `--no-temporal` ablation and a square-root target experiment.
- Median snow disappearance date input (MODIS history download in progress,
  `download_modis_history.py`).
