# Experiment design: spatial and temporal context matrix

Written 2026-11-22, while the experiment was running. This document describes the experiment
completely enough to repeat it. Results are not included here.

Related documents:

- [`docs/decisions/experiment-matrix.md`](../decisions/experiment-matrix.md): why the design is
  what it is.
- [`temporal-dataset.md`](temporal-dataset.md): how the data cubes are built.
- [`temporal-model.md`](temporal-model.md): the loader, normalization and first model in more
  detail.

## 1. Question

Snow depth is correlated in space and in time. A model can be given that structure in two ways:

- **Engineered**: we compute summaries of the neighbourhood or of the season so far and pass
  them in as inputs.
- **Natural**: the architecture can look at neighbouring pixels or earlier steps itself and
  learns what to extract.

The experiment asks, separately for space and for time, whether each kind of context helps,
whether one can replace the other, and whether they add up. The practical goal is the best
near-real-time snow depth model for the western US, so every input must be available in near
real time and no model may use information from later than the step it predicts.

Motivation: the first two models trained on this dataset, a CNN with memory and the same CNN
without, tied on validation (0.37 m RMSE). Both received engineered season history, so the
comparison could not show whether temporal information matters at all.

## 2. Data

Dataset `temporal_v0`, described fully in [`temporal-dataset.md`](temporal-dataset.md).

| Property | Value |
|---|---|
| Unit | one cube per 32 km tile and water year |
| Fine grid | 640 × 640 px at 50 m, UTM |
| Coarse grid | 32 × 32 cells at 1 km, same extent, daily |
| Time steps | 22 bins of 14 days, starting October 1 (ends early August) |
| Cubes | 388: 298 train, 44 validation, 46 test |
| Tiles | 151: 120 train, 15 validation, 16 test; a tile is in one split for all its years |
| Water years | 2016–2023 |
| Labels | Airborne Snow Observatory lidar snow depth at 50 m, 249 flights |

Sources and how each is reduced to a step:

| Source | Product | Per-step rule |
|---|---|---|
| Lidar depth | ASO 50 m | each flight is assigned to step `(flight date − Oct 1) // 14`; flights sharing a step are averaged |
| Sentinel-1 | Planetary Computer `sentinel-1-rtc`, descending, one relative orbit per tile-year | acquisition within ±7 days of the bin centre with best coverage; snow-off image near September 10 |
| Sentinel-2 | Planetary Computer `sentinel-2-l2a` | clearest day in the bin; bins under 2% clear are empty |
| Terrain | Copernicus GLO-30 resampled to 50 m; slope, aspect, curvature, TPI from `xdem` | static |
| Forest cover | forest cover fraction raster | static |
| Weather | gridMET daily (tmmn, tmmx, pr, srad), ~4 km resampled to 1 km | see section 3 |
| SNODAS | NSIDC daily depth and SWE, 1 km | mean over the bin |
| MODIS | Terra MOD10A1 v6.1 NDSI snow cover, 500 m averaged to 1 km over valid observations | mean over valid days in the bin |
| PRISM | 1991–2020 annual precipitation normal, 800 m resampled to 1 km | static |

Nine WY2016 cubes have no Sentinel-1 (zeros with a validity flag of 0).

## 3. Inputs

The loader (`scripts/temporal/temporal_dataset.py`) produces 35 input channels per step. Every
model is handed all 35 and selects its own subset internally. Coarse fields are normalized,
then upsampled bilinearly to 50 m.

| Group | Channels | Count |
|---|---|---|
| Sentinel-1 | VV, VH, validity flag, snow-off VV, snow-off VH | 5 |
| Sentinel-2 | blue, green, red, NIR, SWIR1, SWIR2, NDSI, NDVI, validity flag | 9 |
| Terrain base | elevation, forest cover fraction | 2 |
| **Terrain derivatives** | slope, northness, eastness, curvature, TPI | 5 |
| Weather, this step | mean temperature, positive degree-days, precipitation, snowfall, shortwave | 5 |
| **Season totals** | water-year-to-date degree-days, precipitation, snowfall | 3 |
| **SNODAS** | depth, SWE | 2 |
| MODIS | snow cover, fraction of days with a valid observation | 2 |
| Climatology | PRISM annual precipitation | 1 |
| Date | day of water year of the bin centre / 365 | 1 |

The three bold groups are the ones the experiment switches on and off. The other 25 channels
go to every model.

Weather features from the bin's 14 daily values:

- **Mean temperature**: mean of (tmmn + tmmx) / 2, °C.
- **Positive degree-days**: sum of the daily mean temperature where above 0 °C.
- **Precipitation**: sum, mm.
- **Snowfall**: sum of precipitation on days with mean temperature below 1 °C.
- **Shortwave**: mean, W m⁻².
- **Season totals**: running sums of the bin values from October 1 to the end of the bin.

Normalization uses fixed constants; missing values become 0.

| Channels | Treatment |
|---|---|
| Sentinel-1 VV, VH (and snow-off) | dB, min-max [−23, 6] and [−28, −5], clipped to [0, 1] |
| Sentinel-2 bands | subtract 1000 where processing baseline ≥ 4.0, divide by 10,000, clip to [0, 1]; zero where scene class is 0, 1, 3, 8, 9 or 10 |
| NDSI, NDVI | computed from the corrected bands |
| elevation, slope, curvature, TPI | min-max [−87, 4422] m, [0, 90]°, [−4, 4], [−24, 28], clipped |
| northness, eastness | cosine and sine of aspect |
| SNODAS depth | divided by 12 m, clipped to [0, 1] |
| SNODAS SWE, temperature, degree-days, total degree-days, shortwave | divided by 2 m, 20 °C, 400, 4000, 400 W m⁻² |
| precipitation, total precipitation, snowfall, total snowfall, PRISM | divided by 400, 3000, 250, 1800, 3000 mm, then square root |
| MODIS snow cover | divided by 100 |
| Target | lidar depth divided by 12 m, clipped to [0, 1] |

## 4. Design

Two factors, four levels each, fully crossed: 16 models.

| Level | Spatial context | Temporal context |
|---|---|---|
| `none` | per-pixel network, no terrain derivatives | no season totals, no SNODAS, no memory |
| `eng` | per-pixel network + terrain derivatives + filter bank | season totals + SNODAS as inputs |
| `nat` | CNN, no terrain derivatives, no filter bank | memory, no season totals, no SNODAS |
| `nateng` | CNN + terrain derivatives + filter bank | memory + season totals + SNODAS |

Run names are `m_s<spatial>_t<temporal>`, for example `m_snat_teng`.

Classification rules used:

- **Terrain derivatives are engineered spatial context**, because each is computed from a window
  of the elevation model.
- **SNODAS is engineered temporal context**, because it is a snowpack state accumulated through
  the season by another model.
- **Per-step weather is not temporal context**, although each value summarizes 14 days.

## 5. Models

Code: `scripts/temporal/temporal_model.py`. Every model maps inputs of shape (batch, 22 steps,
channels, height, width) to depth of shape (batch, 22, height, width). There are two base
networks, each with an optional memory, and an optional fixed feature generator.

### Per-pixel network (`PixelNet`; spatial `none` and `eng`)

The same small network applied independently at every pixel, written as 1 × 1 convolutions:

1. linear layer to 160 units, ReLU; linear 160 → 160, ReLU
2. *(memory, if enabled)*
3. linear 160 → 160, ReLU; linear 160 → 160, ReLU
4. linear 160 → 1 (depth)

### Convolutional network (`TemporalUNet`; spatial `nat` and `nateng`)

A four-level U-Net applied to every step with shared weights.

- **Encoder**: four blocks of widths 32, 64, 128, 256, at 50, 100, 200 and 400 m. A block is two
  3 × 3 convolutions, each followed by group normalization (8 groups) and ReLU. 2 × 2
  max-pooling between blocks.
- **Decoder**: three times: bilinear upsampling ×2, concatenation with the encoder features of
  that level, one block.
- **Head**: 1 × 1 convolution to one value.

### Memory (temporal `nat` and `nateng`)

A gated recurrent unit (GRU) run forward through the 22 steps. Its state starts at zero at step
0. Its output is added to the features it was computed from. With input features x and state h:

```
z, r = sigmoid(conv([x, h]))        # update and reset gates
n    = tanh(conv([x, r * h]))       # candidate state
h    = (1 - z) * h + z * n
```

- **Per-pixel network**: one GRU of 160 channels with 1 × 1 kernels, between steps 1 and 3
  above. A pixel's state depends only on that pixel's history.
- **Convolutional network**: three GRUs with 3 × 3 kernels, one after each of encoder blocks 2,
  3 and 4 (64, 128 and 256 channels). The sum of features and GRU output feeds both the skip
  connection and the next encoder block. There is no memory at 50 m.

Without memory, each step is predicted independently by the same network.

### Filter bank (spatial `eng` and `nateng`)

Fixed arithmetic with no learned parameters (`FilterBank`), computed inside the model on the
normalized inputs and concatenated to them. 108 features.

- **Base channels (12)**: elevation, slope, northness, eastness, forest cover, Sentinel-2 blue,
  SWIR1, NDSI and validity, Sentinel-1 VV, VH and validity.
- **Windows (4)**: squares of 3, 9, 21 and 41 px (150 m, 450 m, about 1 km, about 2 km),
  centred on the pixel, truncated at the edge of the array the model is given.
- **Per base channel and window**: mean and standard deviation (96 features). The elevation
  standard deviation is multiplied by 20.
- **Per window, elevation only**: elevation minus window mean, multiplied by 20; and the
  east–west and north–south centred differences of the window-mean elevation, multiplied by 25
  (12 features).

### The sixteen models

Inputs are given as direct channels + filter-bank features.

| Spatial ↓ / Temporal → | `none` | `eng` | `nat` | `nateng` |
|---|---|---|---|---|
| `none` | per-pixel; 25; 0.08 M | per-pixel; 30; 0.08 M | per-pixel + memory; 25; 0.24 M | per-pixel + memory; 30; 0.24 M |
| `eng` | per-pixel; 30 + 108; 0.10 M | per-pixel; 35 + 108; 0.10 M | per-pixel + memory; 30 + 108; 0.25 M | per-pixel + memory; 35 + 108; 0.25 M |
| `nat` | CNN; 25; 1.96 M | CNN; 30; 1.96 M | CNN + memory; 25; 6.60 M | CNN + memory; 30; 6.60 M |
| `nateng` | CNN; 30 + 108; 1.99 M | CNN; 35 + 108; 1.99 M | CNN + memory; 30 + 108; 6.63 M | CNN + memory; 35 + 108; 6.64 M |

## 6. Training

Code: `scripts/temporal/train_temporal.py`. Identical for all 16 models.

| Setting | Value |
|---|---|
| Sample | one 128 × 128 px crop (6.4 km) followed through all 22 steps |
| Training crops | pick a (flight, 1 km cell) pair uniformly from the 348,118 pairs in which at least 25% of the cell is labelled; centre the crop on the cell; shift by a uniform random −48 to +48 px in each direction; clamp to the tile |
| Augmentation | none beyond crop position |
| Loss | mean squared error on depth / 12 m, over labelled steps and pixels only |
| Optimizer | AdamW, weight decay 1e-4, gradient norm clipped at 1.0 |
| Schedule | one-cycle, peak learning rate 3e-4, 5% warm-up, cosine decay |
| Batch | 8 crops |
| Length | 40 epochs of 3,000 crops (15,000 updates) |
| Precision | bfloat16 autocast |
| Seed | 0 |
| Validation | each epoch, on all 647 non-overlapping 128 px crops of the validation cubes that contain a label |
| Model selection | the epoch with the lowest validation loss (`best.pt`) |

Predictions are clamped to 0–12 m when computing metrics, not in the loss.

With the same seed, the 16 runs draw crops from the same distribution but not the same sequence:
the data-loader workers are seeded from the random number stream after the model is
initialized, and that differs between architectures. Validation crops are identical.

## 7. Evaluation

Each model is scored with its `best.pt` checkpoint. Whole 640 px tiles are predicted in four
384 px windows (offsets 0 and 256 px in each direction); each window supplies one 320 px
quadrant.

### Lidar on test tiles (`compare_released_vs_temporal.py`)

- **Comparison model**: the recommended single released deep-snow model
  (`deep_snow.resources.get_default_single_model_path()`, the default of the GitHub prediction
  workflows: `ResDepth_lr0.000157…_epochs98_mintestloss0.00090`), no bias correction, run on
  the single-date test tiles in `data/test_tiles` cropped from 641 to 640 px. Until 2026-11-23
  the comparison was the packaged five-member ensemble (median of members), which scores
  0.466 m RMSE on these pixels against 0.491 m for the single model.
- **Tile-flights used**: a test-cube flight that also exists in `data/test_tiles`, whose grid is
  within 25 m of the cube grid.
- **Pixels used**: lidar valid in both sources and no gap in the released model's lidar,
  Sentinel-1 or Sentinel-2 inputs. Tile-flights with fewer than 16,384 such pixels are dropped.
- **Result**: 77 tile-flights, 11.9 M pixels. 29 tile-flights are excluded for grid offset.
- **Metrics**: RMSE, MAE, bias and R², pooled over pixels; median and NMAD of the residuals
  (predicted − lidar) over all pixels and over pixels with lidar depth of at least 0.01 m
  (exact zeros on snow-free ground pin the all-pixel median to 0); per-pixel residuals are
  saved in `<run>/residuals.npz`; also by lidar depth class (0, 0–0.5,
  0.5–1, 1–2, 2–3, 3–4, 4–6, over 6 m) and by site. Each model is scored against the lidar on
  its own grid.

### Stations through the season (`evaluate_snotel.py`)

- **Stations**: every SNOTEL and California CCSS station in the `easysnowdata` collection that
  lies inside a test tile (21 stations), daily snow depth for WY2016–2023.
- **Screening of each season**, in order:
  1. values outside 0–15 m removed;
  2. a change of more than 1.5 m between consecutive observations removes both;
  3. values more than 0.4 m from the 11-day centred rolling median removed;
  4. 10 or more identical consecutive values above 0.3 m removed;
  5. a one-day fall of more than 1 m removes the rest of the season;
  6. a season with fewer than 60 usable days is dropped.
- **Station value at a step**: mean of the bin's days, requiring at least 7 valid days.
- **Model value at a step**: mean of the 3 × 3 pixels around the station.
- **Released model at every step**: run from the cube inputs for that step.
- **Metrics**: R², RMSE and bias over all station steps, over steps with Sentinel-1 and clear
  Sentinel-2 at the station, and per station-year (at least 10 observed steps and a 0.3 m peak).
  SNODAS at the station's 1 km cell is reported alongside.

This is the only check on steps between flights. SNODAS is not independent of these stations.

### Validation history

Loss, RMSE, bias, MAE and R² per epoch, and the same metrics for SNODAS depth on the same
pixels, in `<run>/history.jsonl`.

## 8. How to run

```bash
cd scripts/temporal
python temporal_dataset.py --build-index          # sample index, once
python train_temporal.py --name m_snat_teng --spatial nat --temporal eng   # one cell
python compare_released_vs_temporal.py --run m_snat_teng
python evaluate_snotel.py --run m_snat_teng --out fig.png

# all 16 cells, one after another, unattended and restartable
setsid nohup bash run_grid.sh >> <data root>/runs/grid.log 2>&1 &
```

Outputs per run, in `data/temporal_v0/runs/<name>/`: `train.log`, `history.jsonl`, `last.pt`,
`best.pt`, `eval_lidar.log`, `eval_stations.log`, and the evaluation CSV files.

Environment used: one RTX 3090 (24 GB), 12 loader workers, Python 3.12, PyTorch 2.5.1,
NumPy 1.26, zarr 2.18. An epoch takes about 1 min 45 s without memory; the largest model
(per-pixel with memory and filter bank) used about 21 GB at batch 8 before the width was set to
160.

## 9. Limits of the design

- **Capacity is confounded with "natural" context.** The CNN has 20–80 times the parameters of
  the per-pixel network, and memory roughly triples either network. No size-matched control is
  included.
- **Memory differs between the two networks.** Per-pixel memory is purely temporal and at 50 m;
  CNN memory mixes space and time and starts at 100 m.
- **"Spatial `none`" still sees coarse context.** Weather, SNODAS, MODIS and PRISM are 1 km
  fields interpolated to 50 m.
- **"Temporal `none`" still sees some history.** Per-step weather covers 14 days, and the
  Sentinel-1 snow-off image is a reference from September.
- **One seed per cell.** Validation RMSE varies by about ±0.02 m between late epochs of one
  run; smaller differences between cells need repeat runs.
- **Labels are sparse in time.** A sequence has 2–8 labelled steps of 22, so the memory gets
  little direct supervision, and nothing constrains predictions at unlabelled steps.
- **Flight timing within the bin is ignored.** Inputs can be up to 13 days later than the
  flight they are scored against. This affects all cells.
- **The filter bank sees less context in training than in evaluation**, because its windows are
  truncated at the edge of 128 px crops in training and 384 px windows in evaluation. The same
  holds for the CNN's receptive field.
- **Three earlier CNN runs are references, not cells**: `run01`, `run02_notemporal` and
  `g1_cnn_tnone_nosnodas` had terrain derivatives but no filter bank.
