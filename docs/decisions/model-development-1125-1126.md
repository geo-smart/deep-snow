# Model development, 2026-11-25 to 2026-12-06

Follows [`candidate-models-1124.md`](candidate-models-1124.md). Covers the validation error
analysis, the wind-shelter test, the comparison of `c2_full_snodas` with the released model by
flight and tile, three training runs of 2026-11-25 (train plus validation, deeper, wider), the
per-feature permutation importance, the queue launched on 2026-11-26 and its results, the runs of
2026-11-27, the wider test set and the final models of 2026-11-28 (`f3`, `n1`), and the ConvLSTM
experiment of 2026-12-01 and 12-02. (The file name keeps the original date range.)

Conventions as before: residual = predicted − lidar, metres; median and NMAD on snow pixels (lidar
≥ 0.01 m); test = 77 tile-flights shared with the released single model; diagnosis and tuning on
the validation tiles. One seed per run throughout.

## Decisions taken (by the user unless noted)

- The train/validation/test split is not changed, although the test tiles are an unrepresentative
  subset (13 tiles, dominated by Kings and Tuolumne).
- The SNODAS candidate (`c2_full_snodas`) is the starting model, not the SNODAS-free one.
- Not wanted: image-age inputs. Tabled: learning-rate tuning (1.5e-4, 6e-4), a Landsat 30 m
  snow-persistence layer, a SNODAS-free train-plus-validation run.
- 2026-11-26: with little time left, changes are combined in one run and not attributed singly.
- 2026-11-26: larger networks are accepted where validation improves (reverses "decided against a
  larger network" in the 11-24 record). `w1_wider_snodas` is the starting model from that date.
- 2026-11-26: eight inputs are dropped (list below).

## Validation error analysis (c1 and c2), 2026-11-25

Script `predict_validation_table.py` writes `<run>/val_pixels.npz` (pixel table of the validation
crops with predictions, lidar and covariates). It extends the released model's analysis
(`notebooks/train_val_test/test/test_best_hyperparameters.ipynb`, which uses lidar − predicted).

- Overall the candidates are unbiased on validation (median about 0) with NMAD 0.25–0.26 m.
- Snow deeper than 4 m is 6% of pixels and 48% of squared error. Median residual about −0.5 m at
  4–6 m and −1.8 m above 6 m.
- The error is concentrated in open terrain (forest cover fraction < 0.1: 55% of squared error),
  high terrain (above 3200 m: 38%), steep terrain, and one tile (Kaweah 152: 57%).
- No bias with aspect. Cloudy Sentinel-2 steps are not a problem. The flight-timing effect is
  ±0.05–0.1 m.
- Residuals are not predictable from terrain covariates on held-out tiles: the remaining error
  looks like missing information, not a pattern the model fails to use.

## Wind-shelter index, 2026-11-25

`wind_shelter.py`: maximum upwind shelter angle Sx (Winstral et al., 2002),
`sx(elev, res=50, dirs, dmax=(300, 1500))`, for several wind directions. On validation tiles Sx
correlates with lidar depth (south-west wind, open terrain: +0.31) but not with the candidates'
residuals, and did not predict residuals on held-out tiles. Not added as an input.

## Is c2 better than the released model? (test tiles, per flight and tile)

From `runs/c2_full_snodas/released_vs_temporal_flights.csv`.

- Pooled: NMAD 0.329 vs 0.346, RMSE 0.447 vs 0.491, R² 0.923 vs 0.907.
- Lower RMSE on 62 of 77 tile-flights (median per-flight difference −0.03 m; paired signed-rank
  p ≈ 10⁻⁶) and on 11 of 13 tiles. Resampling tiles gives a 95% interval of −0.088 to −0.007 m for
  the pooled RMSE difference.
- Bias is not better: median −0.037 vs +0.004 m; smaller absolute bias on 41 of 77 flights.
- The pooled gain is concentrated: Tuolumne tile 53 holds 47% of the released model's squared error
  and improves from 0.778 to 0.664 m; Kings tile 119 (29 flights) is a tie (0.423 vs 0.417 m).
- Worse on some large misses: East River 2023-04-01 (0.86 → 1.26 m RMSE, bias −1.06 m); Kings
  2018-06-01 (1.96 → 2.18 m).
- Reading: lower random error on most flights and tiles, slightly larger low bias in deep snow; not
  an across-the-board improvement. The released model's advantages (trained with the validation
  data, selected on these tiles) work against c2 in this comparison.

## Runs of 2026-11-25

All use c2's setup (`--spatial nateng --temporal nateng --sdd --ema 0.999 --norm v2 --augment
--epochs 120`, SNODAS included, seed 0) with one change each. Queues `run_final_1125.sh` (log
`runs/final_1125.log`) and `run_size_1125.sh` (log `runs/size_1125.log`).

| Run | Change | Parameters | Outcome |
|---|---|---|---|
| `f1_trainval_snodas` | `--train-split train+val --val-split test` (the released model's protocol) | 6.6 M | stopped at epoch 30 by decision |
| `d1_deeper_snodas` | `--widths 32,64,128,256,256` (a fifth level at 800 m, without memory) | 9.6 M | stopped at epoch 20 by decision |
| `w1_wider_snodas` | `--widths 48,96,192,384` | 14.9 M | completed |

Network widths for reference: released ResDepth 64/128/256/512/512 (12.6 M, no memory); c2
32/64/128/256 (2.0 M spatial + 4.6 M memory); w1 48/96/192/384 (about 4.5 M + 10.4 M).

**f1 (train plus validation, stopping epoch chosen on test).** Its per-epoch score is computed on
the test cubes (all labelled flights, 128 px grid crops), which is not the 77-flight score; c2
scores 0.415 m RMSE and −0.042 m bias on it. At epoch 28 f1 was at 0.448 m with bias drifting from
−0.051 to −0.069 m, projected to end at 0.42–0.44 m. Stopped as unlikely to beat c2. Fifteen
percent more cubes was expected to be worth 0.005–0.02 m at most, below seed noise. The folder is
kept; it was not scored.

**d1 (deeper).** Validation RMSE and training loss matched c2 to within 0.002 m and a few percent
at every epoch through 20 (0.366 vs 0.365 m at epoch 20). The extra level is effectively unused;
the filter bank already supplies coarse-scale context. Stopped. Its epoch-20 test scores in
`eval_lidar.log` are from a partial run and are not meaningful.

**w1 (wider).**

| | c2 (32–256) | w1 (48–384) | Released |
|---|---|---|---|
| Best validation RMSE (epoch) | 0.344 (87) | 0.328 (112) | — |
| Final training loss (×10⁻³) | 0.88 | 0.81 | — |
| Test median, snow pixels | −0.037 | −0.074 | +0.004 |
| Test NMAD, snow pixels | 0.329 | 0.331 | 0.346 |
| Test RMSE | 0.447 | 0.446 | 0.491 |
| Test R² | 0.923 | 0.923 | 0.908 |
| Test bias at 4–6 m | −0.33 | −0.37 | −0.29 |
| Flights with lower RMSE than released | 62 | 64 | — |
| Station median R² (not independent) | 0.716 | 0.667 | 0.605 |

Validation RMSE at epochs 20/40/60/80/100/120: w1 0.359 / 0.342 / 0.336 / 0.331 / 0.329 / 0.328;
c2 0.365 / 0.354 / 0.348 / 0.345 / 0.346 / 0.345. Training cost: 5.4 min per epoch, 17.6 GB
(c2: 3.5 min, 12.1 GB).

- The validation gain (0.016 m, about 5%) exceeds the seed spread on validation (about 0.010 m);
  w1 was still improving at the end. Training loss also went lower, so the capacity is used.
- On the test tiles w1 ties c2 on NMAD, RMSE and R² and has a lower median. The median difference
  is inside the range of earlier seeds (−0.024 to −0.088 m).
- Reading: capacity helps on tiles that resemble the training data; the test error is dominated by
  low bias in deep snow at two Sierra basins, which width does not fix.

(The bias at 4–6 m here is the mean residual from `eval_lidar.log`; the 11-24 record quotes the
median, −0.27 m for c2 and −0.18 m for the released model.)

## Permutation importance by feature, w1, 2026-11-26

`permutation_importance.py --run w1_wider_snodas --features` (new option: every input channel
shuffled on its own between validation samples; day of water year excluded because it is the same
in every cube). Unshuffled validation RMSE 0.329 m. Rise in RMSE, m:

| Feature | Rise | Feature | Rise | Feature | Rise |
|---|---|---|---|---|---|
| elevation | +0.283 | cum_pr | +0.031 | s2_green | +0.010 |
| sdd_median | +0.236 | s2_valid | +0.025 | s1_valid | +0.009 |
| s2_ndsi | +0.175 | pr | +0.025 | s2_red | +0.007 |
| snodas_sd | +0.141 | s1_vv | +0.023 | s2_swir2 | +0.006 |
| snodas_swe | +0.105 | s2_ndvi | +0.021 | s1_snowoff_vh | +0.005 |
| s2_blue | +0.094 | eastness | +0.020 | prism | +0.005 |
| northness | +0.087 | s2_nir | +0.018 | s1_snowoff_vv | +0.005 |
| s1_vh | +0.080 | tpi | +0.015 | sf | +0.005 |
| s2_swir1 | +0.055 | cum_pdd | +0.014 | pdd | +0.002 |
| modis_sc | +0.050 | modis_valid_frac | +0.014 | sdd_nmad | +0.002 |
| slope | +0.042 | curvature | +0.013 | srad | 0.000 |
| fcf | +0.036 | cum_sf | +0.011 | tmean | −0.002 |

Saved as `runs/w1_wider_snodas/permutation_importance_features_val.json`. Noise level about
0.002 m (from the negative value).

- The median snow disappearance date is the second most important input.
- Per-step weather matters little when SNODAS and the season totals are present (snowfall +0.005 m
  here; +0.188 m in the memory-only model).
- **Dropped from 2026-11-26:** `srad`, `tmean`, `pdd`, `sdd_nmad`, `sf`, `prism`, `s1_snowoff_vv`,
  `s1_snowoff_vh` (29 of 37 channels remain; none of the eight feeds the filter bank).
- Limits: features were tested singly, at the user's choice, so correlated inputs can hide each
  other (the low Sentinel-2 red, green and SWIR2 scores may reflect reliance on blue; these were
  kept). The ranking is specific to a model with SNODAS. Permutation shows use, not whether an
  input contributes to memorization; only retraining shows that.

## Queue of 2026-11-26 (`run_1126.sh`, log `runs/queue_1126.log`, started 10:56)

| Run | Configuration |
|---|---|
| `r2_deep_drop8` | w1 (`--widths 48,96,192,384`) with the eight inputs dropped, deep-snow sampling, new stopping rule |
| `x1_widest` | `--widths 64,128,256,512 --batch 6` (26.4 M parameters, 17.8 GB), eight inputs dropped, new stopping rule; deep-snow sampling only if r2's best validation loss is below w1's (decided by the queue, written to `runs/x1_widest/DEEP_DECISION`) |

Three changes are combined in r2 relative to w1; they will not be separable.

**Deep-snow sampling (`--deep-frac 0.5`, `compute_cell_depth.py`).** Training crops were centred,
with a random shift, on a labelled (flight, 1 km cell) pair chosen uniformly. Now half are chosen
that way and half from the pairs whose mean lidar depth is in the top 10% of the training split
(≥ 2.69 m; 34,812 of 348,118 pairs, holding 41% of summed depth). Validation crops are unchanged.
Caveat: choosing crops by their label is close to weighting the loss towards deep snow (loss
changes did not help the released model) and may add a high bias in shallow snow; the validation
bias by depth is the check. Training loss is not comparable with runs that sample uniformly.

**Stopping rule (`--epochs 200 --patience 20`).** The schedule (5% warm-up, cosine decay to zero)
spans 200 epochs; training stops when the validation loss of the averaged weights has made no new
minimum for 20 epochs. Under a schedule that decays over the whole run the rule is unlikely to
trigger unless a run overfits, so most of the 200 epochs should be expected.

**Batch 6 for x1** gives 500 updates per epoch instead of 375 at the same learning rate.

Monitoring: `queue_status.sh` (text; `chats/overnight_status.png` with validation RMSE, validation
bias and training loss against w1 and c2), `queue_stop.sh [skip]`.

## Figures made for the AGU talk (`chats/agu_figures/`, PNG and PDF, each with its script)

No titles, restrained text, large fonts.

| Figure | Content |
|---|---|
| `context_matrix_rmse_boxplot`, `context_matrix_rmse_barplot` | test RMSE for no context / spatial only / temporal only / both: 0.69 / 0.54 / 0.53 / 0.49 m |
| `context_type_rmse_barplot` | engineered only / natural only / both: 0.51 / 0.51 / 0.49 m |
| `memory_snotel_timeseries` | nine test stations, `m_snateng_tnone` against `m_snateng_tnat` |
| `memory_station_r2_barplot` | station median R² by spatial level, without memory (−0.80 / 0.01 / −0.16 / 0.45) and with (0.56 / 0.72 / 0.56 / 0.73) |
| `candidates_summary_barplot`, `candidates_predicted_vs_lidar`, `candidates_by_depth_barplot`, `candidates_rmse_by_depth` | c1 and c2 against the released model |

## Results of the 2026-11-26 queue and runs of 2026-11-27

### `r2_deep_drop8`: not better than w1

Stopped by the 20-epoch rule at epoch 107 of 200 (best epoch 87). The rule triggered while the
learning rate was still about half its peak, so the run may have been cut short; its training loss
was still falling. (The expectation recorded above, that the rule would rarely trigger, was wrong.)

| | w1 | r2 | c2 | Released |
|---|---|---|---|---|
| Best validation RMSE (epoch) | 0.328 (112) | 0.331 (87) | 0.344 (87) | — |
| Test median, snow pixels | −0.074 | −0.082 | −0.037 | +0.004 |
| Test NMAD, snow pixels | 0.331 | 0.353 | 0.329 | 0.346 |
| Test RMSE | 0.446 | 0.456 | 0.447 | 0.491 |
| Test R² | 0.923 | 0.920 | 0.923 | 0.908 |
| Test mean bias at 4–6 m | −0.37 | −0.51 | −0.33 | −0.29 |
| Flights with lower RMSE than released | 64 | 60 | 62 | — |
| Station median R² (not independent) | 0.667 | 0.586 | 0.716 | 0.605 |

- Deep-snow sampling did not reduce the deep-snow bias on test; it came out larger, within the
  range earlier seeds showed (median at 4–6 m from −0.31 to −0.51 m).
- r2 led w1 by about 0.005 m on validation through epoch 30 (at first in RMSE only, with a
  positive bias that decayed to zero by epoch 20), then levelled off.
- The three changes (sampling, dropped inputs, schedule) are not separable. The eight dropped
  inputs did no visible harm.
- Because r2's best validation loss (0.762 × 10⁻³) was above w1's (0.749 × 10⁻³), the queue ran x1
  without deep-snow sampling.

### `x1_widest` (64/128/256/512, batch 6, eight inputs dropped, no deep-snow sampling)

History: started 2026-11-26 20:37; ended by decision at epoch 112 on 11-27 09:45 (validation
trailing w1) and its best checkpoint scored; resumed at 09:52 with the stopping rule off
(`run_1127.sh`, `--patience 0`) after that checkpoint gave the best test scores so far; paused
after epoch 155 at 14:55 to score the best checkpoint again, resumed 14:59
(`score_then_resume_x1.sh`). 6.8 min per epoch, 17.8 GB. **Stopped by decision at 15:36 after
epoch 160 of 200**; the best checkpoint was still epoch 149, so the epoch-149 column below is x1's
final result (validation 0.336 m at epoch 160, training loss 0.70 × 10⁻³).

| | x1, epoch 107 | x1, epoch 149 | w1 |
|---|---|---|---|
| Validation RMSE | 0.3353 | 0.3349 | 0.328 |
| Test median, snow pixels | −0.077 | −0.073 | −0.074 |
| Test NMAD, snow pixels | 0.322 | 0.325 | 0.331 |
| Test RMSE | 0.436 | 0.435 | 0.446 |
| Test R² | 0.927 | 0.927 | 0.923 |
| Test mean bias at 4–6 m | −0.39 | −0.40 | −0.37 |
| Flights with lower RMSE than released | 65 | 63 | 64 |
| Station median R² (not independent) | 0.637 | 0.667 | 0.667 |

Logs: `runs/x1_widest/eval_lidar_epoch107.log`, `eval_lidar_pause.log` (epoch 149) and the
matching station logs.

- Validation has been flat at 0.335–0.336 m from about epoch 105 to at least 155, behind w1. At a
  matched point in the learning-rate schedule (45% of peak: w1 epoch 66, x1 epoch 112) the two
  have the same validation RMSE (0.335 m) while x1's training loss is lower (0.84 against about
  1.00 × 10⁻³).
- Training loss kept falling (0.81 → 0.71 × 10⁻³ from epoch 110 to 154) with validation loss flat
  at 0.78 × 10⁻³: the first run whose logged training loss is below its validation loss. Test
  scores did not change between epochs 107 and 149. The extra fitting neither helps nor hurts on
  held-out tiles.
- x1's test scores are nominally the best of any model (about 0.010 m RMSE and 0.005–0.009 m NMAD
  better than w1 and c2), inside seed noise, with the same low bias. Both checkpoints are from one
  run. Resuming x1 because of its test score is a mild selection on the test tiles and must be
  stated if x1 is presented.
- Reading: on validation, width stops paying at 48–384.

### Training loss against validation loss (as logged, × 10⁻³, last five epochs)

c2 0.92 / 0.83; w1 0.81 / 0.75; x1 at epoch 112 0.84 / 0.78; r2 1.40 / 0.77 (its training crops
are deeper). The two are not like-for-like (random augmented crops centred on labelled cells
against a fixed grid; raw against averaged weights; mean of batch means against pooled pixels).
A scoring of the training cubes with the validation procedure was offered and declined.

### Permutation importance by feature, x1 (2026-11-27)

`runs/x1_widest/permutation_importance_features_val.json`; unshuffled validation RMSE 0.336 m. Rise
in RMSE, m (w1 in brackets): elevation +0.281 (+0.283); s2_ndsi +0.234 (+0.175); sdd_median
+0.210 (+0.236); snodas_sd +0.145 (+0.141); s2_blue +0.112 (+0.094); snodas_swe +0.110 (+0.105);
northness +0.084 (+0.087); slope +0.060 (+0.042); s1_vh +0.054 (+0.080); cum_pr +0.054 (+0.031);
modis_sc +0.053 (+0.050); fcf +0.051 (+0.036); s2_swir1 +0.040 (+0.055); s2_ndvi +0.036 (+0.021);
eastness +0.027 (+0.020); s1_vv +0.027 (+0.023); s2_valid +0.026 (+0.025); s2_red +0.022 (+0.007);
s2_nir +0.019 (+0.018); modis_valid_frac +0.019 (+0.014); cum_pdd +0.018 (+0.014); tpi +0.015
(+0.015); curvature +0.015 (+0.013); cum_sf +0.014 (+0.011); s2_green +0.011 (+0.010); s2_swir2
+0.010 (+0.006); pr +0.009 (+0.025); s1_valid +0.005 (+0.009); the eight dropped inputs 0.

The ranking matches w1's. No remaining input is at zero; the weakest are s1_valid, pr, s2_swir2
and s2_green. No further inputs were dropped.

**Effect of dropping the eight inputs: not attributed.** Both runs without them (r2, x1) also
changed other things; neither beat w1 on validation; x1's nominal edge on test is inside seed
noise and confounded with width, batch size and schedule. Reading: no visible harm, no evidence of
benefit. A clean test (w1 with only the eight inputs dropped, about 11 hours) was offered and not
run.

### `f3_trainval_widest` (started 2026-11-27 16:10, `run_f3.sh`, log `runs/queue_f3.log`)

Aim (user): the best model we can currently make that is comparable with the released model, that
is, trained with the validation cubes folded in and with the stopping epoch chosen on the test
cubes. It replaces `f2_trainval_wider` (the same protocol with w1's configuration), which was
queued earlier that day and never started (`run_1127_f2.sh` is obsolete).

- Configuration as x1, chosen because the criterion under this protocol is test performance and x1
  is the best configuration on test (the released model's hyperparameters were also chosen on
  test): widths 64/128/256/512, batch 6, eight inputs dropped (29 channels), SNODAS, uniform crop
  sampling; 26.4 M parameters.
- `--train-split train+val --val-split test` (342 cubes); 120 epochs, no early stopping. 120 and
  not 200 because x1's test scores did not change between epochs 107 and 149.
- Two models are scored on test lidar and stations: `f3_trainval_widest` (lowest loss on the test
  cubes) and `f3_trainval_widest_last` (last epoch, no selection).
- Its per-epoch numbers are on the test cubes and are not comparable with other runs' validation
  numbers. Its scores are optimistic by construction, as the released model's are; the held-out
  estimates remain those of c2, w1 and x1.

**Results** (finished 2026-11-28 05:59; 77 shared test tile-flights; residual = predicted − lidar;
median and NMAD on snow pixels). Lowest test-cube loss was at epoch 86 of 120 (RMSE on the test
cubes 0.402 m; 0.403 m at the last epoch).

| Model | Test median | Test NMAD | Test RMSE | R² | Mean bias 4–6 m | Flights better than released | Station R² |
|---|---|---|---|---|---|---|---|
| Released | +0.004 | 0.346 | 0.491 | 0.908 | −0.29 | — | 0.605 |
| x1 (held out) | −0.073 | 0.325 | 0.435 | 0.927 | −0.40 | 63 | 0.667 |
| f3, best on test (epoch 86) | −0.053 | 0.311 | 0.432 | 0.928 | −0.30 | 67 | 0.603 |
| f3, last epoch | −0.061 | 0.311 | 0.431 | 0.928 | −0.32 | 68 | 0.606 |

- Against the released model under the same protocol: NMAD 10% lower, RMSE 12% lower, lower RMSE
  on 67–68 of 77 tile-flights and at 8–9 of 10 sites (USCOGE is level or slightly worse, with a
  bias of −0.22 m against −0.08 m). The median is still low by 0.05–0.06 m where the released
  model's is zero.
- Against x1: NMAD 0.014 m lower, RMSE 0.003–0.004 m lower, deep-snow bias back to the released
  model's level. One seed each, so the RMSE difference is within noise; the NMAD and bias
  differences are of the size that seeds alone have produced.
- Choosing the epoch on test made almost no difference: the last-epoch model, which involves no
  selection, scores the same. The optimism in f3's scores therefore comes from the configuration
  having been chosen on test (x1), not from the stopping epoch.
- Station R² (0.60) equals the released model's and is below x1's and c2's; station RMSE is worse
  than the released model's (0.47 vs 0.40 m median). These models receive SNODAS, so stations are
  not an independent test.

## Test-set rules widened, all candidates rescored (2026-11-28)

Decision (user): use the rules that keep the most test data, and define snow pixels as lidar
depth > 0 as in the manuscript.

Until now `compare_released_vs_temporal.py` scored 77 of the 187 flight-by-tile pairs in the test
cubes (11.9 M pixels, 9.0 M with snow). What each rule removed:

| Rule | Tile-flights | Pixels | Origin | Now |
|---|---|---|---|---|
| Test tile and cube grids 25 m or more apart | 29 | about 2.4 M | comparison script | fixed: the 640 px window is shifted by one pixel where that aligns the grids better (test tiles are 641 px); misregistration is at most 25 m |
| Fewer than 16,384 valid pixels | 61 | 0.24 M | manuscript test notebook (`test_best_hyperparameters.ipynb`, cell 9) | kept in pooled statistics; left out of per-flight win counts only (`min16k` flag in the flights table and in `residuals.npz`; `--min-valid 16384` restores the old rule) |
| No file in `data/test_tiles` | 20 | not measured | WY2016 Tuolumne flights and one of July 2017 | cannot be scored: the released model has no inputs |
| Released model's Sentinel-1/2 gap maps not zero | — | 0.5 M within kept flights | manuscript test notebook | kept: the released model cannot handle missing inputs |

Lidar depth > 0 selects the same pixels as ≥ 0.01 m (cube lidar is stored in whole centimetres).
Three test tiles of mid-August 2017 fall outside the 22 steps and cannot be scored by the
temporal model. Ten tile-flights have no valid pixel.

Result: 157 tile-flights, 14.5 M pixels, 11.16 M with snow (manuscript Fig. 4: about 11.2 M); 96
tile-flights have at least 16,384 valid pixels. Earlier in this note, and in earlier notes, scores
are on the 77 tile-flights; those outputs are kept in each run directory with the suffix `_77`.
Script: `scripts/temporal/rescore_1128.sh`, log `runs/rescore_1128.log`.

Residual = predicted − lidar; median and NMAD on snow pixels; RMSE and R² on all compared pixels;
"flights" = tile-flights (of 96) with lower RMSE than the released model.

| Model | Test median | Test NMAD | Test RMSE | R² | Mean bias 4–6 m | Flights |
|---|---|---|---|---|---|---|
| Released | +0.001 | 0.323 | 0.470 | 0.905 | −0.30 | — |
| c2 | −0.029 | 0.302 | 0.426 | 0.922 | −0.34 | 78 |
| w1 | −0.051 | 0.302 | 0.422 | 0.923 | −0.38 | 81 |
| r2 | −0.062 | 0.319 | 0.433 | 0.919 | −0.51 | 76 |
| x1 | −0.054 | 0.293 | 0.412 | 0.927 | −0.40 | 80 |
| f3, best on test | −0.031 | 0.284 | 0.410 | 0.927 | −0.30 | 84 |
| f3, last epoch | −0.037 | 0.284 | 0.410 | 0.928 | −0.32 | 85 |

- The ranking of models is unchanged. Every model, the released one included, scores better on the
  wider set, and the low median of the new models is roughly halved (the added Tuolumne tile 53
  flights are less underpredicted).
- f3 against the released model: NMAD 12% lower, RMSE 13% lower, lower RMSE on 85 of 96
  tile-flights. One site added by the wider rules is worse (USCAJW, 6 tile-flights, RMSE 1.10 vs
  1.06 m), as is USCOGE on bias.
- The released model on snow pixels of this set: RMSE 0.53 m, MAE 0.33 m, R 0.94, relative error
  median 18.1% (manuscript Fig. 4: 0.55 m, 0.36 m, 0.93, 20.2%). The sets are close, not
  identical.
- f3's selection of the stopping epoch used the test cubes, not this pixel set; the two f3 models
  remain indistinguishable.

Figures in the layout of manuscript Fig. 4 (residual sign lidar − predicted, as in the manuscript):
`chats/agu_figures/performance_fig4_<run>.png` and `..._released.png`
(`make_performance_fig4.py`); released and new model on shared axes with a per-flight panel:
`released_vs_new_overlay_<run>.png` (`make_released_vs_new_overlay.py`).

## Permutation importance on test: f3 (last epoch) and the released model (2026-11-28)

Both on the test split, the only data neither model was fitted to (both were trained on train +
validation). Day of water year is not permuted for either model (user decision). Rise in RMSE (m)
when one input is replaced by the same input from another sample.

**f3, last epoch** (`permutation_importance.py --run f3_trainval_widest_last --split test
--features`; crops from all labelled pixels of the test cubes, 15.6 M pixels, base RMSE 0.404 m, one
shuffle, partner = next sample of a shuffled batch and so sometimes the same tile):
elevation +0.390, s2_ndsi +0.251, sdd_median +0.193, snodas_sd +0.163, snodas_swe +0.133,
northness +0.118, modis_sc +0.113, s1_vv +0.089, s1_vh +0.089, s2_blue +0.088, fcf +0.071,
cum_pr +0.067, s2_swir1 +0.061, slope +0.060, s2_valid +0.056, modis_valid_frac +0.055,
s2_ndvi +0.040, s2_nir +0.034, eastness +0.029, s1_valid +0.029, s2_red +0.024, s2_swir2 +0.021,
cum_sf +0.016, pr +0.016, s2_green +0.014, curvature +0.013, tpi +0.013, cum_pdd +0.010. The eight
dropped inputs give exactly zero.

**Released single model** (new script `permutation_importance_released.py`; the 157 tile-flights
and 14.5 M valid pixels of the scoring, base RMSE 0.470 m as in the scoring; mean of five
assignments, partner always on a different tile; standard deviation between assignments in
brackets): snodas_sd +1.084 (0.045), elevation +0.809 (0.051), blue +0.419 (0.025), ndsi +0.273
(0.024), slope +0.210 (0.023), fcf +0.209 (0.010), northness +0.152 (0.009), swir1 +0.115 (0.013),
curvature +0.042 (0.000), delta_cr +0.017 (0.001). Output:
`runs/released_single/permutation_importance_features_test.json`.

Reading, with the limits of the method (reliance, not value; correlated inputs hide each other;
the two tables differ in pixel set, in how partners are chosen and in that the temporal model's
inputs are swapped over all 22 steps):
- The released model leans on SNODAS far more than the new one: shuffling SNODAS depth more than
  triples its error (0.47 → 1.55 m); for f3 the two SNODAS inputs add 0.13–0.16 m each.
- Elevation is first or second for both. f3's next inputs are ones the released model does not
  have (median snow disappearance date, MODIS snow cover).
- Sentinel-1 is nearly unused by the released model (+0.017 m) and moderately used by f3
  (+0.09 m for each polarization).
- f3 spreads its reliance over many inputs; no single input other than elevation raises its error
  by more than about 60%.

### By data-source category (2026-11-28)

All inputs of a category swapped together (`--categories` in both scripts; same pixels, partners
and repeats as the per-input runs above). Rise in RMSE (m); in brackets, the multiple of the base
RMSE (released 0.470 m, f3 0.404 m).

| Category | Released model | f3, last epoch |
|---|---|---|
| SNODAS | +1.084 (3.3×) | +0.415 (2.0×) |
| Sentinel-2 | +0.813 (2.7×) | +0.445 (2.1×) |
| Elevation | +0.809 (2.7×) | +0.390 (2.0×) |
| Terrain derivatives | +0.278 (1.6×) | +0.190 (1.5×) |
| Forest cover | +0.209 (1.4×) | +0.071 (1.2×) |
| Terrain and forest, all | +0.855 (2.8×) | +0.504 (2.2×) |
| Sentinel-1 | +0.017 (1.04×) | +0.082 (1.2×) |
| MODIS snow history | — | +0.377 (1.9×) |
| Weather | — | +0.172 (1.4×) |

Inputs per category. Released: SNODAS depth; blue, SWIR1, NDSI; cross-ratio change; elevation;
northness, slope, curvature; forest cover. f3: SNODAS depth and SWE; six bands, NDSI, NDVI and
validity; VV, VH and validity; elevation; slope, northness, eastness, curvature, TPI; forest cover;
median snow disappearance date, MODIS snow cover and clear fraction; cumulative degree-days,
precipitation and snowfall, and per-step precipitation (inputs dropped from f3 are listed in the
script's categories but have no effect).

- Grouping removes most of the apparent resistance of f3: per input its largest non-elevation rise
  was +0.25 m, but whole categories cost +0.38 to +0.45 m. The two SNODAS inputs together cost
  +0.415 m against +0.163 and +0.133 m singly, so each was covering for the other.
- f3 is still less dependent on any one source than the released model (about 2× the base error
  for its top four categories, against 2.7–3.3× for the released model's top three).
- Sentinel-1 remains minor for both. For f3 the three Sentinel-1 inputs together (+0.082 m) cost
  slightly less than VV or VH alone (+0.089 m each): a consistent wrong pair does less harm than a
  mismatched one.

## Ensemble size (2026-11-28, for an AGU slide)

Error against the number of models averaged (mean of predictions), every combination of members,
on the 14.5 M scored test pixels (median and NMAD on snow pixels, sign lidar − predicted; RMSE on
all pixels). Families: the five released models (per-member residuals from
`scripts/temporal/released_member_predictions.py`, `runs/released_single/member_residuals_test.npz`)
and four held-out variants of the temporal model (c2, w1, r2, x1: different configurations, not
repeat seeds). Figure and script: `chats/agu_figures/ensemble_size.png`,
`make_ensemble_size_figure.py`; numbers in `ensemble_size_results.json`.

| Models averaged | Released: NMAD (range) | median | RMSE | New variants: NMAD (range) | median | RMSE |
|---|---|---|---|---|---|---|
| 1 | 0.330 (0.323–0.338) | −0.005 | 0.468 | 0.304 (0.293–0.319) | +0.049 | 0.423 |
| 2 | 0.314 (0.307–0.322) | −0.008 | 0.453 | 0.290 (0.283–0.296) | +0.048 | 0.408 |
| 3 | 0.308 (0.303–0.313) | −0.009 | 0.448 | 0.285 (0.279–0.288) | +0.048 | 0.403 |
| 4 | 0.306 (0.303–0.308) | −0.010 | 0.445 | 0.282 | +0.048 | 0.401 |
| 5 | 0.304 | −0.010 | 0.444 | — | — | — |

- Averaging lowers NMAD by 7–8% and RMSE by about 5% in both families, with most of the gain from
  the second and third member; the median does not move. Every ensemble of two or more is better
  than the average single member of its family.
- The released five-model ensemble (NMAD 0.304 m, RMSE 0.444 m) is level with one average new
  variant on NMAD (0.304 m) and behind it on RMSE (0.423 m); f3 as a single model is 0.284 / 0.410.
- The released pipeline combines members by the median; the mean is used here for both families.
- No repeat-seed ensemble of the final configuration exists.

## Runs of the evening of 2026-11-28

- **Experiment matrix rescored** on the wider test set (157 tile-flights; `rescore_matrix_1128.sh`,
  earlier outputs kept as `_77`). Test RMSE (m), rows spatial context, columns temporal context
  (none / engineered / natural / both): none 0.665, 0.555, 0.550, 0.507; engineered 0.610, 0.482,
  0.502, 0.463; natural 0.571, 0.498, 0.487, 0.470; both 0.515, 0.476, 0.460, 0.469. Released 0.470.
  Same pattern as on the 77 tile-flights, each cell 0.02–0.03 m lower. Figures in
  `chats/agu_figures/`: `context_matrix_heatmap.png` (test), `..._val.png` (validation RMSE at the
  best-validation epoch), `..._77.png`; the two matrix bar plots were regenerated.
- **Seed noise for the matrix** (same 40-epoch setup, 77 tile-flights): standard deviation of test
  RMSE about 0.02 m (three memory-only seeds 0.482 / 0.526 / 0.496); on validation the same seeds
  span 0.010 m. Differences inside the lower-right nine cells are not resolved on test. On
  validation, temporal "both" is the best column in every row.
- **Permutation by time** (`permutation_importance_time.py`, f3 last epoch, test): each
  time-varying category swapped at all steps, at the scored step only, or at earlier steps only.
  Rise in RMSE (m) from 0.404: SNODAS +0.415 / +0.210 / +0.161; Sentinel-2 +0.445 / +0.243 /
  +0.176; Sentinel-1 +0.082 / +0.030 / +0.053; MODIS snow cover and clear fraction +0.170 /
  +0.117 / +0.062; weather +0.172 / +0.081 / +0.058 (all / current only / history only). The
  "all steps" values reproduce the category run. The model relies on the history of every
  category, at 40–75% of the strength of its reliance on the current step (more than the current
  step for Sentinel-1). Weather includes running totals, so its "current" value already carries
  the season. Reliance, not value: a model without memory would also be hurt by a wrong current
  step.
- **`n1_trainval_widest_nosnodas`** (queued 19:35, training started 19:46, `run_n1.sh`, log `runs/queue_n1.log`): f3
  without SNODAS, same protocol (train + validation, 120 epochs, widths 64–512, batch 6, scored on
  the test cubes each epoch; best-on-test and last-epoch models). Dropped: snodas_sd, snodas_swe,
  sdd_nmad, s1_snowoff_vv, s1_snowoff_vh. The five weather inputs dropped from f3 (srad, tmean,
  pdd, sf, prism) are restored, because the eight inputs were chosen on a model that had SNODAS;
  32 input channels. About 14 hours.
  **Finished 2026-11-29 09:34** (best epoch on test 98). On the 157 test tile-flights (released /
  f3 last / n1 last / n1 best-on-test): snow-pixel median +0.001 / −0.037 / −0.070 / −0.057 m;
  NMAD 0.323 / 0.284 / 0.310 / 0.310 m; RMSE 0.470 / 0.410 / 0.437 / 0.434 m; R² 0.905 / 0.928 /
  0.918 / 0.919; bias at 4–6 m −0.30 / −0.32 / −0.48 / −0.47 m; lower RMSE than released on — /
  85 / 77 / 75 of 96 tile-flights. Kings is worse than released without SNODAS (0.439 against
  0.411 m; f3 0.382). Stations, steps with snow (n = 1183), RMSE: SNODAS 0.577, f3 last 0.699,
  released 0.777, n1 last 0.801 m (bias −0.021 m against −0.230 m for released); n1 has lower
  RMSE than released in 33 of 83 station-years (f3: 37). Reading: without SNODAS the model still
  beats the released model (which has SNODAS) on lidar, by about half of f3's margin, with a
  larger underestimate of deep snow; at stations it does not beat the released model.
  **Permutation importance of n1 (last epoch) on test, 2026-11-30** (base RMSE 0.428 m; same
  scripts and files as for f3, in `runs/n1_trainval_widest_nosnodas_last/`). Categories (f3 in
  parentheses): weather +0.542 (+0.17; four more weather inputs here), Sentinel-2 +0.491 (+0.45),
  MODIS snow history +0.484 (+0.38), elevation +0.425 (+0.39), terrain derivatives +0.191
  (+0.19), Sentinel-1 +0.117 (+0.08), forest cover +0.059 (+0.07). Features, top ten: elevation
  +0.425, sdd_median +0.232, s2_ndsi +0.231, modis_sc +0.204, s1_vh +0.111, northness +0.108,
  s2_blue +0.073, slope +0.069, s1_vv +0.066, s2_swir1 +0.063; the largest single weather input
  is pr at +0.052 (the weather inputs are redundant with each other); tmean and srad −0.003
  (unused). By time (all / current only / history only): Sentinel-2 +0.491 / +0.237 / +0.231;
  Sentinel-1 +0.117 / +0.034 / +0.098; MODIS snow cover +0.227 / +0.166 / +0.076; weather
  (without the static prism) +0.517 / +0.129 / +0.338. Against f3, reliance on history rises for
  every category, most for weather (+0.058 to +0.338). Reading: without SNODAS the model
  accumulates the season from the weather sequence itself.
- Planned after it, not yet approved to start: two more seeds of f3; two more seeds of the
  lower-right nine matrix cells. (Still not run as of 2026-12-02.)

## ConvLSTM in place of ConvGRU (2026-12-01 and 12-02)

Question (user): does an LSTM carry the season better than the GRU? The GRU's state is a bounded
blend of old and new; the LSTM's cell state is updated additively and is unbounded, so it can act as
a running total. Code: `ConvLSTM` in `temporal_model.py`, selected with `--memory lstm` (default
`gru`; checkpoints from before 2026-12-01 have no entry and load as GRU). Same place in the network
(U-Net levels 2–4), forget-gate bias starts at 1. At widths 64/128/256/512 the model has 32.64 M
parameters against 26.44 M, uses 17.9 GB against 17.8 GB, and an epoch takes about 4% longer.

### `l1_widest_lstm`: training cubes only (`run_l1.sh`, log `runs/queue_l1.log`)

f3's configuration with `--memory lstm` as the only change, but trained on the training cubes and
selected on the validation cubes: 120 epochs, widths 64/128/256/512, batch 6, eight inputs dropped,
seed 0. Started 2026-12-01 14:13, finished 12-02 04:54; best validation epoch 101.

GRU reference: `x1_widest` (best epoch 149). Not an exact match: x1 used a 200-epoch schedule
stopped at epoch 160. A matched 120-epoch GRU run (`bash run_l1.sh l0_widest_gru gru`, about 14
hours) was proposed and has not been run.

| | x1 (GRU) | l1 (LSTM) |
|---|---|---|
| Validation RMSE, best epoch (m) | 0.335 | 0.325 |
| Test median, snow pixels (m) | −0.054 | −0.058 |
| Test NMAD, snow pixels (m) | 0.293 | 0.293 |
| Test RMSE (m) | 0.412 | 0.420 |
| Test R² | 0.927 | 0.924 |
| Mean bias 3–4 m / 4–6 m / > 6 m (m) | −0.25 / −0.40 / −1.46 | −0.27 / −0.41 / −1.47 |
| Tile-flights (of 96) better than released | 80 | 77 |
| Kings / Carson RMSE (m) | 0.392 / 0.268 | 0.405 / 0.317 |
| Stations, steps with snow: RMSE / bias (m) | 0.717 / −0.12 | 0.697 / −0.18 |
| Station-years (of 83) better than released | 48 | 51 |

Test = 157 tile-flights. l1 at stations: median R² per station-year 0.671 (released 0.605).

- Validation: the LSTM is better by 0.010 m, and the gap is steady through training (validation
  RMSE at epochs 20 / 40 / 50: LSTM 0.361 / 0.338 / 0.333, GRU 0.360 / 0.349 / 0.348).
- Test lidar: level on NMAD, slightly worse on RMSE (0.008 m) and on per-flight wins. The deep-snow
  bias did not move.
- Stations: slightly better RMSE, with a larger low bias.
- Reading. The assistant first called the validation gain "within seed noise"; the user objected,
  and the objection stands: the 0.02 m seed figure was measured on test RMSE, and the same seeds
  span about 0.010 m on validation, so a steady 0.010 m validation gap is at the edge of that
  range, not inside it. On test the two are not separable with one seed each. Validation and test
  again rank models differently (item 6 of the next section).

### `l2_trainval_widest_lstm` and `l3_trainval_widest_nosnodas_lstm` (`run_l2.sh`, log `runs/queue_l2.log`)

Decision (user, 2026-12-02): fold the validation cubes in and compare with the two final models on
the same schedule. `--memory lstm` is the only change from the GRU originals.

| Run | As | Inputs |
|---|---|---|
| `l2_trainval_widest_lstm` | `f3_trainval_widest` | 29, with SNODAS |
| `l3_trainval_widest_nosnodas_lstm` | `n1_trainval_widest_nosnodas` | 32, no SNODAS |

`--train-split train+val --val-split test`, 120 epochs, widths 64/128/256/512, batch 6, seed 0.
Each is scored on test lidar (157 tile-flights) and stations twice: `<name>` (lowest loss on the
test cubes) and `<name>_last` (last epoch, no selection). `touch runs/<name>/SKIP` skips a run.
Progress plot, redrawn every 5 minutes: `chats/lstm_final_status.png` (`lstm_final_status.py`;
RMSE and bias on the test cubes and training loss, against f3 and n1).

**Results** (l2 finished 2026-12-03 00:21, best epoch on the test cubes 106; l3 finished 14:56,
best epoch 74). Last-epoch models, 157 test tile-flights; residual = predicted − lidar; median and
NMAD on snow pixels; "flights" = tile-flights (of 96) with lower RMSE than the released model.

| | f3 (GRU) | l2 (LSTM) | n1 (GRU, no SNODAS) | l3 (LSTM, no SNODAS) |
|---|---|---|---|---|
| RMSE on the test cubes, last / best epoch (m) | 0.403 / 0.402 | 0.409 / 0.407 | 0.428 / 0.426 | 0.412 / 0.409 |
| Test median (m) | −0.037 | −0.056 | −0.070 | −0.054 |
| Test NMAD (m) | 0.284 | 0.283 | 0.310 | 0.287 |
| Test RMSE (m) | 0.410 | 0.417 | 0.437 | 0.416 |
| R² | 0.928 | 0.925 | 0.918 | 0.925 |
| Mean bias 2–3 / 3–4 / 4–6 / > 6 m (m) | −0.17 / −0.23 / −0.32 / −1.51 | −0.18 / −0.24 / −0.34 / −1.45 | −0.20 / −0.32 / −0.48 / −1.60 | −0.14 / −0.29 / −0.49 / −1.58 |
| Flights | 85 | 82 | 77 | 80 |
| Kings / Tuolumne RMSE (m) | 0.382 / 0.507 | 0.400 / 0.519 | 0.446 / 0.525 | 0.402 / 0.520 |
| Stations, steps with snow: RMSE / bias (m) | 0.699 / −0.081 | 0.695 / −0.071 | 0.801 / −0.021 | 0.804 / −0.046 |
| Station-years (of 83) better than released | 37 | 39 | 33 | 32 |
| Station-year median R² | 0.606 | 0.552 | 0.470 | 0.530 |

Best-on-test versions: l2 median −0.048, NMAD 0.282, RMSE 0.415, 83 flights; l3 median −0.047, NMAD
0.288, RMSE 0.415, 80 flights, stations RMSE 0.821 m.

- **With SNODAS the LSTM changes nothing.** NMAD identical, RMSE 0.007 m worse (inside the 0.02 m
  seed noise of test RMSE), Kings slightly worse, stations level.
- **Without SNODAS the LSTM closes most of the gap to the SNODAS model on lidar.** NMAD 0.310 →
  0.287 m (f3 0.284), RMSE 0.437 → 0.416 m (f3 0.410), Kings 0.446 → 0.402 m and now better than
  the released model (0.411). The lead over n1 on the test cubes held from epoch 40 (0.428 against
  0.441 m) to the end. The 0.021 m RMSE gain is at the size of seed noise with one seed each; the
  NMAD gain (0.023 m) is larger than any difference seeds alone have produced here.
- The gain is at 1–4 m depth. The underestimate at 4–6 m (−0.49 m) and above did not improve.
- **Stations did not improve without SNODAS** (0.80 m against 0.80 m; released 0.777 m): the
  lidar gain does not carry over to the through-season series.
- Reading (assistant's): consistent with the idea that an additive cell state helps when the model
  must accumulate the season itself and adds nothing when SNODAS already supplies the total. One
  seed; a second seed of n1 and l3 would be needed to state it.

### Repeat seeds of the final configurations (`run_seeds.sh`, log `runs/queue_seeds.log`, started 2026-12-03 15:49)

Decision (user, 2026-12-03): f3 seed 1, then l3 seed 1, then f3 seed 2 (the user pointed out that
f3 itself had never been repeated). Protocol identical to the seed-0 runs; `--seed` is the only
change. Runs `f3_trainval_widest_s1`, `l3_trainval_widest_nosnodas_lstm_s1`,
`f3_trainval_widest_s2`, each with a `_last` copy. Progress plot `chats/seeds_status.png`
(`seeds_status.py`).

**f3 seed 1** (finished 2026-12-04 05:37; best epoch on the test cubes 80). Last epoch, seed 0 /
seed 1: RMSE on the test cubes 0.403 / 0.414 m; test median −0.037 / −0.056 m; NMAD 0.284 / 0.306
m; RMSE 0.410 / 0.422 m; R² 0.928 / 0.923; bias at 4–6 m −0.32 / −0.37 m; flights 85 / 77; Kings
0.382 / 0.416 m (released 0.411). Stations, steps with snow: RMSE 0.699 / 0.688 m, bias −0.081 /
−0.177 m; station-years better than released 37 / 54 of 83; station-year median R² 0.606 / 0.719.

- **Seed-to-seed variation of the final configuration is about 0.02 m in NMAD and 0.012 m in RMSE
  on test lidar** (two seeds), and large at stations (37 against 54 station-years). Seed 0 of f3
  was a favourable draw on lidar and an unfavourable one at stations.
- **This withdraws the statement above that l3's NMAD gain over n1 (0.023 m) exceeds what seeds
  produce.** It is the same size as the difference between two seeds of f3. Whether the LSTM helps
  without SNODAS is open until l3 seed 1 is scored.
- What holds for both seeds: lower error than the released model on lidar (NMAD 5–12% lower, RMSE
  10–13% lower, 77–85 of 96 tile-flights), and the low median.

**All three runs** (queue finished 2026-12-05 10:17). Last-epoch models, 157 test tile-flights;
"flights" = tile-flights (of 96) with lower RMSE than the released model; stations = steps with snow.

| | f3 s0 | f3 s1 | f3 s2 | f3 mean | l3 s0 | l3 s1 | l3 mean | n1 s0 |
|---|---|---|---|---|---|---|---|---|
| RMSE on the test cubes (m) | 0.403 | 0.414 | 0.408 | 0.408 | 0.412 | 0.413 | 0.413 | 0.428 |
| Test median (m) | −0.037 | −0.056 | −0.052 | −0.048 | −0.054 | −0.055 | −0.055 | −0.070 |
| Test NMAD (m) | 0.284 | 0.306 | 0.295 | 0.295 | 0.287 | 0.290 | 0.289 | 0.310 |
| Test RMSE (m) | 0.410 | 0.422 | 0.415 | 0.416 | 0.416 | 0.417 | 0.417 | 0.437 |
| R² | 0.928 | 0.923 | 0.926 | 0.926 | 0.925 | 0.925 | 0.925 | 0.918 |
| Mean bias 4–6 m (m) | −0.32 | −0.37 | −0.41 | −0.37 | −0.49 | −0.45 | −0.47 | −0.48 |
| Flights | 85 | 77 | 77 | 80 | 80 | 86 | 83 | 77 |
| Kings RMSE (m) | 0.382 | 0.416 | 0.404 | 0.401 | 0.402 | 0.393 | 0.398 | 0.446 |
| Station RMSE (m) | 0.699 | 0.688 | 0.705 | 0.697 | 0.804 | 0.737 | 0.771 | 0.801 |
| Station bias (m) | −0.081 | −0.177 | −0.050 | −0.103 | −0.046 | −0.011 | −0.029 | −0.021 |
| Station-years better than released (of 83) | 37 | 54 | 42 | 44 | 32 | 33 | 33 | 33 |

Released: median +0.001, NMAD 0.323, RMSE 0.470, R² 0.905, bias 4–6 m −0.30, Kings 0.411, station
RMSE 0.777 m. Best epochs on the test cubes: f3 86 / 80 / 101, l3 74 / 89. Best-on-test versions
score within 0.003 m of the last-epoch ones.

- **f3 over three seeds:** NMAD 0.284–0.306 m (mean 0.295), RMSE 0.410–0.422 m (mean 0.416),
  77–85 flights. Seed 0, the model in the talk figures so far, is the best of the three on lidar.
  Against the released model the mean is 9% lower in NMAD and 11% lower in RMSE.
- **l3 reproduced.** Its two seeds agree to 0.003 m in NMAD and 0.001 m in RMSE, and both sit at
  the f3 mean on lidar: the SNODAS-free LSTM model is indistinguishable from the SNODAS model on
  test lidar, except in snow deeper than 4 m, where it underestimates by about 0.1 m more.
- **LSTM against GRU without SNODAS:** both l3 seeds are 0.020–0.023 m better than n1 in NMAD and
  0.020 m in RMSE, and n1 lies outside the range of all five f3 and l3 runs. n1 has one seed, so
  the comparison is two against one; a second n1 seed would close it.
- **Stations:** f3 is better than the released model at pooled RMSE in all three seeds (0.69–0.71
  against 0.78 m) but wins only 37–54 of 83 station-years. l3 is level with or slightly better
  than the released model on pooled RMSE (0.74–0.80 m) and wins 32–33 station-years. Station
  scores vary more between seeds than lidar scores do.
- The low median (−0.04 to −0.06 m) and the deep-snow underestimate are present in every seed.
- **Decision proposed (assistant), not yet taken:** quote f3 in the talk as the three-seed mean
  with its range. The figures made so far use seed 0.

**Why seeds differ this much** (assistant's reading, 2026-12-04; not tested). (1) The test set is
effectively small: errors are correlated within a tile and a flight, and Kings and Tuolumne hold
96 of the 157 tile-flights; between f3 seeds Kings moved by 0.034 m and Tuolumne by 0.006 m.
(2) Redundant inputs allow many solutions with the same training loss that differ on unseen
tiles: seed 1 is worse on lidar but better at stations, with a different station bias. (3) Part
is a shift in overall level (median −0.037 to −0.056 m). Mitigations: mean and range over seeds
when comparing designs; tile-by-tile paired comparisons with resampling of tiles; averaging the
predictions of seeds for a delivered product (not counted as a better model, by the user's rule).

## Relative error on snow pixels (2026-12-02)

|predicted − lidar| / lidar, snow pixels (lidar > 0) with predicted depth > 0, 157 test
tile-flights: released median 18.1%; f3 last epoch median 16.1%, NMAD 16.7%. The manuscript reports
20.2% for the released model on its own pixel set. Not computed for n1.

## Figures made for the AGU talk, 2026-11-28 to 2026-12-02 (`chats/agu_figures/`)

Same rules as the earlier table (PNG and PDF, each with its script `make_<name>.py`; no titles,
restrained text, large fonts, default font).

| Figure | Content |
|---|---|
| `performance_fig4_<run>`, `released_vs_new_overlay_<run>` | layout of manuscript Fig. 4; released and new model on shared axes with a per-flight panel |
| `tile_prediction_figure` | one test tile-flight: lidar, prediction, difference map, histogram |
| `permutation_top10`, `permutation_categories`, `permutation_categories_snodas`, `permutation_time_figure` | permutation importance: ten inputs, by category (released against f3; f3 against n1), prediction date against earlier dates |
| `ensemble_size`, `ensemble_size_rmse` | error against number of models averaged |
| `context_matrix_schematic`, `architecture_schematic`, `context_matrix_heatmap` (test, `_val`, `_77`) | the 4 × 4 matrix: what each model sees, architectures, RMSE |
| `context_schematic_natural`, `architecture_schematic_natural`, `context_rmse_barplot_natural`, `context_heatmap_natural` | the 2 × 2 natural-context subset (no engineered context): test RMSE 0.66 m (no context), 0.57 m (spatial only), 0.55 m (temporal only), 0.49 m (both) |
| `context_heatmap_natural_plain` (12-02, `--plain`) | the same 2 × 2 table without colour bar, values written "0.66 m" |
| `memory_snotel_timeseries_natural`, `memory_station_r2_barplot_natural` | stations without and with memory, natural spatial context only |
| `snodas_vs_nosnodas_performance`, `snodas_vs_nosnodas_hist2d` | released, f3 and n1 on the same test pixels |
| `observation_timeline` | images kept per 14-day step against everything observed, for one tile-year |
| `runs_ceiling_figure`, `null_results_dotplot`, `gan_triplet_figure` | test RMSE of every November run in order; null results on a relative axis; lidar, baseline and GAN (October single-date experiments) |
| `inputs_new_models` (12-02) | the inputs of f3 at one step of one test tile, in the style of `chats/inputs.png` (released model's inputs) |
| `lidar_vs_predicted_<run>_<flight>_<tile>` (12-02) | lidar and predicted depth side by side, same style |
| `autocorrelation_<flight>_<tile>_<station>` (12-02) | lidar map, its semivariogram, a station series, its semivariogram |

Choices in the 12-02 figures:

- **Inputs figure.** Tuolumne tile 53, WY2019, step 14 (day of water year 203; the flight step
  with the most valid Sentinel-1 and Sentinel-2 pixels). Default shows only f3's inputs (user: the
  first version showed the union of both models' inputs); `--model nosnodas` and `union` exist.
  Rows (user): Sentinel-2; Sentinel-1; MODIS; gridMET and SNODAS; terrain and other. The three
  validity inputs are model inputs but are not drawn (user). 26 panels, 2–98 percentile stretch,
  1 km inputs drawn with bilinear interpolation as the model receives them. Open: whether any
  Sentinel-2 colour map should be reversed (the SWIR maps were reversed and then restored at the
  user's request); whether the terrain panels stay in row 5.
- **Lidar against predicted.** Same tile, flight of 2019-04-17, `f3_trainval_widest_last`. Two bare
  maps, shared scale 0–9 m, prediction shown for the whole tile and not clipped to the lidar
  extent (user). Lidar covers 44% of the tile; on its snow pixels f3 has median −0.37 m, NMAD
  0.45 m, RMSE 0.89 m, so this is one of f3's weaker flights. A tile-flight with fuller coverage
  (for example Kings tile 119, 2023-03-31) was offered and not taken up. Inference in 192 px
  windows every 64 px with a tapered blend, on the GPU capped at 18% of memory so as not to disturb
  the training run.
- **Autocorrelation.** Kings tile 119, flight of 2019-03-26, station West Woodchuck Meadow (WWC; a
  California snow-survey station, not SNOTEL; record from December 2018 with gaps in 2019).
  Tuolumne tile 53 was not used: its flights cover under half the tile, and its one station under
  lidar has data for 2016–2018 only. Semivariance = 0.5 × mean squared difference of pairs a given
  separation apart, divided by the variance of the data (the division is ours, so that 1 means "no
  more alike than two random values" in both panels). Space: 28 log-spaced lags to 10 km, 16
  directions pooled, variance 1.09 m². Time: all 1,474 valid screened days, lags 1–120 days,
  variance 0.80 m², summers included (so 1 means two random days of the year, and the sensor reads
  0.10–0.15 m in summer). Values: 0.03 at 60 m, 0.17 at 1 km, 0.25 at 2.1 km, 0.40 at 3.75 km,
  0.60 at 6.7 km, 0.77 at 10 km (no sill within 10 km); 0.04 at 7 days, 0.08 at 14, 0.18 at 28,
  0.45 at 56, 0.84 at 120. As root-mean-square differences: 0.26 m at 50 m, 0.61 m at 1 km, 0.25 m
  at 7 days, 0.36 m at 14 days.

## Boosted trees in place of the per-pixel network (2026-12-06)

Question: the two per-pixel cells of the experiment matrix use a small network (`PixelNet`). Much snow machine
learning uses gradient-boosted trees instead. Would XGBoost give different numbers in those cells?

Method (`train_xgb.py`, `tree_model.py`, `run_xgb.sh`): XGBoost 3.4.1, squared error on depth in metres, `hist`,
depth 8, learning rate 0.05, row and column subsampling 0.8, minimum child weight 20, up to 4000 rounds with early
stopping (100 rounds) on the validation cubes. Same inputs as the matching network cell (norm v1; 25 channels for
no context; 35 channels + 108 window statistics for engineered context). Training rows: 300 random labelled pixels
from each labelled step of 12,000 random training crops, 13.5 M rows; 0.6 M validation rows. CPU, 32 threads:
13 min (25 features) and 37 min (143 features). Scored with `compare_released_vs_temporal.py` on the same 157 test
tile-flights. One seed each.

| Cell | Model | Median | NMAD | RMSE | R2 | Bias 4-6 m | Flights of 96 | Kings RMSE |
|---|---|---|---|---|---|---|---|---|
| No context | network `m_snone_tnone` | -0.067 | 0.502 | 0.665 | 0.810 | -0.85 | 10 | 0.672 |
| No context | trees `x_snone_tnone` | -0.049 | 0.480 | 0.613 | 0.838 | -0.76 | 16 | 0.612 |
| Engineered space + time | network `m_seng_teng` | -0.046 | 0.355 | 0.482 | 0.900 | -0.38 | 40 | 0.475 |
| Engineered space + time | trees `x_seng_teng` | -0.069 | 0.323 | 0.460 | 0.909 | -0.42 | 64 | 0.438 |
| | released | +0.001 | 0.323 | 0.470 | 0.905 | -0.30 | | 0.411 |

Median and NMAD on snow pixels (lidar > 0), metres.

- Trees are better than the network in both cells: NMAD by 0.02-0.03 m, RMSE by 0.05 m (no context) and 0.02 m
  (engineered context). The expectation written before the run (similar to the network) was wrong in degree.
- The effect of context is far larger than the effect of the learner: adding engineered context lowers RMSE by
  0.15 m with trees (0.18 m with the network); switching learner lowers it by 0.02-0.05 m. The matrix conclusion
  stands with either learner.
- With engineered context the trees match the released model on NMAD (0.323) and are slightly below it on RMSE
  (0.460 vs 0.470), but with a -0.07 m median and more underestimate above 1 m. They remain behind the
  spatio-temporal networks (f3 three-seed mean: NMAD 0.295, RMSE 0.416).
- Same error pattern as every other model: overestimate below 1 m, underestimate above 2 m, low median.
- Gain shares. No context: MODIS snow cover 50%, then Sentinel-2 NDSI 7%, degree days 6%, elevation 4%.
  Engineered context: SNODAS depth 51%, MODIS snow cover 11%, SNODAS SWE 6%; window statistics are individually
  small (largest 1.6%).

Limits:
- `x_seng_teng` stopped at round 3993 of 4000 with validation RMSE still falling slowly (0.3801 at 3000, 0.3788 at
  the end), so it is not fully converged; more rounds would probably help a little.
- The network cells were trained for 40 epochs with one fixed recipe and were not tuned; neither were the trees.
  The gap between learners is within what tuning either could move, and one seed each.
- Not scored at stations.

## What the work to date says about the best possible model (2026-11-27)

Written before the wider test set, f3, n1 and the LSTM runs; the numbers in items 4 and 6 are on
the 77 tile-flights. The LSTM experiment (above) is one more architecture change that did not move
test error, in line with item 1.

1. **Limited by information, not architecture or size.** In the matrix, what the model was given
   mattered far more than how it was processed. Depth did nothing; width helped once (0.344 →
   0.328 m validation) and then stopped. Residuals are not predictable from terrain or wind
   shelter on held-out tiles.
2. **Few inputs carry the model:** elevation, median snow disappearance date, Sentinel-2 snow
   indices, SNODAS. Eight inputs were dropped at no visible cost.
3. **The gains that worked were general:** uniform normalization, flips and rotations, and enough
   training (0.38 → 0.344 m), then width (→ 0.328 m). Nothing aimed at a specific weakness has
   worked: deep-snow sampling, more training cubes, wind shelter.
4. **A ceiling on the test tiles** at about 0.32–0.35 m NMAD and 0.44–0.46 m RMSE: c2, w1, r2 and
   x1 all land there. Against the released model that is roughly 5% lower NMAD, 9–11% lower RMSE,
   and a lower RMSE on 60–65 of 77 flights.
5. **The low bias in deep snow has not moved**, and it varies between runs as much as between
   designs. The one cause with direct evidence is the flight-timing mismatch of the fixed bins.
6. **Validation and test rank models differently** (validation: w1, r2, x1, c2; test: x1, then c2
   and w1, then r2). Validation is 44 cubes; test is 13 tiles dominated by two basins with deeper
   snow (snow-pixel NMAD about 0.33 m against 0.25–0.26 m on validation). Differences of about
   0.01 m cannot be resolved on either. The logged losses show no train–validation gap except in
   x1, so the disagreement looks like a difference between tile populations, not overfitting.
   The claim against the released model should rest on the per-flight comparison, which has held
   for every recent model.

Assessment (assistant's, 2026-11-27): accuracy tuning on this dataset has reached diminishing
returns. Runs still worth doing support the talk: a SNODAS-free version of the final
configuration (with the per-step weather inputs restored, since the eight inputs were chosen on a
model with SNODAS) and a second seed of the presented model. Suggested final model: w1 (best on
validation, the agreed criterion); x1 is nominally best on test but twice the size and would be a
selection on test; c2 is the smallest with the same test performance. Not yet decided by the user.

A redesign of the dataset around observation dates was discussed on 2026-11-27 and deferred until
after AGU: [`temporal-dataset-observation-steps-proposal.md`](temporal-dataset-observation-steps-proposal.md).

## Why every temporal model reads low (discussion of 2026-12-03, untested)

Asked after the l2 result. Two effects stacked; the first has direct evidence, the second is a reading.

1. **Compression toward the middle, in every model including the released one.** Under squared error a model
   predicts the mean depth consistent with its inputs, so shallow snow is overestimated and deep snow
   underestimated. Test bias by lidar depth (m), released / f3 seed 0: 0.01-0.5 m +0.14 / +0.09; 1-2 m
   -0.01 / -0.06; 2-3 m -0.07 / -0.17; 3-4 m -0.16 / -0.23; 4-6 m -0.30 / -0.32; > 6 m -1.76 / -1.51. The
   released model's zero median is partly cancellation: its larger shallow overestimate offsets its deep
   underestimate.
2. **A downward shift of 0.05-0.10 m at 1-4 m, in the temporal models only.** It is widespread (f3 bias negative at
   11 of 13 sites; released positive at 8), smaller on validation (about -0.03 m, train-only models) than on test
   (-0.05 to -0.08 m; the test tiles hold deeper snow), and grows as reliance on SNODAS falls (released 0, f3
   -0.06 m mean bias, n1 -0.09 m and -0.48 m at 4-6 m). Reading: SNODAS is the one input that states absolute
   depth; models that infer depth from indirect signals fall back toward the training population's typical depth
   on unseen tiles, and that is shallower than Kings and Tuolumne.

Not the explanation: target skew (would push the median residual positive); the memory cell (GRU and LSTM agree);
network size, depth or deep-snow sampling (none moved it). The boosted trees of 2026-12-06 show the same pattern,
so it is not specific to networks either. Not ranked against these: the flight-timing mismatch of fixed 14-day
steps, named earlier in this document as a cause of the deep-snow bias.

Proposed check, not run: score f3 on the training cubes by depth bin (15-20 min GPU). If the 1-4 m shift vanishes
there it is a generalisation effect; if it persists it is structural (e.g. step timing).

## Open (updated 2026-12-06)

Nothing is running. All of the following wait on a decision; none has been approved.

- **Numbers quoted for f3 in the talk.** Proposed: the three-seed mean with its range (NMAD 0.295, 0.284-0.306;
  RMSE 0.416, 0.410-0.422). The talk figures use seed 0 (`f3_trainval_widest_last`), the best of the three on
  lidar.
- **Whether `l3` (LSTM, no SNODAS) replaces `n1` as the SNODAS-free model of the talk.** Both l3 seeds beat the
  single n1 seed by about 0.02 m; a second n1 seed (about 14 h) would close it. Figures still use
  `n1_trainval_widest_nosnodas_last`.
- **Cause of the low bias at 1-4 m** (section above): the training-cube check is not run.
- **Seed noise:** tile-by-tile comparison of the three f3 seeds from saved score files (under a minute), to see
  whether the spread sits in a few Kings flights; resampling tiles for an uncertainty range. Not run.
- **Mechanism of the l3 gain:** permutation importance by time on l3 (about 15 min). Not run.
- **Boosted trees:** whether to show them in the talk; if so, more rounds for `x_seng_teng` (it hit the 4000-round
  limit), station scoring, and tree versions of the other matrix cells are not done.
- **Older proposals, still not approved:** a matched 120-epoch GRU run on the training cubes (`l0_widest_gru`); a
  per-cube paired comparison of GRU and LSTM; more seeds of the lower-right nine matrix cells.
- **Figures:** which Sentinel-2 colour maps (if any) to reverse in the inputs figure; DEM panels in row 5; whether
  to switch the example tile-flight; relative error for n1.
- **Not done:** learning-rate tuning; the Landsat snow-persistence layer; repair of the MODIS gaps; the January
  spikes of the SNODAS-free candidate; rebuilding the dataset with steps centred on flights (after AGU).
