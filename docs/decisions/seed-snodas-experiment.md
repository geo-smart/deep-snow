# Seed and SNODAS experiment: results

Run overnight 2026-11-23 to 2026-11-24. Follows the experiment matrix
([design](experiment-matrix.md), [results](experiment-matrix-results.md)).

## Questions

1. The matrix cell with memory but no SNODAS and no running totals (`m_snateng_tnat`) scored the
   best test RMSE and smallest bias of all 16 cells, on one seed. Is that repeatable?
2. How much do results move between seeds of one configuration?
3. What is SNODAS worth on lidar? (Station scores cannot answer this for models that receive
   SNODAS, because SNODAS assimilates the stations.)
4. Do the running totals help a memory model when SNODAS is absent?

## Design

One model throughout: CNN (`TemporalUNet`) with terrain derivatives, the filter bank and memory
(ConvGRU), 6.6 M parameters. Only the history inputs and the seed change. Training and scoring are
as in the matrix protocol (40 epochs of 3,000 crops, best-validation checkpoint, 77 test
tile-flights, 83 station-years, single released model as baseline).

| Configuration | History inputs | Training flags | Seeds run |
|---|---|---|---|
| Memory only | none | `--spatial nateng --temporal nat` | 0, 1, 2 |
| Totals, no SNODAS | cum_pdd, cum_pr, cum_sf | `--spatial nateng --temporal nateng --drop snodas` | 0, 1 |
| Totals and SNODAS | totals, snodas_sd, snodas_swe | `--spatial nateng --temporal nateng` | 0, 1 |

Seed 0 keeps the plain run name (`m_snateng_tnat`, `m_snateng_tnateng`,
`m_snateng_tnateng_nosnodas`); other seeds have the suffix `_s<seed>`. Queue:
`scripts/temporal/run_overnight_1123.sh`, log `runs/overnight_1123.log`. The seed sets the model
initialization and the training crop sequence.

The queue was stopped by decision on the morning of 2026-11-24, during the third seed of
"totals and SNODAS" (`m_snateng_tnateng_s2`, 6 of 40 epochs, not usable). The third seed of
"totals, no SNODAS" was not started.

## Results

Residual is predicted − lidar, in metres. Median and NMAD are on test snow pixels (lidar depth
≥ 0.01 m, 9.01 M pixels); RMSE is on all compared test pixels. Ensembles average the members'
predictions.

| Configuration | Seed | Val RMSE | Test median | Test NMAD | Test RMSE | Median at 4–6 m | Station R² |
|---|---|---|---|---|---|---|---|
| Memory only | 0 | 0.385 | −0.024 | 0.369 | 0.482 | −0.35 | 0.733 |
| | 1 | 0.377 | −0.088 | 0.389 | 0.526 | −0.51 | 0.642 |
| | 2 | 0.387 | −0.060 | 0.385 | 0.496 | −0.31 | 0.702 |
| | ensemble of 3 | — | −0.057 | 0.365 | 0.480 | −0.40 | — |
| Totals, no SNODAS | 0 | 0.382 | −0.118 | 0.381 | 0.512 | −0.43 | 0.751 |
| | 1 | 0.380 | −0.136 | 0.374 | 0.520 | −0.47 | 0.716 |
| | ensemble of 2 | — | −0.127 | 0.362 | 0.502 | −0.45 | — |
| Totals and SNODAS | 0 | 0.360 | −0.089 | 0.378 | 0.493 | −0.34 | (0.688) |
| | 1 | 0.371 | −0.070 | 0.348 | 0.480 | −0.25 | (0.715) |
| | ensemble of 2 | — | −0.079 | 0.350 | 0.473 | −0.29 | — |
| Released single model | | — | +0.004 | 0.346 | 0.491 | −0.18 | 0.605 |
| Ensemble of all 7 runs | | — | −0.083 | 0.344 | 0.472 | −0.38 | — |

Station R² is the median over 83 station-years. Values in brackets are for models that receive
SNODAS and are not an independent test. Ensemble station scores were not computed.

## Findings

1. **The seed-0 memory-only result was the favourable end of its range.** Three seeds span
   0.482–0.526 m test RMSE and −0.024 to −0.088 m median. A typical run is about 0.50 m and
   −0.06 m.
2. **Seed-to-seed differences on the test tiles are as large as most differences in the matrix.**
   Within one configuration, test RMSE moves by up to 0.044 m, the median by up to 0.064 m, NMAD
   by up to 0.030 m and station R² by up to 0.09. Single-run comparisons on the test tiles cannot
   resolve effects of that size.
3. **Validation is steadier and does not rank seeds the way test does.** Validation RMSE spans
   only 0.010 m across the three memory-only seeds, and the seed that is best on validation
   (seed 1, 0.377 m) is worst on test (0.526 m). The seed differences on test therefore reflect
   which tiles are in the test set more than model quality. Tuning should be judged on
   validation.
4. **SNODAS gives a small, consistent gain on validation and an unclear one on test.** Both
   SNODAS seeds (0.360, 0.371 m) are better on validation than all five runs without it
   (0.377–0.387 m), a gain of about 0.015 m. On test the SNODAS runs average 0.487 m against
   0.501 m for memory only, within seed noise.
5. **Running totals without SNODAS do not help.** Validation RMSE is the same as memory only
   (0.380–0.382 m); on test both seeds have a lower median (−0.12, −0.14 m) than any memory-only
   seed. Two seeds; the difference in median is suggestive, not established.
6. **Ensembling reduces spread and leaves bias unchanged.** Ensembles gain about 0.02 m RMSE and
   0.01–0.02 m NMAD over the average of their members. The median is the average of the members'.
   The seven-run ensemble reaches the released model's NMAD (0.344 vs 0.346 m) and a lower RMSE
   (0.472 vs 0.491 m).
7. **All seven runs are biased low on test snow pixels**, from −0.02 to −0.14 m. Mean bias on
   validation is small (−0.03 to 0.00 m). The low test median is systematic, not a seed effect.
8. **Without SNODAS the models still beat the released model at stations**: median R² 0.64–0.75
   in five runs against 0.605. For these models the stations are an independent test.

## Related observations from the same runs (2026-11-24)

- **Under-training.** In every run the training loss at epoch 40 is still above the validation
  loss and still falling (for example memory only, seed 0: train 1.16 × 10⁻³, validation
  1.05 × 10⁻³). No run shows overfitting. The released model trained for a few hundred epochs.
- **No augmentation.** Our loader applies no flips or rotations; the released model's does.
- **Bias and image timing.** Flights are assigned to fixed 14-day bins from October 1, so a flight
  can be up to a week from the bin centre and from the selected Sentinel images. For the
  three-seed memory-only ensemble, the per-flight snow-pixel median is −0.051 m when the
  Sentinel-2 image is more than 4 days before the flight (25 tile-flights), −0.085 m within
  4 days (35) and −0.190 m when more than 4 days after (12); rank correlation −0.42. The dataset
  will not be rebuilt before AGU; this is a known limit.
- **Loss.** The released model was also trained with squared error on depth, so the loss does not
  explain its lack of bias.
- **Permutation importance** of the memory-only model (seed 0), validation tiles, rise in RMSE
  from 0.386 m when a group is shuffled between samples: Sentinel-2 +0.605, all per-step weather
  +0.310, elevation +0.224, snowfall +0.188, terrain derivatives +0.082, MODIS snow cover +0.079,
  forest cover +0.069, precipitation +0.052, Sentinel-1 snow-on +0.033, PRISM +0.009, mean
  temperature +0.008, Sentinel-1 snow-off +0.003, degree-days and shortwave 0.000. Day of water
  year cannot be tested this way (identical in every cube). Script:
  `scripts/temporal/permutation_importance.py`.

## Corrections and later results

- The released model receives SNODAS depth as an input (found 2026-11-24 in its training code), so
  its station score of 0.605 is not independent of SNODAS either.
- Candidate models built on these findings, and their results: [`candidate-models-1124.md`](candidate-models-1124.md).
- The decision below that memory only is the base configuration was superseded on 2026-11-25: the
  SNODAS candidate became the starting model ([`model-development-1125-1126.md`](model-development-1125-1126.md)).

## Decisions

- **Memory only is the base configuration** for further work: within noise of the SNODAS version
  on test lidar, independently checked at stations, and free of the SNODAS dependence. The
  validation gain from SNODAS (about 0.015 m) is noted and may be revisited for the final model.
- **Running totals are left out.**
- **Further seeds were stopped.** Next work is on the training setup (length, augmentation,
  hyperparameters, normalization, input selection), judged on validation.
- **Not pursued**, because the user has tested them before on the single-date model without
  gains: day of water year as an added feature, and alternative loss functions.
