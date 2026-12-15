# Decisions: spatio-temporal model (first version)

Decisions made on 2026-11-22 while writing the loader and first model for the `temporal_v0`
cubes. Dataset decisions are in [`temporal-dataset.md`](temporal-dataset.md); implementation
details are in [`docs/implementation/temporal-model.md`](../implementation/temporal-model.md).
As with the dataset, choices favour what is fast and robust before AGU (early December 2026).

## 1. Daily coarse data is reduced to per-bin features in the loader

**Decision.** Each 14-day bin gets a mean temperature, positive degree-days, precipitation and
snowfall sums, their water-year-to-date totals, and mean shortwave, SNODAS and MODIS values.
Features for step k use days up to the end of bin k.

**Why.**
- Sums and running totals are the quantities that drive accumulation and melt.
- Computing them at load time means they can be changed without rebuilding the cubes.

**Cost.** Timing within a bin is lost, and a flight early in its bin sees up to 13 days of
later weather. Snowfall uses a single 1 °C threshold.

## 2. Fixed normalization constants; baseline ranges for shared channels

**Decision.** All constants are fixed. Channels shared with the single-date baseline
(Sentinel-1, terrain, depth) keep its 0.1–99.9 percentile min-max ranges. New inputs are divided
by roughly the 99th percentile of the training split, with a square root for precipitation,
snowfall and PRISM, and are not clipped above.

**Why.**
- Fixed constants make inference behave like training.
- The 99.9th percentile is set by a handful of extreme cells and squeezes typical values into a
  small part of the range (two-week precipitation: median 14 mm, 99th percentile 380 mm, 99.9th
  618 mm).
- Keeping the baseline's ranges for shared channels keeps the two models comparable.

**Not done.** A per-feature scheme (standardizing symmetric variables, transforming all skewed
ones) would be cleaner; it is described in the implementation document. It was judged low
priority because the first convolution and normalization layers absorb scale and offset.

## 3. Correct the Sentinel-2 processing-baseline offset

**Decision.** The loader subtracts 1000 from Sentinel-2 values where the processing baseline is
≥ 4.0. This closes the open question in dataset decision 10 for the temporal model.

**Why.** It is physically correct, and uncorrected values make 2022–2023 scenes look brighter
than earlier ones.

**Consequence.** The temporal model and the baseline see different Sentinel-2 values for
2022–2023. The baseline and the inference pipeline remain uncorrected.

## 4. Linear target for the first run

**Decision.** Depth divided by 12 m with a masked mean squared error, as in the baseline.

**Why.** The loss is then in the baseline's units.

**Open.** A square-root target is the normalization change most likely to affect results,
because it changes how the loss weights shallow against deep snow. To be tested after the
no-temporal ablation.

## 5. Architecture: shared U-Net with forward convolutional GRUs

**Decision.** A four-level U-Net applied to every step with shared weights, and a convolutional
GRU at each of the three coarser levels. No temporal state at full resolution.

**Why.**
- Forward-only recurrence is causal by construction (dataset decision 4).
- The spatial part is close to the single-date model, so removing the GRUs (`--no-temporal`)
  gives a clean measure of what temporal state adds.
- Leaving out the full-resolution GRU keeps a batch of 8 sequences within 13 GB of GPU memory.

**Cost.** Fine detail at a step comes only from that step's inputs. Predictions at steps
without a flight are unconstrained, and there is no physical constraint between steps.

## 6. Snow disappearance date from MODIS, water years 2001–2015

**Decision.** Derive the median snow disappearance date from daily MOD10A1 for water years
2001–2015, after the first training run.

**Why.** The code path exists, and all of those years precede the first lidar flight, so no
label year enters the climatology.

**Open.** The definition. The first proposal (last day with NDSI snow cover ≥ 10) is sensitive
to late storms on bare ground; the intended replacement is the end of the longest continuous
snow-covered period, with the threshold checked against Mirza et al. (2025). Raw daily values
are downloaded so the definition can be chosen afterwards.

## 7. ConvLSTM as an alternative memory cell (2026-12-01)

Added as an option (`--memory lstm`) to test whether an additive, unbounded cell state carries the
season better than the GRU's bounded blend. The GRU stays the default and is the cell of the final
models. On the training cubes alone the LSTM was 0.010 m better on validation RMSE and no better on
test. In the final protocol it made no difference with SNODAS and improved the SNODAS-free model on test lidar (NMAD 0.310 → 0.287 m, one seed). Results:
[`model-development-1125-1126.md`](model-development-1125-1126.md), "ConvLSTM in place of ConvGRU".

