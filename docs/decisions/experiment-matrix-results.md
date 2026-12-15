# Experiment matrix: results and what we decided from them

Recorded 2026-11-23. Design: [`experiment-matrix.md`](experiment-matrix.md). Protocol:
[`../implementation/experiment-matrix.md`](../implementation/experiment-matrix.md). Run folders:
`<data root>/temporal_v0/runs/m_s<spatial>_t<temporal>/` (`train.log`, `eval_lidar.log`,
`eval_stations.log`, `residuals.npz`). Per-cell figures: `chats/experiment_matrix/<run>/`.

The queue ran from 2026-11-22 13:46 to 2026-11-23 19:45 (about 30 hours). All 16 cells finished.
Every number below is from one training run per cell (seed 0).

## How the models were scored

- **Lidar, test tiles**: 77 tile-flights shared with the released model, 11.9 M pixels, of which
  9.01 M have snow (lidar depth ≥ 0.01 m). Residual = predicted − lidar.
- **Primary metrics**: median (systematic error) and NMAD (random error) of the residuals on snow
  pixels. RMSE, MAE and R² are secondary. R² is 1 − SSE/SST about the 1:1 line.
- **Baseline**: the recommended single released model
  (`deep_snow.resources.get_default_single_model_path()`, the default of the GitHub prediction
  workflows), no bias correction. Changed from the five-model ensemble on 2026-11-23.
- **Stations**: 21 SNOTEL/CCSS stations, 83 station-years, all 14-day steps. See the caveat below
  before reading the station table.

## Results

Rows are spatial context, columns temporal context. Levels: none / engineered / natural
(learned) / both.

**Median of residuals on snow pixels, m** (released single model: +0.004)

| Spatial ↓ / Temporal → | None | Engineered | Natural | Both |
|---|---|---|---|---|
| **None** | −0.116 | −0.079 | −0.109 | −0.078 |
| **Engineered** | −0.066 | −0.058 | −0.110 | −0.061 |
| **Natural** | −0.150 | −0.062 | −0.103 | −0.064 |
| **Both** | −0.049 | −0.107 | −0.024 | −0.089 |

**NMAD of residuals on snow pixels, m** (released single model: 0.346)

| Spatial ↓ / Temporal → | None | Engineered | Natural | Both |
|---|---|---|---|---|
| **None** | 0.542 | 0.434 | 0.450 | 0.407 |
| **Engineered** | 0.491 | 0.382 | 0.405 | 0.374 |
| **Natural** | 0.446 | 0.386 | 0.384 | 0.381 |
| **Both** | 0.399 | 0.364 | 0.369 | 0.378 |

**Test RMSE on all compared pixels, m** (released single model: 0.491; five-model ensemble: 0.466)

| Spatial ↓ / Temporal → | None | Engineered | Natural | Both |
|---|---|---|---|---|
| **None** | 0.691 | 0.582 | 0.580 | 0.534 |
| **Engineered** | 0.638 | 0.506 | 0.532 | 0.487 |
| **Natural** | 0.602 | 0.523 | 0.514 | 0.496 |
| **Both** | 0.540 | 0.500 | 0.482 | 0.493 |

**Median residual where lidar depth is 4–6 m, m** (released single model: −0.18)

| Spatial ↓ / Temporal → | None | Engineered | Natural | Both |
|---|---|---|---|---|
| **None** | −0.72 | −0.47 | −0.58 | −0.44 |
| **Engineered** | −0.42 | −0.31 | −0.52 | −0.31 |
| **Natural** | −0.59 | −0.21 | −0.50 | −0.32 |
| **Both** | −0.31 | −0.40 | −0.35 | −0.34 |

**Best validation RMSE during training, m**

| Spatial ↓ / Temporal → | None | Engineered | Natural | Both |
|---|---|---|---|---|
| **None** | 0.516 | 0.456 | 0.417 | 0.405 |
| **Engineered** | 0.453 | 0.382 | 0.376 | 0.361 |
| **Natural** | 0.452 | 0.396 | 0.400 | 0.376 |
| **Both** | 0.405 | 0.368 | 0.385 | 0.360 |

**Station median R² over 83 station-years** (released single model: 0.605; SNODAS: 0.886)

| Spatial ↓ / Temporal → | None | Engineered | Natural | Both |
|---|---|---|---|---|
| **None** | −0.801 | 0.803 | 0.563 | 0.663 |
| **Engineered** | 0.009 | 0.834 | 0.722 | 0.793 |
| **Natural** | −0.163 | 0.747 | 0.559 | 0.576 |
| **Both** | 0.448 | 0.789 | 0.733 | 0.688 |

**Reference runs** (CNN with terrain derivatives, no filter bank; not matrix cells)

| Run | History | Val RMSE | Test RMSE | Median | NMAD | Median at 4–6 m | Station R² |
|---|---|---|---|---|---|---|---|
| `run01` | memory, totals, SNODAS | 0.371 | 0.471 | −0.076 | 0.343 | −0.25 | 0.696 |
| `run02_notemporal` | totals, SNODAS | 0.369 | 0.504 | −0.116 | 0.370 | −0.44 | 0.775 |
| `g1_cnn_tnone_nosnodas` | none | 0.423 | 0.555 | −0.101 | 0.403 | −0.41 | 0.217 |

## What the results support

1. **Information matters more than architecture.** Going from no context to context on both axes
   lowers NMAD from 0.54 m to 0.36–0.38 m. Within a level of information, the choice between
   engineered and learned context moves NMAD by 0.02–0.05 m.
2. **Engineered and learned context are roughly interchangeable at flight dates**, on both axes,
   and they stack: the cells with context on both axes sit on a plateau of 0.36–0.38 m NMAD and
   0.48–0.51 m RMSE.
3. **Random error has nearly reached the released model** (0.346 m). `run01` matches it (0.343 m).
4. **Every model is biased low**, by 0.02–0.15 m on snow pixels, where the released model is
   unbiased. Deep snow is underpredicted in every cell (−0.2 to −0.7 m at 4–6 m).
5. **The bias pattern across cells is not explained by the design.** Validation bias swings by
   about ±0.02 m between epochs, and the bottom row reads −0.049, −0.107, −0.024, −0.089. Bias
   differences between cells below about 0.04 m should not be read, and larger ones need repeat
   seeds.
6. **A model without SNODAS or running totals can match the ones that have them at flight
   dates.** `m_snateng_tnat` (CNN, terrain derivatives, filter bank, memory only) scored the best
   test RMSE (0.482 m) and the smallest bias (−0.024 m) of any cell. It still receives per-step
   weather, which the memory can accumulate. One seed; the other two memory-only cells with
   spatial context scored 0.514 m and 0.532 m.

## Caveat on the station scores (raised by the user, 2026-11-23)

SNODAS assimilates SNOTEL, so at a station SNODAS is close to the station record itself. A model
that receives SNODAS can score well at stations by relying on it, whether or not it is right at
other pixels. Consequences:

- The station table **cannot rank models that receive SNODAS**, against each other or against
  models that do not. The earlier readings "engineered history gives the best behaviour between
  flights" and "learned memory lowers station scores" are withdrawn as statements about model
  quality.
- Stations are an **independent test only for models without SNODAS** (the "None" and "Natural"
  temporal columns, and the released model). Among those, memory-only cells score a median R² of
  0.56–0.73 against 0.605 for the released model; cells without history score far lower.
- For a model with SNODAS we have **no independent evaluation between flights**.
- Lidar is the only fair test of what SNODAS adds, and at flight dates it adds little.

## Caveat on the released-model baseline (raised by the user, 2026-11-23)

For the released model, the validation data was folded into the training set and training was
stopped on test-set performance (hence `mintestloss` in its filename). Consequences:

- Its scores on the test tiles are **not held-out scores** and are optimistic by an unknown
  amount. Its near-zero bias may partly reflect that selection.
- It trained on **more data** than our models, which never see the 44 validation cubes.
- Our models' scores are clean held-out scores. The comparison therefore understates our models
  relative to the released one, and this asymmetry must be stated wherever the comparison is shown.
- We do not select anything on the test set to compensate. Proposed (not yet agreed): train the
  final model on train plus validation for the fixed 40-epoch schedule and take the last epoch,
  after all design choices have been made on validation.

## Other limits

- One seed per cell. Crops come from the same distribution but not the same sequence in each cell.
- Model sizes differ (per-pixel 0.08–0.25 M parameters, CNN 2.0 M, CNN with memory 6.6 M).
- Flight timing within the 14-day step is not handled in any cell.
- The filter bank's value is unclear: it helped the CNN without history (0.555 → 0.540 m RMSE)
  but `run01` without it has a lower NMAD than the matching cell with it (0.343 vs 0.378 m).

## Decisions taken on 2026-11-23

- **Stop the architecture search.** Build towards a best model from the lessons above.
- **No separate nine-run seed experiment.** Seeds are folded into the build: repeat seeds of the
  candidate configurations give the noise level and double as ensemble members.
- **First question: can the final model do without SNODAS?** Reasons: the lidar result above, the
  lack of an independent between-flight test for SNODAS models, and reviewer scepticism of
  anchoring a product to SNODAS.
- **Bias is to be attacked directly**, by aligning inputs in time to the flight date and by a
  loss that weights deep snow, each judged against a base configuration with known seed noise.
  Both need new code and were left for review before training.

## Follow-up queue launched 2026-11-23 22:15

Results: [`seed-snodas-experiment.md`](seed-snodas-experiment.md). The queue was stopped during
run 6; runs 1–5 completed.

`scripts/temporal/run_overnight_1123.sh`, log `runs/overnight_1123.log`. Same model throughout
(CNN, terrain derivatives, filter bank, memory); only the history inputs and the seed change.
Seed 0 keeps the plain run name; other seeds get the suffix `_s<seed>`. Each run is scored on
lidar and stations when it finishes.

| Order | Run | History inputs | Seed | Question |
|---|---|---|---|---|
| 1 | `m_snateng_tnat_s1` | none (memory only) | 1 | Is 0.482 m / −0.024 m repeatable? |
| 2 | `m_snateng_tnateng_nosnodas` | running totals, no SNODAS | 0 | Do totals help memory without SNODAS? |
| 3 | `m_snateng_tnateng_s1` | running totals and SNODAS | 1 | Noise level of the SNODAS version |
| 4 | `m_snateng_tnateng_nosnodas_s1` | running totals, no SNODAS | 1 | Second seed of the new configuration |
| 5 | `m_snateng_tnat_s2` | none (memory only) | 2 | Third seed |
| 6 | `m_snateng_tnateng_s2` | running totals and SNODAS | 2 | Third seed |
| 7 | `m_snateng_tnateng_nosnodas_s2` | running totals, no SNODAS | 2 | Third seed |

Each run takes about 2.4 hours plus 4 minutes of scoring; the first four should finish by about
08:15 on 2026-11-24, all seven by about 15:30.

## Later check: boosted trees in two cells (2026-12-06)

XGBoost was fitted in place of the per-pixel network in the no-context cell and the engineered-space-and-time
cell. Test RMSE 0.613 m (network 0.665) and 0.460 m (network 0.482): trees are somewhat better in both, and the
effect of context is three to seven times the effect of the learner. Details in
`model-development-1125-1126.md`, "Boosted trees in place of the per-pixel network".
