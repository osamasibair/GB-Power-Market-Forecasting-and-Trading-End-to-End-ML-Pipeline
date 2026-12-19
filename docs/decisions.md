# Decisions: the defaults-only model comparison (plan F)

Every model in the comparison is the published model at its published defaults, with no tuning, treated the same way,
so the comparison is about the models alone. Approved 30 Nov 2026.

## The rules for every model

- **Published version and defaults.** LightGBM's library defaults (100 trees, learning rate 0.1, 31 leaves); ridge
  regression's scikit-learn default penalty (1.0); the official PatchTST code (yuqinie98/PatchTST, commit 204c21e) and
  Google's official TiDE code (google-research, commit 215d34f), both at their published ETTm1 settings, ETTm1 being
  the published dataset closest to this one; Chronos-2's library fine-tuning defaults (chronos-forecasting 2.3.2: full
  fine-tuning, 1000 steps, learning rate 1e-6, batches of 256 series, the model's own context length); the zero shot
  Chronos-2 at its own default context length. Nothing is searched for any model.
- **The same inputs.** Every model gets the same weather and calendar inputs and nothing else. The weather is GB-wide
  (src/gb_weather.py): temperature, heating degree-days, sunshine, wind speed, humidity, cloud cover and the 24 and 72
  hour average temperatures, all from Open-Meteo's default model (best match) in training, rescoring and live. TiDE's
  US holiday features are off (its library default; its ETTm1 script turns them on). TiDE's built-in date features
  stay: they are part of the model and carry the same calendar information. Zero shot Chronos-2 is in the comparison once, with these same inputs.
- **The same middle forecast.** Every model's middle forecast is its median (50% quantile), trained with the pinball
  loss, LightGBM included (its 50% quantile model, in the comparison and in production).
- **The same training days.** Every model that learns from the data trains on targets from 24 January 2023 (the first
  day every model has its published history, TiDE's 720 half hours being the longest) to the day before the year it
  forecasts. A check stops a run if the data can't give that.
- **Training length as published.** LightGBM and Chronos-2 train for their default lengths. PatchTST (up to 100 epochs,
  early stopping after 20 without improvement) and TiDE (up to 100, after more than 40) stop early as published, on
  the last 25% of their training days (the official ETTm1 split's share), then train again on all the training days
  for the epochs that run chose, so they learn from the same days as the others. No model chooses anything on a year
  it's scored on.
- **Three seeds** (42, 1 and 2) for every model that trains, its forecasts averaged, and each seed's forecasts saved
  and scored as well as the average (`src/seed_scores.py`). LightGBM and ridge are given each seed as their random
  seed, which changes nothing at their defaults, so their three seeds give the same forecasts. Zero-shot Chronos-2
  isn't trained and has no seed setting, so it runs once.
- **The same calibration and scoring.** Every model's 10%, 50% and 90% forecasts are sorted, then its 80% range is
  calibrated on the calibration year (September 2024 to August 2025) by the same conformal adjustment, never past the
  median. Ridge forecasts one value, so its range comes from its calibration-year errors. Every model is scored on the
  same 363 test days (September 2025 to August 2026).
- **The same weather twice.** Every model is scored with the archived weather forecasts it trained on, and again,
  without retraining, with the weather as known at each 08:00 cutoff (Open-Meteo's Previous Runs API, the shortest
  lead whose run was readable by then, assuming runs are readable 6 hours after they start). The second is the
  headline result.
- **Blends** are every weighted average of every model in steps of 5%, the one with the lowest calibration-year MAPE
  kept, its range calibrated like every model's, chosen again for each weather.

## How the defaults are run

- **PatchTST**: the official training loop (Adam, the one-cycle learning rate stepped every batch with pct_start 0.4,
  windows every half hour, the last incomplete batch dropped, no clipping, the demand scaled by the training data's
  mean and spread). The one adaptation: three values per half hour (10/50/90%) with the pinball loss, and a fixed input
  path for the weather and calendar, as the official model reads only past demand.
- **TiDE**: the official training loop (every window once an epoch in a random order, two batches per window as
  num_ts // batch_size + 1 gives for one series, a batch of min(512, 1) = 1 series, Adam with values clipped at 1000,
  cosine decay over 30 times the training rows; the demand standardised, the numerical covariates as they are). The one
  adaptation: three values per step with the pinball loss. Once the learning rate has decayed to exactly zero no later
  epoch can change the model, so training stops there with the same result. The official code pins TensorFlow 2.10.1,
  run in a Python 3.10 environment; if that can't run, the oldest newer TensorFlow the code runs on unchanged.

## Significance and benchmarks

- Diebold-Mariano on each model's daily mean absolute error and daily pinball loss, with a Newey-West variance (7 days
  of lags) and the Harvey-Leybourne-Newbold correction; pairs fixed in advance (every model against production
  LightGBM, and the best against the second best), Holm-corrected.
- A 95% stationary block bootstrap interval (blocks of 7 days on average, 10,000 resamples) for each model's MAPE minus
  LightGBM's, and the model confidence set at 10% (arch's MCS).
- NESO's own day-ahead forecast, on the same half hours and the same actual demand. NESO publishes at about 08:45, 45
  minutes after this project's cutoff.

## Shown outside the comparison

Every model in the project, in the comparison or not, trains on the same data (the GB-wide weather), on the same
training days, with three seeds, both weathers and the same calibration.

- **The tuning experiments** (experiments/tuning/): LightGBM and this project's own PatchTST (the official PatchTST
  with its flatten head replaced by a cross attention head), each searched with 40 Optuna trials, starting from their
  defaults (the official model's published settings, for the own PatchTST). Reported in their own README
  section, not in the comparison or the headlines. The earlier version, on London weather, is at the git tag
  `own-patchtst-and-tuning` (commit ca8e3df).
- **The own PatchTST** (src/own_patchtst.py) is the official PatchTST, its code, published settings and training,
  with one part changed: its flatten head is replaced by a cross attention head. Everything else is the official
  model's, so the two differ by the head alone. The version written from the paper with its own encoder, size and
  training, used until 18 Dec 2026, is in the git history (commit 2397fab).
- **The Inside the Transformer page** walks through the own PatchTST in its tuned version, labelled as such: its cross attention head, fixed by design, shows where each of tomorrow's
  half hours looks, which the official model can't, and its other settings are chosen by the tuning experiment. The head was first kept after it scored best on the test year, in the earlier setup; it is now
  fixed for what it shows, not chosen by any score. The comparison, the blends and the live system use the official
  PatchTST.
- **Both tuning experiments choose the same way:** settings are scored on four periods, the quarters of the year
  before the calibration year (September 2023 to August 2024, forecast_windows.tuning_folds). For each, the trial is
  trained exactly as the chosen settings are trained afterwards, on the training days before it, and scored by the
  mean pinball loss (MW) of its 10%, 50% and 90% forecasts; its score is the average over the four (rolling origin),
  so a setting has to hold across seasons. Early stopping uses the last quarter of each period's training days. Both
  run the same way: every trial scored on all four periods (none stopped early), 40 finished trials, one process,
  sampler seed 42. The PatchTST tuning was first run on 18 Dec 2026 stopping poor trials early and on two GPUs; it was
  run again this way to match LightGBM's, and the first run is kept on record. The
  calibration year only calibrates the ranges and the test year is never used to choose anything.

## Ablations (after the comparison, fixed in advance)

Once the comparison is scored, the best single model (lowest test-year MAPE with the weather as known at 08:00, among
the comparison's models; not a blend) is run again with one part taken away at a time, to show what each part
contributes. LightGBM gets the same ablations too, so each finding is checked
on a second, very different kind of model: one that holds for both is much stronger, and one that differs is a finding
in itself. If LightGBM is the best model, the second is the next best only if it is PatchTST, and then
only the first four ablations. The list is fixed here, before any result is seen, so none is added or dropped for how
it turns out. Ablations explain the model; nothing in the comparison or the headline results changes because of them.

| Ablation | What it shows |
|---|---|
| No weather at all (calendar inputs only) | How much the weather matters overall |
| London's weather only, instead of GB-wide (London is one of the 11 regions, so no new data) | What GB-wide weather adds |
| Without the temperature group (temperature, heating degree-days, 24 and 72 hour averages) | The value of temperature |
| Less training data: only the year before each forecast year, instead of everything since January 2023 | Whether more history helps |
| Without sunshine and cloud cover | The value of the solar-related weather |
| Without wind and humidity | The value of the extra weather inputs |
| Without the 24 and 72 hour average temperatures | The value of recent temperature |
| Without the holiday and Christmas flags | The value of the calendar flags |

Plus, at no cost (no retraining), its raw 80% range against the calibrated one, to show what the conformal calibration
does for coverage. And the model's own parts, by which model is best: RevIN off for PatchTST; zero shot against
fine-tuned for Chronos-2 (already in the comparison); for LightGBM, without its demand lag features; for TiDE, without
its own date features.

Each ablation is treated exactly as the full model it ablates: the same training days (but for the less training data
one), three seeds averaged, the same calibration, scored with both weathers; only the part taken away changes. If the
best model is LightGBM or PatchTST, all of them run. If
it's Chronos-2 or TiDE, only the first four in the table run (no weather,
London only, no temperature group, less training data), in that order.

## Not in this comparison

Tuning, a second validation year, chosen lookbacks and more than one test year.
