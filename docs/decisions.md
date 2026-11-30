# Decision log

**Status: approved on 29 November 2026,** before any more test-year scores came in. Every later decision gets its own
dated entry below the last one; earlier entries are never edited.

---

## 29 November 2026: the question, the rules and the design

### The question

With equal tuning, ex-ante weather (the forecast available at the 08:00 cutoff) and GB national demand, do fine-tuned
time-series foundation models beat gradient boosting and deep models trained from scratch? Does fine-tuning help? Does
tuning change the conclusions?

1. **Tuned models against each other:** accuracy, interval coverage and width, Diebold–Mariano tests and the model
   confidence set.
2. **Chronos-2 and TimesFM, each three ways:** zero-shot, default fine-tuning and tuned fine-tuning. Accuracy, and
   coverage before and after calibration.
3. **Default against tuned,** for every model with settings to choose, judged by the measure below.

**Models.**
- Gradient boosting: LightGBM and XGBoost.
- Transformers trained from scratch: PatchTST and TFT.
- MLP-based models trained from scratch: N-HiTS and TiDE.
- Foundation models: Chronos-2 and TimesFM.
- References: the same-time-last-week baseline, ridge (with a default version if its penalty is tuned), Tao Hong's
  vanilla regression benchmark, and NESO's own day-ahead forecast.

Chronos-Bolt and demand-only Chronos-2 are dropped from the paper, the plan and the dashboard.

### The part 3 measure (fixed now, before any default-vs-tuned result exists)

Over every model that has both a default and a tuned version, scored on the test year by the MW pinball loss:
- **Kendall's τ** between the models' ranking with default settings and their ranking with tuned settings.
- **Significant flips:** the number of model pairs whose order differs between the two rankings and whose difference is
  significant (Diebold–Mariano, 5%, Harvey–Leybourne–Newbold correction) in both.

Tuning **changes the conclusions** if there is at least one significant flip. Otherwise it doesn't, and τ says how much
the order moved within the noise.

### The rules, the same for every model

The only thing that changes between models is the model. No model gets anything another doesn't.

1. **Inputs:** the same for every model, with no selection: demand up to 08:00 the day before, plus the weather and
   calendar for the 16-hour gap and the forecast day (`forecast_windows.known_inputs`).
2. **Training days:** the same for every model that learns, from 20 April 2022 to the day before each forecast year.
3. **Lookback:** chosen from the same options for every model (7, 14, 21, 28 and 42 days), by a controlled comparison
   with five seeds.
4. **Score:** the pinball loss in MW over the 10%, 50% and 90% forecasts, averaged over the two validation years
   (September 2023 to August 2024, and September 2024 to August 2025). The test year (from 1 September 2025) is used only
   by the final models.
5. **Search:** 60 trials for every model with settings to choose, 4 at a time, with no pruning. The first trial is the
   model's defaults.
6. **The 9 steps:**
   1. lookback, with the defaults;
   2. the 60-trial search;
   3. the best 3 rechecked with 5 seeds;
   4. lookback rechecked with the tuned settings;
   5. the final model trained with 5 seeds, to the calibration year and to the test year;
   6. the seeds averaged;
   7. the 80% range calibrated on the calibration year, never past the median;
   8. applied to the test year;
   9. saved.
7. **Seeds:** five for everything with randomness. Settings with no randomness train once, since five seeds would give
   five identical results.
8. **Published form:** each model is used as published (official code or a well-known library), and only its published
   settings are searched. The search list is shown before it runs.
9. **Shared adaptations,** applied to every model in its own form:
   - 10/50/90% forecasts with the pinball loss;
   - a fixed input path where a model can't take inputs natively, never searched;
   - training length as a tuned setting (trees, epochs or fine-tuning steps), with no early stopping on any scored year;
   - one sorting step for every model's three forecasts (`forecast_windows.sort_quantiles`).
10. **Default version:** for every model with settings to choose, its published defaults, its step 1 lookback, and
    steps 5–9, saved as `<model>_default`.
11. **Raw coverage:** the test year's coverage before calibration is reported for every model.
12. **Widening rule.** A best setting in the outer 10% of its range, or at the end of a list, is widened, and that
    model's search is rerun:
    - a list gets one more step in its own spacing;
    - a range of numbers goes to the next round number on the 1-2-5 scale, or to the setting's natural limit;
    - the amount is set from the range alone, before the rerun;
    - every widening is listed below.
13. **Settings that can't run** are skipped before training and don't count toward the 60, so every model gets 60
    trained trials. These are settings the model's own code can't build, or that don't fit in the memory a worker has.
    The number skipped is reported. A lookback the settings can't run at is left out of steps 1 and 4 and reported.
14. **Fixed design:** apart from bugs, the design is frozen once this entry is approved.

### What "default" means for each model

The defaults are those published by whoever maintains the code, checked against the source when each model is built.

| Model | Default | Source |
|---|---|---|
| LightGBM | 100 trees, learning rate 0.1, 31 leaves, min child samples 20, subsample 1, colsample 1, L2 0 | LightGBM 4.7.0 `LGBMRegressor`, checked by a test |
| XGBoost | 100 trees, learning rate 0.3, depth 6, min child weight 1, subsample 1, colsample 1, L2 1 | XGBoost 3.4.1 `XGBRegressor`, checked by a test |
| PatchTST | 3 layers, 16 heads, d_model 128, d_ff 256, dropout 0.2, patch 16, stride 8, lr 1e-4, batch 128, 100 epochs, pct_start 0.4 | The authors' ETTm1 script (`scripts/PatchTST/ettm1.sh`, commit 204c21e) |
| N-HiTS, TiDE, TFT | NeuralForecast's defaults | To be checked against the installed version when built |
| Chronos-2 fine-tuning | `fit()` defaults: full fine-tuning, lr 1e-6, 1,000 steps, batch 256 | `chronos-forecasting`, to be checked when built |
| TimesFM | The official example's settings, with XReg covariates | To be checked when built |

**Why ETTm1 for PatchTST.** The authors published settings for each dataset, not one default. ETTm1 is the published
dataset closest to this one:
- about 70,000 points per series, against about 78,000 here (electricity: about 26,000);
- 7 series (electricity: 321; here: 1);
- a 15-minute time step (electricity: hourly; here: 30 minutes);
- it contains load series.

The official code treats every series separately, so a batch holds batch size × series: 128 × 7 ≈ 900 for ETTm1, but
32 × 321 ≈ 10,000 for electricity. Electricity's batch of 32 only makes sense with 321 series. The argparse defaults in
`run_longExp.py` (d_model 512, d_ff 2048) come from the older codebase the repository was built on, not from PatchTST.

LightGBM and XGBoost earlier started from 500 trees and a learning rate of 0.05, copied from the project's first LightGBM,
not from the libraries. That is corrected, and both are rerun from scratch in new studies (`published_4w`).

### How each model is used

- **LightGBM and XGBoost:** the libraries' own models and quantile losses (`objective="quantile"`, `reg:quantileerror`),
  one model per quantile. Their input path is lag columns, fixed by hand and never searched:
  - the same time yesterday, or two days earlier for the half hours not yet known at 08:00;
  - the same time last week;
  - the 24-hour mean ending two days earlier;
  - the same time each further week back to the lookback.

  The fixed options are library options: `subsample_freq=1`, which does nothing at the default subsample of 1, and
  `tree_method="hist"`, the default.
- **PatchTST:** the official code, unchanged (`src/patchtst_official`, commit 204c21e, Apache 2.0), with:
  - the official training loop: Adam, the one-cycle learning rate stepped every batch, shuffled windows with the last
    incomplete batch dropped, no clipping, the demand scaled once by the training data, RevIN inside;
  - RevIN on with no affine, BatchNorm after each block, residual attention and end padding, as published;
  - windows every half hour, the official stride of 1;
  - the 80 half hours from the cutoff forecast, as the official model forecasts the steps after its history, and scored
    on the 48 of the forecast day;
  - the official head giving three values per half hour;
  - the input path: each half hour's inputs through one hidden layer of 128 units (the official default d_model) with
    GELU (the official activation) to three values, added to the official output. It's fixed and never searched.
- **N-HiTS, TiDE and TFT:** NeuralForecast's versions, which take the inputs natively, so no input path is needed. They
  forecast the 80 half hours from the cutoff, like every sequence model.
- **Chronos-2:** Amazon's official package and checkpoint, with its own covariate inputs and its own `fit()`.
- **TimesFM:** Google's official package, with its own covariate method (XReg).

### Starting ranges

No library or paper publishes search ranges, so every model's ranges start by one rule
(`validation.starting_range`): two steps either side of the model's published default, in the setting's own spacing,
stopping at a natural limit.
- **Sizes that double** (patch length, d_model, heads, d_ff, batch size): two doublings either side.
- **Whole numbers** (layers, tree depth): the default ±2.
- **Every other number:** two steps on the 1-2-5 scale, searched on the log scale.

Two cases the steps can't settle by themselves:
- **A default of 0** has no steps on the 1-2-5 scale. The range runs from 0 to the top the same setting gets in the
  other model of its pair: LightGBM's L2 runs to XGBoost's top (0–5), and N-HiTS's dropout (NeuralForecast default 0)
  will run to TiDE's top. Both L2 penalties are searched on a linear scale, so they're searched the same way.
- **Dropout** stops at 0.5. The next step, 1, would drop everything.

The widening rule then moves any edge the search hits. Whether to start at three steps instead of two, for fewer
widening reruns at the cost of slower trials, is decided after the PatchTST timing run and recorded here before any
search starts.

| Model | Setting | Default | Starting range |
|---|---|---|---|
| PatchTST | patch length (stride = half) | 16 | 4, 8, 16, 32, 64 |
| | d_model | 128 | 32, 64, 128, 256, 512 |
| | heads | 16 | 4, 8, 16, 32, 64 |
| | d_ff | 256 | 64, 128, 256, 512, 1024 |
| | batch size | 128 | 32, 64, 128, 256, 512 |
| | layers | 3 | 1–5 |
| | dropout | 0.2 | 0.05–0.5 |
| | learning rate | 1e-4 | 2e-5 to 5e-4 |
| | epochs | 100 | 20–500 |
| LightGBM | trees | 100 | 20–500 |
| | learning rate | 0.1 | 0.02–0.5 |
| | leaves | 31 | 10–100 |
| | min child samples | 20 | 5–100 |
| | subsample, colsample | 1, 1 | 0.2–1, 0.2–1 |
| | L2 | 0 | 0–5 |
| XGBoost | trees | 100 | 20–500 |
| | learning rate | 0.3 | 0.1–1 |
| | depth | 6 | 4–8 |
| | min child weight | 1 | 0.2–5 |
| | subsample, colsample | 1, 1 | 0.2–1, 0.2–1 |
| | L2 | 1 | 0.2–5 |

### Every widening so far, with its real ranges

**LightGBM and XGBoost**, from the first two-validation-year search (25 November) to the current ranges (27 November):

| Setting | Before | After |
|---|---|---|
| trees (both) | 100–3,000 | 100–5,000 |
| learning rate, LightGBM | 0.01–0.3 | 0.005–0.5 |
| learning rate, XGBoost | 0.01–0.3 | 0.005–1.0 |
| leaves, LightGBM | 15–255 | 2–255 |
| min child samples, LightGBM | 5–200 | 5–1,000 |
| depth, XGBoost | 3–12 | 1–12 |
| min child weight, XGBoost | 1–100 | 0.01–100 |
| colsample (both) | 0.5–1 | 0.2–1 |

**The project's earlier PatchTST** (not the published model; replaced, and none of its results are used):

| Date | Setting | Before | After |
|---|---|---|---|
| 27 Nov | weight decay | 1e-4 to 0.1 | 1e-4 to 1.0 |
| 27 Nov | dropout | 0–0.3 | 0–0.5 |
| 27 Nov | d_model | 32, 64, 128 | 32 to 256 |
| 27 Nov | layers | 1–3 | 1–5 |
| 27 Nov | hidden | 64, 128, 256 | 64 to 512 |
| 28 Nov | patch length | 12, 24, 48 | 12 to 96 |
| 28 Nov | hidden | 64 to 512 | 64 to 1024 |
| 28 Nov | patch length | 12 to 96 | 12 to 192 |
| 28 Nov | learning rate | 1e-4 to 3e-3 | 1e-4 to 5e-3 |
| 28 Nov | d_model | 32 to 256 | 16 to 256 |
| 28 Nov | batch size | 64, 128, 256 | 32 to 256 |
| 28 Nov | learning rate | 1e-4 to 5e-3 | 1e-4 to 1e-2 |
| 28 Nov | d_model | 16 to 256 | 8 to 256 |
| 28 Nov | batch size | 32 to 256 | 16 to 256 |

### What has already been seen

The test year was viewed during development. Choices it influenced have been remade on the validation years. Already
seen:
- the first pipeline's test results (LightGBM 5.08%, fine-tuned Chronos-2 4.49%, the blend 4.36%);
- the test results of the LightGBM and XGBoost runs that started from 500 trees and 0.05 (`wide2_4w`);
- the test results of the project's earlier PatchTST (3.47% and 3.50% test MAPE).

None of these is used as a result. The paper states that the test year was viewed during development and that
test-influenced choices were remade on validation data.

### Notes for the paper

- **Early design comparisons.** The earlier PatchTST's design options (the cross-attention head, RevIN and lags) were
  first compared one at a time on the validation years and later searched. The published PatchTST has none of these
  options, so none of those comparisons affects a result.
- **GPU variation.** GPU training isn't bit-for-bit repeatable. The variation between runs is covered by the five seeds,
  and the spread between seeds is reported.
- **Compute.** LightGBM and XGBoost run on a Mac (4 processes, CPU). PatchTST runs on Kaggle's T4 x2, with 4 workers, two
  per GPU, each limited to 45% of its GPU's memory (`PATCHTST_GPU_SHARE=0.45`), so whether settings fit is decided the
  same way every time.
- **The dashboard's "Inside the Transformer" page** shows the earlier PatchTST's cross-attention head, which the
  published PatchTST doesn't have. It's rebuilt for the official model's own attention, between the patches of the
  history, once its final model exists.

### Runs still to come under this entry

1. LightGBM: all 9 steps, plus its default version (Mac).
2. XGBoost: all 9 steps, plus its default version (Mac).
3. PatchTST: all 9 steps, plus its default version (Kaggle), after a timing run (`src/speed_test.py`).

---

## 29 November 2026 (afternoon): starting ranges, compute, and the first boosting widening

- **Starting ranges stay at two steps either side.** The PatchTST timing run showed that three steps, which would allow
  up to 1,000 epochs, would make its search far slower.
- **PatchTST runs on rented RTX 4090s, not Kaggle.** The timing run on Kaggle's T4s put the full PatchTST run at about
  100–310 T4 GPU hours, against a quota of about 30 hours a week. Only the hardware changes; the design is unchanged.
- **LightGBM and XGBoost, first search (`published_4w`).** Both finished all 9 steps and their default versions. The
  best settings at an edge were:
  - both models' number of trees, near the top of 20–500 (LightGBM 424, XGBoost 474);
  - LightGBM's leaves, at the bottom of 10–100;
  - XGBoost's depth, at the bottom of 4–8.

  Widened by one step each, as the rule says, and both searches rerun from scratch (`published_wide1_4w`):

  | Setting | Before | After |
  |---|---|---|
  | trees (both) | 20–500 | 20–1,000 |
  | leaves, LightGBM | 10–100 | 5–100 |
  | depth, XGBoost | 4–8 | 3–8 |

  The test-year scores this search printed in steps 5–9 were seen. They aren't used: only the rerun's final models
  count.

---

## 29 November 2026 (late afternoon): how PatchTST runs on the rented GPUs

- **Hardware:** 4 rented RTX 4090s (24 GB each), one worker per GPU, each with the whole GPU's memory
  (`PATCHTST_GPU_SHARE=1`). Whether settings fit is decided against the same 24 GB on every worker, and every fit sets
  aside memory for the largest training set, so it doesn't depend on which year is being trained.
- **Speed fix:** the training data is kept on the GPU for the whole of training, instead of each batch being copied from
  the CPU, which took over half of every training step. The batches, their order and the results are unchanged.
- **Timing on one 4090:** about 0.02–0.05 s per batch depending on the lookback. That puts the full PatchTST run at about
  45–85 GPU hours, about 11–21 hours on the 4 GPUs.

---

## 29 November 2026 (evening): the second boosting widening

LightGBM and XGBoost, second search (`published_wide1_4w`): both finished all 9 steps and their default versions. The
best settings at an edge were:
- both models' number of trees, near the top of 20–1,000 (LightGBM 960, XGBoost 914);
- LightGBM's leaves, at the bottom of 5–100;
- LightGBM's L2, near the top of 0–5 (4.77);
- XGBoost's depth, at the bottom of 3–8.

Widened by one step each, as the rule says, and both searches rerun from scratch (`published_wide2_4w`):

| Setting | Before | After |
|---|---|---|
| trees (both) | 20–1,000 | 20–2,000 |
| leaves, LightGBM | 5–100 | 2–100 (2 is the fewest a tree can have, so it can't be widened again) |
| L2, LightGBM | 0–5 | 0–10 |
| depth, XGBoost | 3–8 | 2–8 |

The test-year scores this search printed were seen. They aren't used: only the final rerun's models count.

---

## 30 November 2026: the third boosting widening

LightGBM and XGBoost, third search (`published_wide2_4w`): both finished all 9 steps and their default versions. The
only best settings at an edge were both models' number of trees, near the top of 20–2,000 (LightGBM 1,963, XGBoost
1,673). Widened by one step, as the rule says, from 20–2,000 to 20–5,000 for both, and both searches rerun from scratch
(`published_wide3_4w`). The test-year scores this search printed were seen and aren't used.
