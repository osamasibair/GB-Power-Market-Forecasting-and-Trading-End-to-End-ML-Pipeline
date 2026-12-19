# Tuning experiments

Two Optuna searches, kept to show the tuning: they are not part of the model comparison or its headline results, which
use every model at its published defaults (`docs/decisions.md`). Both run on the same data as everything else (GB-wide
weather, the same training days, calibration year and test year), and their tuned settings are trained and scored the
same way as the default versions: three seeds, both weathers, the same conformal calibration.

Both choose the same way: settings are scored on four periods, the quarters of the year before the calibration year
(September 2023 to August 2024). For each, the trial is trained exactly as the chosen settings are trained afterwards,
on the training days before it, and scored by the mean pinball loss (MW) of its 10%, 50% and 90% forecasts; its score
is the average over the four (rolling origin). The calibration year only calibrates the ranges and the test year is
never used to choose anything.

- `tune_lightgbm.py`: LightGBM, 40 Optuna trials (number of trees, learning rate, leaves, minimum rows per leaf, row
  and column sampling, L2 penalty), starting from its library defaults (the comparison's LightGBM). Runs on the Mac in
  about 1.5 to 4 hours. Results: the `lightgbm_tuned_forecasts` table, each seed's forecasts in
  `data/lightgbm_tuned_runs.csv.gz` and `docs/lightgbm_tuning.png`. Running it again once the 40 trials have finished
  runs no more trials: it only trains the best settings again.
- `tune_patchtst.py`: this project's own PatchTST (`src/own_patchtst.py`: the official PatchTST with its flatten head
  replaced by a cross attention head, fixed by design), 40 Optuna trials over the official model's settings (learning
  rate, dropout, model size, layers, patch length, batch size), starting from the published settings, run exactly as
  `tune_lightgbm.py` runs: every trial scored on all four periods, 40 finished trials, one process, sampler seed 42.
  The tuned version is the Inside the Transformer page's model.
  Needs a GPU, so it runs from the exported file (`notebooks/kaggle_own_patchtst.ipynb`, on one GPU). Results: the
  `own_patchtst_tuned_forecasts` table and `docs/patchtst_tuning.png`.

```bash
python experiments/tuning/tune_lightgbm.py
python experiments/tuning/tune_patchtst.py --import data/own_patchtst_tuned_runs.csv.gz --study data/optuna_own_patchtst.db
```

The earlier version of both experiments, on London weather, is at the git tag `own-patchtst-and-tuning` (commit
`ca8e3df`).
