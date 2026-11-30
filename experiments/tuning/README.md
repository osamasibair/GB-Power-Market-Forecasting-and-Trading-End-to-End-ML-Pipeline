# Tuning experiments (earlier setup)

Two Optuna searches from before the model comparison moved to published defaults, kept to show the tuning: they are
not part of the comparison or its headline results, which use every model at its published defaults
(`docs/decisions.md`).

- `tune_lightgbm.py`: LightGBM, 40 Optuna trials (number of trees, learning rate, leaves, minimum rows per leaf, row and
  column sampling, L2 penalty), scored on the calibration year only, starting from its earlier hand-set settings (500
  trees, learning rate 0.05). It cut calibration-year error by 3.6% (4.74% to 4.57% MAPE) but test-year error by only
  1% (5.08% to 5.03%).
- `tune_patchtst.py`: this project's own PatchTST implementation (`own_patchtst.py`, with its cross attention head), 40
  Optuna trials (learning rate, weight decay, dropout, model size, layers, patch length, batch size, lags) on the
  calibration year with median pruning. The winner cut calibration-year error by 7% but matched the defaults on the
  test year (5.61% ± 0.07 vs 5.58% ± 0.10 over three seeds), and it relied mostly on the demand 2 and 7 days before,
  as LightGBM does. `ablation.py` holds the helpers it uses.

Both show the same thing: comparing 40 settings on one year picks partly the setting that suits that year. Figures:
`docs/lightgbm_tuning.png` and `docs/patchtst_tuning.png`.

These files are copied unchanged from commit `ca8e3df` (where `own_patchtst.py` is `src/patchtst.py`), and they run with
the code there, not with the current pipeline:

```bash
git checkout ca8e3df
python src/tune_lightgbm.py
python src/tune_patchtst.py --trials 40
git checkout plan-f
```
