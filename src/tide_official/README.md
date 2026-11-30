# Official TiDE code

These two files are copied unchanged from Google's official TiDE implementation, so the TiDE in this project is the
published model itself rather than a rewrite of it:

- `models.py` (the TiDE model)
- `time_features.py` (the date features it builds from each timestamp)

Source: https://github.com/google-research/google-research, folder `tide`, at commit
`215d34f3e54ac2151a866002fdbe6243a6a04631`. Licensed under the Apache License 2.0 (`LICENSE`, copied from the root of
the same repository). The official code pins TensorFlow 2.10.1 (its `requirements.txt`).

Paper: Abhimanyu Das, Weihao Kong, Andrew Leach, Shaan Mathur, Rajat Sen and Rose Yu, "Long-term Forecasting with TiDE:
Time-series Dense Encoder", Transactions on Machine Learning Research, 2023.

`src/tide.py` uses the official model with the one adaptation every model in this project gets (the 10/50/90%
forecasts with the pinball loss: the official model forecasts one value for each step) and trains it with the official
training loop (`tide/train.py`) at the published ETTm1 settings (`tide/scripts/ettm1.sh`).
