# Official PatchTST code

These four files are copied unchanged from the official PatchTST repository, so the PatchTST in this project is the
published model itself rather than a rewrite of it:

- `models/PatchTST.py`
- `layers/PatchTST_backbone.py`
- `layers/PatchTST_layers.py`
- `layers/RevIN.py`

Source: https://github.com/yuqinie98/PatchTST, folder `PatchTST_supervised`, commit
`204c21efe0b39603ad6e2ca640ef5896646ab1a9`. Licensed under the Apache License 2.0 (`LICENSE`, copied from the same
repository). The empty `__init__.py` files are the only additions here; they let Python import the folders as packages.

Paper: Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong and Jayant Kalagnanam, "A Time Series is Worth 64 Words: Long-term
Forecasting with Transformers", ICLR 2023.

`src/patchtst.py` wraps the official model with the two adaptations every model in this project gets (the 10/50/90%
forecasts with the pinball loss, and a fixed way to take the weather and calendar inputs) and trains it with the
official training loop.
