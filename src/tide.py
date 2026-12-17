"""TiDE, the published model (Das et al., "Long-term Forecasting with TiDE: Time-series Dense Encoder", TMLR 2023), run
from Google's own code, unchanged (src/tide_official, google-research commit 215d34f), with its published settings and
training loop, as every model in this project is used at its published defaults. It gets the one adaptation every model
needs here: the 10%, 50% and 90% forecasts, trained with the pinball loss. The official model forecasts one value for
each step (its last layer has one output, and the linear skip from the history one per step); here both have three, one
for each quantile (QuantileTide). TiDE reads covariates itself, so the weather and calendar inputs go in as its numerical
covariates, the same inputs every model gets, with no added path. Its holiday features are off, the library default,
so it gets no inputs the other models don't: the GB holidays and Christmas are in every model's inputs.

It forecasts the 80 half hours from the 08:00 cutoff from the 720 before it, and is scored, like every model, on the 48
of the forecast day. The settings are the authors' published settings for ETTm1 (tide/scripts/ettm1.sh), the published
dataset closest to this one, as for PatchTST: a history of 720 steps, hidden size 1024, 1 encoder and 1 decoder layer,
decoder output 8, temporal decoder hidden 128, dropout 0.5, layer norm, learning rate 8.39e-5, no reversible instance
norm, batches of 512 series, up to 100 epochs with early stopping after 40 without improvement.

The official training loop (tide/train.py and tide/data_loader.py): every window once in a random order each epoch,
each giving num_ts // batch_size + 1 batches (two here, as there is one series), a batch holding the series at one
window (min(512, number of series), so one here); Adam with values clipped at 1000 and a cosine decay of the learning
rate over 30 times the training rows; the demand standardised on the training data, the numerical covariates as they
are, and the date features normalised as time_features does. Early stopping as published: the loss on the held-out
windows after every epoch, the first epoch never kept (min_num_epochs 0), stopping after more than 40 epochs without a
lower one. Once the learning rate has decayed to zero the model can't change, so training stops there with the same
result. Like PatchTST (patchtst.fit_published), it stops early on the last quarter of the training days, then trains
again on all of them for the epochs that run chose.

Needs TensorFlow: the official code pins 2.10.1, run in its own environment (notebooks/kaggle_gpu_models.ipynb):
    python src/tide.py --from-file gpu_input.csv.gz --to-file tide_runs.csv.gz     # on the machine with TensorFlow
    python src/tide.py --import tide_runs.csv.gz                                    # here
Or one machine per seed, at the same time (a seed gives the same model wherever it runs):
    python src/tide.py --from-file gpu_input.csv.gz --seeds 42 --to-file tide_runs_42.csv.gz   # and 1, 2 elsewhere
    python src/tide.py --import tide_runs_42.csv.gz tide_runs_1.csv.gz tide_runs_2.csv.gz
Each stage's forecasts are saved next to the file as it finishes (tide_runs_42.csv.gz.stages.seed42.stage1.npz), and a
run started again carries on from them. A seed whose early stopping has already run (its log says "early stopping chose
N epochs" for each stage) can skip it, which halves the time:
    python src/tide.py --from-file gpu_input.csv.gz --seeds 42 --epochs 16 15 --to-file tide_runs_42.csv.gz"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_windows import (
    covariate_matrix,
    gap_steps,
    held_out,
    horizon,
    longest_history,
    names,
    seeds,
    sort_quantiles,
    steps_ahead,
    training_windows,
)

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # newer TensorFlow: the Keras 2 the official code was written for
official_path = Path(__file__).resolve().parent / "tide_official"
quantiles = (0.1, 0.5, 0.9)
history = longest_history  # the published hist_len, 720
defaults = {"hidden_size": 1024, "num_layers": 1, "decoder_output_dim": 8, "final_decoder_hidden": 128,
            "dropout_rate": 0.5, "layer_norm": True, "transform": False, "learning_rate": 0.00008393444360049835,
            "batch_size": 512, "train_epochs": 100, "patience": 40, "min_num_epochs": 0, "holiday": False,
            "seed": 42}
date_count = 7  # TiDE's own date features, which come first in its numerical features (time_features.TimeCovariates)
time_encoder_dims = [64, 4]  # tide/train.py's model_config, fixed
clip_value = 1e3  # tide/train.py's Adam clipvalue
decay_epochs = 30  # tide/train.py: CosineDecay(decay_steps=30 * the number of training rows)


def official():
    """The official model and date features, loaded from the unchanged files under their own names (PatchTST's
    official code has a "models" package too)."""
    import importlib.util

    import tensorflow as tf

    # TensorFlow's graph optimiser fuses a layer's bias and the residual add into one kernel that some CPU builds
    # don't have (2.10.1 and 2.21 alike); turning that one rewrite off changes only the speed, not the results
    tf.config.optimizer.set_experimental_options({"remapping": False})
    # on newer GPUs (RTX 30xx/40xx, A100) TensorFlow does its matrix maths in the lower-precision TensorFloat-32 by
    # default; that's the hardware, not TiDE, so it's turned off and TiDE calculates in full precision on any machine,
    # as the other models do
    tf.config.experimental.enable_tensor_float_32_execution(False)
    loaded = []
    for name in ("models", "time_features"):
        key = f"tide_official_{name}"
        if key not in sys.modules:
            spec = importlib.util.spec_from_file_location(key, official_path / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[key] = module
            spec.loader.exec_module(module)
        loaded.append(sys.modules[key])
    return tuple(loaded)


def date_features(index):
    """TiDE's own date features for each half hour (time_features.TimeCovariates, normalised, no holidays), from the UK
    clock time, as every model's calendar inputs are."""
    _, time_features = official()
    local = index.tz_localize("UTC").tz_convert("Europe/London").tz_localize(None)
    return time_features.TimeCovariates(local, normalized=True, holiday=False).get_covariates().to_numpy(np.float32)


def quantile_model(settings, n_quantiles=3):
    """The official TideModel with its last layer and its linear skip from the history giving three values per step
    instead of one, one for each quantile. Everything else is the official model."""
    import tensorflow as tf

    models, _ = official()

    class QuantileTide(models.TideModel):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.final_decoder = models.MLPResidual(hidden_dim=self.model_config.get("final_decoder_hidden"),
                                                    output_dim=n_quantiles, layer_norm=kwargs["layer_norm"],
                                                    dropout_rate=kwargs["dropout_rate"])
            self.linear = tf.keras.layers.Dense(self.pred_len * n_quantiles, activation=None)

        @tf.function
        def call(self, inputs):
            """The official call, giving (batch, steps, quantiles) where it gives (batch, steps)."""
            past_data, future_features, tsidx = inputs
            bsize = past_data[0].shape[0]
            past_feats = self._assemble_feats(past_data[1], past_data[2])
            future_feats = self._assemble_feats(future_features[0], future_features[1])
            past_ts = past_data[0]
            encoded_past_feats = tf.transpose(self.time_encoder(tf.transpose(past_feats)))
            encoded_future_feats = tf.transpose(self.time_encoder(tf.transpose(future_feats)))
            enc_past = tf.reshape(tf.repeat(tf.expand_dims(encoded_past_feats, axis=0), bsize, 0), [bsize, -1])
            enc_fut = tf.repeat(tf.expand_dims(encoded_future_feats, axis=0), bsize, 0)
            enc_future = tf.reshape(enc_fut, [bsize, -1])
            residual_out = tf.reshape(self.linear(past_ts), [bsize, self.pred_len, n_quantiles])
            ts_embs = self.ts_embs(tsidx)
            encoder_input = tf.concat([past_ts, enc_past, enc_future, ts_embs], axis=1)
            decoder_out = tf.reshape(self.decoder(self.encoder(encoder_input)), [bsize, -1, self.pred_len])
            final_in = tf.concat([decoder_out, enc_fut], axis=1)
            return self.final_decoder(tf.transpose(final_in, (0, 2, 1))) + residual_out

    config = {"model_type": "dnn", "hidden_dims": [settings["hidden_size"]] * settings["num_layers"],
              "time_encoder_dims": time_encoder_dims, "decoder_output_dim": settings["decoder_output_dim"],
              "final_decoder_hidden": settings["final_decoder_hidden"], "batch_size": 1}
    return QuantileTide(model_config=config, pred_len=steps_ahead, cat_sizes=[1], num_ts=1,
                        transform=settings["transform"], layer_norm=settings["layer_norm"],
                        dropout_rate=settings["dropout_rate"])


def pinball(actual, predicted):
    """The pinball loss over the three quantiles, the official mean squared error's place."""
    import tensorflow as tf

    error = actual[..., None] - predicted
    q = tf.constant(quantiles, dtype=predicted.dtype)
    return tf.reduce_mean(tf.maximum(q * error, (q - 1) * error))


class TiDEForecaster:
    def __init__(self, **settings):
        unknown = set(settings) - set(defaults)
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        self.settings = {**defaults, **settings}
        if self.settings["holiday"]:
            raise ValueError("TiDE's holiday features stay off: every model gets the same inputs")
        self.net = None

    def prepare(self, df):
        """The whole series once: the demand standardised by the training mean and spread, and for every half hour the
        official features, TiDE's date features then the shared numerical covariates (as tide/data_loader.py stacks
        them), plus its single dummy categorical covariate."""
        demand = (df["demand"].to_numpy(np.float64) - self.mean) / self.std
        features = np.vstack([date_features(df.index).T, covariate_matrix(df).T]).astype(np.float32)
        return demand.astype(np.float32), features, np.zeros((1, len(df)), dtype=np.int32)

    def window(self, start, series, values=None):
        """The official model's inputs for the window at `start`: 720 half hours of history up to the 08:00 cutoff and
        the 80 from it, with the target for those 80. `values` ({name: (80,)}) replaces the weather inputs for the 80
        with the weather known at the cutoff (src/day_ahead.py)."""
        import tensorflow as tf

        demand, features, categories = series
        cut = start - gap_steps
        past, ahead = slice(cut - history, cut), slice(cut, cut + steps_ahead)
        coming = features[:, ahead]
        if values is not None:
            coming = coming.copy()
            for name, value in values.items():
                if name in names:
                    coming[date_count + names.index(name)] = value
        past_data = (tf.constant(demand[None, past]), tf.constant(features[:, past]), tf.constant(categories[:, past]))
        future = (tf.constant(coming), tf.constant(categories[:, ahead]))
        return past_data, future, tf.constant(demand[None, ahead]), tf.zeros((1,), tf.int32)

    def fit(self, df, starts, valid=None, stop_after=None, verbose=False):
        """Train on the windows at `starts` with the official training loop. With `valid` (windows held out of
        training), stop as the official early stopping does and keep the model from the best epoch. With `stop_after`,
        train that many epochs (the epochs an early-stopped run chose)."""
        import tensorflow as tf
        from tensorflow import keras

        s = self.settings
        # the official code seeds NumPy and TensorFlow; Keras also draws from Python's own generator (its dropout
        # layers' seeds), which it leaves unseeded, so the same seed gave a different model each run. Seeding all
        # three makes a seed always give the same model, as it does for every other model here
        keras.utils.set_random_seed(s["seed"])
        starts = np.asarray(starts)
        if (starts < gap_steps + history).any():
            raise ValueError(f"a window starts before {history} half hours of history are available")
        trained = df["demand"].to_numpy(np.float64)[np.unique(starts[:, None] + np.arange(-gap_steps, horizon))]
        self.mean, self.std = float(trained.mean()), float(trained.std()) or 1.0
        series = self.prepare(df)
        self.net = quantile_model(s)
        rows = len(starts) + history + steps_ahead  # the training rows the windows cover
        schedule = keras.optimizers.schedules.CosineDecay(initial_learning_rate=s["learning_rate"],
                                                          decay_steps=decay_epochs * rows)
        optimiser = keras.optimizers.Adam(learning_rate=schedule, clipvalue=clip_value)
        net = self.net

        @tf.function
        def train_step(past_data, future, target, tsidx):
            with tf.GradientTape() as tape:
                loss = pinball(target, net((past_data, future, tsidx), training=True))
            optimiser.apply_gradients(zip(tape.gradient(loss, net.trainable_variables), net.trainable_variables))
            return loss

        num_ts = 1  # one series, the demand
        batch = min(s["batch_size"], num_ts)  # tide/train.py: batch_size=min(FLAGS.batch_size, len(ts_cols))
        per_window = num_ts // batch + 1  # tide/data_loader.py train_gen: num_ts // batch_size + 1 batches per window
        self.valid_losses, best, best_weights, waited, step = [], np.inf, None, 0, 0
        last = stop_after or s["train_epochs"] + 1  # the official loop runs while epoch < train_epochs + 1
        started = time.perf_counter()
        for epoch in range(last):
            for start in np.random.permutation(starts):
                inputs = self.window(start, series)
                for _ in range(per_window):
                    train_step(*inputs)
                    step += 1
            if valid is None:
                if verbose:
                    print(f"  epoch {epoch + 1}/{last} ({time.perf_counter() - started:.0f}s)")
                continue
            loss = self.held_out_loss(valid, series)
            self.valid_losses.append(loss)
            if verbose:
                print(f"  epoch {epoch + 1}: held-out loss {loss:.4f} ({time.perf_counter() - started:.0f}s)")
            if loss < best and epoch > s["min_num_epochs"]:
                best, waited, self.best_epochs = loss, 0, epoch + 1
                best_weights = [w.numpy() for w in net.weights]
            else:
                waited += 1
                if waited > s["patience"]:
                    break
            if float(schedule(step)) == 0.0 and best_weights is not None:
                break  # the learning rate is exactly zero: no later epoch can change the model, so none can be better
        if best_weights is not None:
            net.set_weights(best_weights)
        else:
            self.best_epochs = last
        self.steps = step
        return self

    def held_out_loss(self, valid, series):
        """The training loss on the held-out windows, one window at a time as the official evaluation runs them."""
        losses = [float(pinball(target, self.net((past, future, tsidx), training=False)))
                  for past, future, target, tsidx in (self.window(start, series) for start in valid)]
        return float(np.mean(losses))

    def predict(self, df, starts, values=None):
        """Forecasts in MW for each forecast day, shape (days, 48, 3): the 10%, 50% and 90% quantiles of the 48 half
        hours of the forecast day, sorted by the step every model's forecasts go through. `values` replaces the weather
        inputs with the weather known at each cutoff (src/day_ahead.py's window_values)."""
        series = self.prepare(df)
        out = []
        for i, start in enumerate(np.asarray(starts)):
            own = None if values is None else {name: value[i] for name, value in values.items()}
            past, future, _, tsidx = self.window(start, series, own)
            out.append(self.net((past, future, tsidx), training=False).numpy()[0, gap_steps:, :])
        return sort_quantiles(np.stack(out) * self.std + self.mean)


def fit_published(df, last, verbose=False, epochs=None, **settings):
    """TiDE trained as published, on the training days before `last`: early stopping on the last quarter of them, then
    trained again on all of them for the epochs the first run chose. With `epochs` (the count an earlier early-stopped
    run of the same seed chose, from its log), only that second training runs: it starts from the seed alone, so it's
    the same training the full run does after its early stopping."""
    starts = training_windows(df.index, last)
    if epochs:
        if verbose:
            print(f"  training on all {len(starts):,} windows for the {epochs} epochs early stopping chose before")
        final = TiDEForecaster(**settings).fit(df, starts, stop_after=epochs, verbose=verbose)
        final.valid_losses, final.best_epochs = [], epochs
        return final
    fit_part, valid = held_out(df.index, starts, last)
    first = TiDEForecaster(**settings).fit(df, fit_part, valid=valid, verbose=verbose)
    if verbose:
        print(f"  early stopping chose {first.best_epochs} epochs; training again on all {len(starts):,} windows")
    final = TiDEForecaster(**settings).fit(df, starts, stop_after=first.best_epochs, verbose=verbose)
    final.valid_losses, final.best_epochs = first.valid_losses, first.best_epochs
    return final


def tide_runs(df, calib_days, test_days, calibration_start, split_date, weather=None, verbose=True, run_seeds=seeds,
              epochs=None, checkpoint=None):
    """Each seed's TiDE forecasts for the calibration days (trained before them) and the test days (trained before the
    test year), with each weather: {weather: (calib runs, test runs)}. `run_seeds` (all by default) lets each machine
    train some of the seeds: a seed gives the same model wherever and with whatever else it runs. `epochs` ({seed:
    (epochs before the calibration year, epochs before the test year)}) skips the early stopping for a seed whose
    counts are known (fit_published). With `checkpoint` (a path prefix), each stage's forecasts are saved as soon as
    they're made, and a stage whose file is already there isn't trained again, so a stopped run carries on from the
    last finished stage."""
    from comparison import day_ahead_values

    values = {"archive": (None, None)}
    if weather is not None:
        values["day_ahead"] = (day_ahead_values(df, calib_days, weather, "calibration days"),
                               day_ahead_values(df, test_days, weather, "test days"))
    runs = {name: ([], []) for name in values}
    for seed in run_seeds:
        started = time.perf_counter()
        counts = (epochs or {}).get(seed, (None, None))
        for stage, (last, days, epoch_count) in enumerate([(calibration_start, calib_days, counts[0]),
                                                           (split_date, test_days, counts[1])]):
            saved = Path(f"{checkpoint}.seed{seed}.stage{stage + 1}.npz") if checkpoint else None
            if saved is not None and saved.exists():
                with np.load(saved) as stored:
                    forecasts = {name: stored[name] for name in values}
                print(f"tide seed {seed}: stage {stage + 1} already done, read from {saved}")
            else:
                print(f"tide seed {seed}: training on the days before {last}")
                model = fit_published(df, last, verbose=verbose, epochs=epoch_count, seed=seed)
                forecasts = {name: model.predict(df, days, pair[stage]) for name, pair in values.items()}
                if saved is not None:
                    np.savez(saved, **forecasts)
                    print(f"tide seed {seed}: stage {stage + 1} saved to {saved}")
            for name in values:
                runs[name][stage].append(forecasts[name])
        print(f"tide seed {seed}: done ({time.perf_counter() - started:.0f}s)")
    return {name: (np.stack(calib), np.stack(test)) for name, (calib, test) in runs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-file", metavar="FILE", help="on the machine with TensorFlow: train from src/gpu_files.py's export")
    parser.add_argument("--to-file", metavar="FILE", default="tide_runs.csv.gz", help="where --from-file saves the forecasts")
    parser.add_argument("--import", dest="import_files", nargs="+", metavar="FILE",
                        help="add TiDE forecasts made on other machines (every seed's file together)")
    parser.add_argument("--seeds", nargs="+", type=int, help=f"with --from-file: train only these seeds (default all: {list(seeds)})")
    parser.add_argument("--time-epoch", action="store_true", help="with --from-file: time one epoch, then stop")
    parser.add_argument("--epochs", nargs=2, type=int, metavar=("BEFORE_CALIBRATION", "BEFORE_TEST"),
                        help="with --from-file and one seed: the epochs that seed's early stopping already chose (from "
                             "its log), so only the final trainings run")
    args = parser.parse_args()

    if args.from_file:
        from comparison import check_training_days
        from gpu_files import load, parse_seeds, runs_frame

        run_seeds = parse_seeds(args.seeds)
        df, calib_days, test_days, calibration_start, split_date, weather = load(args.from_file)
        check_training_days(df.index, calibration_start)
        if args.time_epoch:
            starts = training_windows(df.index, split_date)
            began = time.perf_counter()
            TiDEForecaster().fit(df, starts, stop_after=1)
            raise SystemExit(f"one epoch over {len(starts):,} windows took {time.perf_counter() - began:.0f}s")
        if args.epochs and len(run_seeds) != 1:
            raise SystemExit("--epochs belongs to one seed: give it with --seeds and that seed alone")
        runs = tide_runs(df, calib_days, test_days, calibration_start, split_date, weather, run_seeds=run_seeds,
                         epochs={run_seeds[0]: tuple(args.epochs)} if args.epochs else None,
                         checkpoint=f"{args.to_file}.stages")
        pd.concat([runs_frame(df.index, calib_days, test_days, *pair, run_seeds, name) for name, pair in runs.items()]
                  ).to_csv(args.to_file)
        raise SystemExit(f"saved {args.to_file} (seeds {run_seeds}), import it with --import and every seed's file")

    if not args.import_files:
        raise SystemExit("TiDE runs where TensorFlow is installed: --from-file there, then --import here")
    from comparison import column, print_scores, scored
    from db import load_table
    from gpu_files import check_seeds, read_all, read_files
    from train_patchtst import save_runs

    calib_index, test_index = load_table("transformer_calibration").index, load_table("transformer_forecasts").index
    frame = read_files(args.import_files)
    check_seeds(frame, seeds)
    save_runs("tide", read_all(frame, calib_index, test_index))
    print_scores(scored(load_table("transformer_forecasts"), [column(m, w) for w in ("archive", "day_ahead")
                                                              for m in ("baseline", "lightgbm", "patchtst", "tide")]))
