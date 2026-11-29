"""Time PatchTST's training on this machine's GPU, to know how long its tuning run (src/tune_patchtst.py) will take
before starting it. For each lookback, the published default settings train for a few batches at two sizes, and the
difference gives the seconds per batch (without the time spent preparing the data). From that, the training the
default settings need in the steps that use them is added up: step 1 (every lookback, 5 seeds, both validation years)
and the default version (5 seeds, to the calibration year and to the test year), at 100 epochs each. The search,
confirm, recheck and tuned final model depend on the settings the search picks, so they're shown per trial at the
default settings only, as a guide. Nothing is saved.
    PATCHTST_DEVICE=cuda PATCHTST_GPU_SHARE=0.45 python src/speed_test.py --gpus 2
(the same memory share each tuning worker gets, so it also shows whether the defaults fit at every lookback)"""
import argparse
import time

from db import load_table
from forecast_windows import longest_history, lookbacks, training_windows
from validation import folds


def seconds(df, starts, settings, batches):
    from patchtst import PatchTSTForecaster

    model = PatchTSTForecaster(**settings)
    started = time.perf_counter()
    model.fit(df, starts[:batches * model.settings["batch_size"]], epochs=1)
    return time.perf_counter() - started


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", type=int, default=2, help="how many GPUs the tuning workers share (2 on Kaggle's T4 x2)")
    args = parser.parse_args()

    from patchtst import CannotRun, defaults

    df = load_table("features")
    ends = [start for start, _ in folds] + [folds[-1][1]]  # trained to each validation year, then to the test year
    windows = {end: training_windows(df.index, last=end, history=longest_history) for end in ends}
    batch = defaults["batch_size"]
    steps = {end: len(windows[end]) // batch for end in ends}
    print("training windows (one every half hour): " + ", ".join(f"to {end} {len(windows[end]):,}" for end in ends))
    print(f"\n{'lookback':>9} {'s per batch':>12} {'step 1 share':>13} {'default version':>16} {'one trial':>10}")
    total = 0.0
    try:  # the first training on a GPU includes its one-off start-up, so it's run once first and not timed
        seconds(df, windows[ends[-1]], {"history_days": min(lookbacks)}, 5)
    except CannotRun:
        pass
    for days in lookbacks:
        settings = {"history_days": days}
        try:
            short = seconds(df, windows[ends[-1]], settings, 5)
            long = seconds(df, windows[ends[-1]], settings, 25)
        except CannotRun as error:
            print(f"{days:>4} days   can't run: {error}")
            continue
        per_batch = (long - short) / 20
        epochs = defaults["epochs"]
        step1 = 5 * epochs * (steps[ends[0]] + steps[ends[1]]) * per_batch  # 5 seeds, both validation years
        final = 5 * epochs * (steps[ends[1]] + steps[ends[2]]) * per_batch  # 5 seeds, to the calibration and test years
        trial = epochs * (steps[ends[0]] + steps[ends[1]]) * per_batch  # one seed, both validation years
        total += step1
        print(f"{days:>4} days {per_batch:>11.3f}s {step1 / 3600:>11.1f} h {final / 3600:>14.1f} h {trial / 60:>7.0f} min")
    print(f"\nGPU hours, one GPU at a time; with {args.gpus} GPUs the wall-clock time is about 1/{args.gpus} of them")
    print(f"step 1 in total: {total / 3600:.1f} GPU hours ({total / 3600 / args.gpus:.1f} hours on {args.gpus} GPUs)")
    print("the default version runs at the lookback step 1 chooses; a search trial's time depends on the settings it picks")
