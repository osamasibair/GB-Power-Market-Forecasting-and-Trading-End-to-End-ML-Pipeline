"""Save what PatchTST does inside for every test day, for the dashboard's "Inside the Transformer" page: the week of
demand it reads, how RevIN rescales that week, and how much each of tomorrow's 48 half hours attends to each of the 27
patches of the week through the cross attention head. Built for the earlier PatchTST: it needs rebuilding for the
published PatchTST, which has no cross attention head (see walkthrough). The deployed dashboard has no PyTorch, so this
is worked out once here and saved to two tables:
- transformer_inputs: one row per test day, with the week of demand it read and the RevIN mean, spread and weights
- transformer_attention: one row per forecast half hour, with its attention over the 27 patches (adding up to 1)
Run after src/train_patchtst.py, which saves the model this reads:
    python src/walkthrough.py"""
from pathlib import Path

model_path = Path("models") / "patchtst.pt"


def walkthrough(model, df, starts):
    """The inputs and the cross attention of `model` for the forecast days starting at `starts`. The page was built for
    the earlier PatchTST's cross attention head, which the published PatchTST doesn't have: it's rebuilt for the
    official model's own attention (between the patches of the history) once its final model is trained."""
    raise SystemExit("the walkthrough was built for the earlier PatchTST's cross attention head, which the published "
                     "PatchTST doesn't have; rebuild it for the official model's attention once its final model exists")


if __name__ == "__main__":
    from db import load_table, save_table
    from forecast_windows import day_windows
    from patchtst import PatchTSTForecaster
    from train import split_date

    if not model_path.exists():
        raise SystemExit(f"{model_path} not found, run src/train_patchtst.py first")
    model, _ = PatchTSTForecaster.load(model_path)
    df = load_table("features")
    starts = day_windows(df.index, split_date)
    inputs, attention = walkthrough(model, df, starts)
    save_table(inputs, "transformer_inputs")
    save_table(attention, "transformer_attention")
    print(f"saved transformer_inputs ({len(inputs)} days) and transformer_attention ({len(attention)} half hours, "
          f"{attention.shape[1]} patches)")