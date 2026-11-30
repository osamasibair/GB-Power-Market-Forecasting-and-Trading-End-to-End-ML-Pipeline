"""The dashboard's "Inside the Transformer" page walks through the PatchTST this project implemented from the paper (its
own code, with a cross attention head, at its own default settings), not the official PatchTST in the model comparison:
it shows clearly where each of tomorrow's half hours looks in the past week, which the official model's attention
(between the week's patches) can't. Its tables (transformer_inputs, transformer_attention) were saved by the earlier
version of this script, from the own implementation's model; that code is kept at the git tag own-patchtst-and-tuning.

The comparison tables are rewritten for the official models, so the page's forecasts are kept in a table of their own.
Run this once, before src/train_patchtst.py rewrites the comparison tables:
    python src/walkthrough.py --keep-forecasts"""
import argparse

table = "own_patchtst_forecasts"
columns = ["actual", "patchtst", "patchtst_low", "patchtst_high"]


def keep(forecasts):
    """The own implementation's test-year forecasts from the comparison table, refused if that table has already been
    rewritten for the official models (they add forecasts with the day-ahead weather)."""
    if any(name.endswith("_dayahead") for name in forecasts):
        raise SystemExit("transformer_forecasts already holds the official models' forecasts: the own implementation's "
                         "are no longer there to keep")
    missing = [name for name in columns if name not in forecasts]
    if missing:
        raise SystemExit(f"transformer_forecasts has no {', '.join(missing)}")
    return forecasts[columns]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep-forecasts", action="store_true", help=f"copy the page's forecasts into {table}")
    args = parser.parse_args()
    if not args.keep_forecasts:
        raise SystemExit("nothing to do: run with --keep-forecasts once, before src/train_patchtst.py")

    from db import load_table, save_table

    kept = keep(load_table("transformer_forecasts"))
    save_table(kept, table)
    print(f"saved {table} ({len(kept)} half hours) for the Inside the Transformer page")
