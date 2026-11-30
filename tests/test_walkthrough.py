import pandas as pd
import pytest

from walkthrough import columns, keep


def test_the_own_implementations_forecasts_are_kept_for_the_page():
    table = pd.DataFrame({name: [1.0, 2.0] for name in [*columns, "lightgbm"]})
    assert list(keep(table).columns) == columns


def test_a_table_already_rewritten_for_the_official_models_is_refused():
    table = pd.DataFrame({name: [1.0] for name in [*columns, "lightgbm_dayahead"]})
    with pytest.raises(SystemExit, match="official"):
        keep(table)
