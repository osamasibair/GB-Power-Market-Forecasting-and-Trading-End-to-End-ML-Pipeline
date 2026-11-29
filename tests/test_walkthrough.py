import pytest

from walkthrough import walkthrough


def test_the_walkthrough_says_it_needs_rebuilding_for_the_published_patchtst():
    with pytest.raises(SystemExit, match="published PatchTST"):
        walkthrough(None, None, None)
