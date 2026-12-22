import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from janitor.testing_utils.strategies import df_strategy


@pytest.mark.functions
@given(df=df_strategy())
@settings(deadline=None, max_examples=10)
def test_remove_empty(df):
    """This test ensures that there are no columns that are completely null"""
    df = df.remove_empty()
    for col in df.columns:
        assert not pd.isna(df[col]).all()
    for r, d in df.iterrows():
        assert not pd.isna(d).all()


@pytest.mark.functions
def test_index_after_remove_empty():
    """This test ensures that the index is reset correctly"""
    df = pd.DataFrame()
    df["a"] = [1, np.nan, np.nan, 3, np.nan, 6]
    df["b"] = [1, np.nan, 1, 3, np.nan, 6]
    df_nonempty = df.remove_empty()
    assert np.array_equal(
        np.asarray(df_nonempty.index), np.asarray(range(0, len(df_nonempty)))
    )


@pytest.mark.functions
def test_reset_index_false():
    """Test output when reset_index is False"""
    df = pd.DataFrame()
    df["a"] = [1, np.nan, np.nan, 3, np.nan, 6]
    df["b"] = [1, np.nan, 1, 3, np.nan, 6]
    df_nonempty = df.remove_empty(reset_index=False)
    assert np.array_equal(
        df.notna().any(axis=1).to_numpy().nonzero()[0],
        df_nonempty.index.to_numpy(),
    )


@pytest.mark.functions
def test_remove_empty_idempotent_reset_index():
    """A second remove_empty() pass leaves the result unchanged.

    With ``reset_index=True`` (the default), once the empty rows and
    columns have been dropped, running ``remove_empty()`` again should
    return an identical frame. This matters when a notebook cell is
    rerun.
    """
    df = pd.DataFrame(
        {
            "a": [1.0, np.nan, 2.0],
            "b": [3.0, np.nan, 4.0],
            "c": [np.nan, np.nan, np.nan],
        }
    )
    once = df.remove_empty()
    twice = once.remove_empty()
    pd.testing.assert_frame_equal(once, twice)


@pytest.mark.functions
def test_remove_empty_idempotent_reset_index_false():
    """A second remove_empty() pass preserves values and labels.

    With ``reset_index=False`` a second pass should leave both the
    remaining values and the original row labels unchanged.
    """
    df = pd.DataFrame(
        {
            "a": [1.0, np.nan, 2.0],
            "b": [3.0, np.nan, 4.0],
            "c": [np.nan, np.nan, np.nan],
        }
    )
    once = df.remove_empty(reset_index=False)
    twice = once.remove_empty(reset_index=False)
    pd.testing.assert_frame_equal(once, twice)
    # The original row labels (0 and 2) survive the repeat run.
    assert np.array_equal(twice.index.to_numpy(), np.array([0, 2]))
