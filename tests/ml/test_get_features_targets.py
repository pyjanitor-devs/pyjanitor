import pandas as pd
import pytest
from hypothesis import given, settings
from pandas.testing import assert_frame_equal, assert_series_equal

import janitor.ml  # noqa: F401
from janitor.testing_utils.strategies import df_strategy


@pytest.mark.ml
@given(df=df_strategy())
@settings(deadline=None, max_examples=10)
def test_get_features_targets(df):
    """Test one column returned as target and rest as features."""
    X, y = df.clean_names().get_features_targets(target_column_names="bell_chart")
    assert X.shape[1] == 4
    assert len(y.shape) == 1


@pytest.mark.ml
@given(df=df_strategy())
@settings(deadline=None, max_examples=10)
def test_get_features_targets_multi_features(df):
    """Test one column returned as target and two as features."""
    X, y = df.clean_names().get_features_targets(
        feature_column_names=["animals@#$%^", "cities"],
        target_column_names="bell_chart",
    )
    assert X.shape[1] == 2
    assert len(y.shape) == 1


@pytest.mark.ml
@given(df=df_strategy())
@settings(deadline=None, max_examples=10)
def test_get_features_target_multi_columns(df):
    """Test two columns returned as target and rest as features."""
    X, y = df.clean_names().get_features_targets(
        target_column_names=["a", "bell_chart"]
    )
    assert X.shape[1] == 3
    assert y.shape[1] == 2


@pytest.mark.ml
def test_get_features_targets_tuples():
    """Test that tuples of column names work like lists."""
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6], "d": [7, 8]})

    X, y = df.get_features_targets(target_column_names=("a", "c"))
    assert_frame_equal(X, df[["b", "d"]])
    assert_frame_equal(y, df[["a", "c"]])

    X, y = df.get_features_targets("a", feature_column_names=("b", "c"))
    assert_frame_equal(X, df[["b", "c"]])
    assert_series_equal(y, df["a"])


@pytest.mark.ml
def test_get_features_targets_multiindex_columns():
    """Test that a target named by a tuple is not one of the features."""
    columns = pd.MultiIndex.from_tuples([("x", "a"), ("x", "b"), ("y", "a")])
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=columns)

    X, y = df.get_features_targets(target_column_names=("y", "a"))
    assert_frame_equal(X, df[[("x", "a"), ("x", "b")]])
    assert_series_equal(y, df[("y", "a")])
