import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal


@pytest.fixture
def df():
    "Base DataFrame fixture"
    return pd.DataFrame({"a": [1, np.nan, 3], "b": [2, 3, 1], "c": [2, np.nan, 9]})


@pytest.mark.xfail(reason="column_names is a variable args")
def test_wrong_type_column_names(df):
    """Raise Error if wrong type is provided for `column_names`."""
    with pytest.raises(TypeError):
        df.coalesce("a", "b")


def test_wrong_type_target_column_name(df):
    """Raise TypeError if wrong type is provided for `target_column_name`."""
    with pytest.raises(TypeError):
        df.coalesce("a", "b", target_column_name=["new_name"])


def test_wrong_type_default_value(df):
    """Raise TypeError if wrong type is provided for `default_value`."""
    with pytest.raises(TypeError):
        df.coalesce("a", "b", target_column_name="new_name", default_value=[1, 2, 3])

    with pytest.raises(TypeError):
        df.coalesce("a", "b", target_column_name="new_name", default_value={})


def test_len_column_names_less_than_2(df):
    """Raise Error if column_names length is less than 2."""
    with pytest.raises(ValueError):
        df.coalesce("a")


def test_empty_column_names(df):
    """Return dataframe if `column_names` is empty."""
    assert_frame_equal(df.coalesce(), df)


@pytest.mark.functions
def test_coalesce_without_target(df):
    """Test output if `target_column_name` is not provided."""
    result = df.coalesce("a", "b", "c")
    expected_output = df.assign(a=df["a"].combine_first(df["b"].combine_first(df["c"])))
    assert_frame_equal(result, expected_output)


@pytest.mark.functions
def test_coalesce_without_delete():
    """Test output if nulls remain and `default_value` is provided."""
    df = pd.DataFrame({"s1": [np.nan, np.nan, 6, 9, 9], "s2": [np.nan, 8, 7, 9, 9]})
    expected = df.assign(s3=df.s1.combine_first(df.s2).fillna(0))
    result = df.coalesce("s1", "s2", target_column_name="s3", default_value=0)
    assert_frame_equal(result, expected)


@pytest.mark.functions
@pytest.mark.parametrize(
    "index",
    [
        [0, 1, 2],
        [2, 0, 1],
        [10, 20, 30],
        ["x", "y", "z"],
        [0, 0, 1],
        pd.MultiIndex.from_tuples([("x", 1), ("x", 2), ("y", 1)]),
        pd.date_range("2024-01-01", periods=3),
    ],
)
def test_coalesce_nullable_integers_any_index(index):
    """The index does not matter if a row is missing in every column."""
    df = pd.DataFrame(
        {"a": [1, None, None], "b": [None, 8, None]}, index=index, dtype="Int64"
    )
    expected = df.assign(a=pd.array([1, 8, None], dtype="Int64"))
    assert_frame_equal(df.coalesce("a", "b"), expected)


def test_coalesce_duplicate_columns():
    """
    Test output on duplicate columns.
    """
    df = pd.DataFrame(
        np.array([[1.0, 2.0, 2.0], [np.nan, 3.0, np.nan], [3.0, 1.0, 9.0]]),
        columns=["a", "a", "c"],
    )

    expected = pd.DataFrame(
        np.array([[1.0, 2.0, 2.0], [3, 3.0, np.nan], [3.0, 1.0, 9.0]]),
        columns=["a", "a", "c"],
    )

    actual = df.coalesce("a")

    assert_frame_equal(expected, actual)


@pytest.mark.functions
def test_coalesce_mixed_type_column_labels():
    """A string label is found next to an integer label."""
    df = pd.DataFrame({"a": [1.0, np.nan], 0: [2.0, 3.0]})
    expected = pd.DataFrame({"a": [1.0, 3.0], 0: [2.0, 3.0]})

    assert_frame_equal(df.coalesce("a", 0), expected)


@pytest.mark.functions
def test_coalesce_mixed_type_column_labels_missing():
    """A missing string label next to an integer label raises KeyError."""
    df = pd.DataFrame({"a": [1.0, np.nan], 0: [2.0, 3.0]})

    with pytest.raises(KeyError, match="No match was returned"):
        df.coalesce("b", 0)


@pytest.mark.functions
def test_coalesce_idempotent():
    """Repeated calls to coalesce should return the same result."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [2.0, 4.0, np.nan]})
    once = df.coalesce("a", "b")
    twice = once.coalesce("a", "b")
    assert_frame_equal(once, twice)


@pytest.mark.functions
def test_coalesce_target_column_idempotent():
    """Repeated calls with target_column_name should be idempotent."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [2.0, 4.0, np.nan]})
    once = df.coalesce("a", "b", target_column_name="merged")
    twice = once.coalesce("a", "b", target_column_name="merged")
    assert_frame_equal(once, twice)


@pytest.mark.functions
def test_coalesce_mixed_type_column_labels_idempotent():
    """Repeated calls with mixed-type column labels should be idempotent."""
    df = pd.DataFrame({"a": [1.0, np.nan], 0: [2.0, 3.0]})
    once = df.coalesce("a", 0)
    twice = once.coalesce("a", 0)
    assert_frame_equal(once, twice)
