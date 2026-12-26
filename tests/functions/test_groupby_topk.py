import pandas as pd
import pytest
from pandas.testing import assert_frame_equal


@pytest.fixture
def df():
    """fixture for groupby_topk"""
    return pd.DataFrame(
        [
            {"age": 22, "major": "science", "ID": 145, "result": "pass"},
            {"age": 20, "major": "history", "ID": 322, "result": "fail"},
            {"age": 23, "major": "history", "ID": 321, "result": "pass"},
            {"age": 21, "major": "law", "ID": 49, "result": "fail"},
            {"age": 19, "major": "mathematics", "ID": 224, "result": "pass"},
            {"age": 20, "major": "science", "ID": 132, "result": "pass"},
        ]
    )


def test_dtype_by(df):
    """Check dtype for by."""
    with pytest.raises(TypeError):
        df.groupby_topk(by={"result"}, column="age", k=2)


def test_ascending_groupby_k_2(df):
    """Test ascending group by, k=2"""
    expected = (
        df.groupby("result", sort=False)[["age", "major", "ID"]]
        .apply(lambda d: d.sort_values("age").head(2))
        .reset_index("result")
        .sort_index(axis="columns")
    )
    assert_frame_equal(
        df.groupby_topk("result", "age", 2, ignore_index=False).sort_index(
            axis="columns"
        ),
        expected,
    )


def test_ascending_groupby_non_numeric(df):
    """Test output for non-numeric column"""
    expected = (
        df.groupby("result", sort=False)[["age", "major", "ID"]]
        .apply(lambda d: d.sort_values("major").head(2))
        .reset_index("result")
        .sort_index(axis="columns")
    )
    assert_frame_equal(
        df.groupby_topk("result", "major", 2, ignore_index=False).sort_index(
            axis="columns"
        ),
        expected,
    )


def test_descending_groupby_k_3(df):
    """Test descending group by, k=3"""
    expected = (
        df.groupby("result", sort=False)[["age", "major", "ID"]]
        .apply(lambda d: d.sort_values("age", ascending=False).head(3))
        .reset_index("result")
        .reset_index(drop=True)
        .sort_index(axis="columns")
    )
    assert_frame_equal(
        df.groupby_topk("result", "age", 3, ascending=False).sort_index(axis="columns"),
        expected,
    )


def test_wrong_groupby_column_name(df):
    """Raise Value Error if wrong groupby column name is provided."""
    with pytest.raises(ValueError, match="RESULT not present in dataframe columns!"):
        df.groupby_topk("RESULT", "age", 3)


def test_wrong_sort_column_name(df):
    """Raise Value Error if wrong sort column name is provided."""
    with pytest.raises(ValueError, match="Age not present in dataframe columns!"):
        df.groupby_topk("result", "Age", 3)


def test_negative_k(df):
    """Raises Value Error if k is less than 1 (negative or 0)."""
    with pytest.raises(
        ValueError,
        match="Numbers of rows per group.+",
    ):
        df.groupby_topk("result", "age", -2)


@pytest.mark.xfail(reason="sort_value_kwargs parameter deprecated.")
def test_inplace(df):
    """Raise Key Error if inplace is True in sort_values_kwargs"""
    with pytest.raises(KeyError):
        df.groupby_topk("result", "age", 1, {"inplace": True})


@pytest.mark.functions
@pytest.mark.parametrize("ignore_index", [True, False])
def test_duplicate_index_labels_numeric(ignore_index):
    """Duplicate index labels should not select extra rows for numeric columns."""
    df = pd.DataFrame(
        {"g": ["a", "a", "b", "b"], "v": [3, 1, 2, 5]},
        index=[0, 0, 1, 1],
    )
    original_index = df.index.copy()
    result = df.groupby_topk("g", "v", k=1, ignore_index=ignore_index)

    expected_index = pd.RangeIndex(2) if ignore_index else pd.Index([0, 1])
    expected = pd.DataFrame({"g": ["a", "b"], "v": [1, 2]}, index=expected_index)
    assert_frame_equal(result, expected)
    assert df.index.equals(original_index)


@pytest.mark.functions
@pytest.mark.parametrize("ignore_index", [True, False])
def test_duplicate_index_labels_non_numeric(ignore_index):
    """Duplicate index labels should not select extra rows for non-numeric columns."""
    df = pd.DataFrame(
        {"g": ["a", "a", "b", "b"], "v": ["z", "y", "x", "w"]},
        index=[0, 0, 1, 1],
    )
    result = df.groupby_topk("g", "v", k=1, ignore_index=ignore_index)

    expected_index = pd.RangeIndex(2) if ignore_index else pd.Index([0, 1])
    expected = pd.DataFrame({"g": ["a", "b"], "v": ["y", "w"]}, index=expected_index)
    assert_frame_equal(result, expected)


@pytest.mark.functions
def test_duplicate_index_labels_multiple_selected():
    """Multiple selected rows sharing an index label should appear once each."""
    df = pd.DataFrame(
        {"g": ["a", "a", "a"], "v": [3, 1, 2]},
        index=[0, 0, 0],
    )
    result = df.groupby_topk("g", "v", k=2, ignore_index=False)
    expected = pd.DataFrame({"g": ["a", "a"], "v": [1, 2]}, index=[0, 0])
    assert_frame_equal(result, expected)


@pytest.mark.functions
@pytest.mark.parametrize(
    "values,expected_values,expected_labels",
    [
        ([3, 1, 2, 5], [1, 2], [("y", 0), ("x", 1)]),
        (["z", "y", "x", "w"], ["y", "w"], [("y", 0), ("y", 1)]),
    ],
)
@pytest.mark.parametrize("ignore_index", [True, False])
def test_multiindex_rows(values, expected_values, expected_labels, ignore_index):
    """Row MultiIndex should preserve all levels when ignore_index=False."""
    index = pd.MultiIndex.from_tuples(
        [("x", 0), ("y", 0), ("x", 1), ("y", 1)],
        names=["l1", "l2"],
    )
    df = pd.DataFrame({"g": ["a", "a", "b", "b"], "v": values}, index=index)
    result = df.groupby_topk("g", "v", k=1, ignore_index=ignore_index)

    expected_index = (
        pd.RangeIndex(2)
        if ignore_index
        else pd.MultiIndex.from_tuples(expected_labels, names=["l1", "l2"])
    )
    expected = pd.DataFrame(
        {"g": ["a", "b"], "v": expected_values},
        index=expected_index,
    )
    assert_frame_equal(result, expected)


@pytest.mark.functions
def test_multiindex_rows_multiple_by_columns():
    """Multiple grouping columns with a MultiIndex row index should work."""
    index = pd.MultiIndex.from_tuples(
        [("x", 0), ("y", 0), ("x", 1), ("y", 1)],
        names=["l1", "l2"],
    )
    df = pd.DataFrame(
        {"g1": ["a", "a", "b", "b"], "g2": [1, 1, 2, 2], "v": [3, 1, 2, 5]},
        index=index,
    )
    result = df.groupby_topk(["g1", "g2"], "v", k=1, ignore_index=False)
    expected = pd.DataFrame(
        {"g1": ["a", "b"], "g2": [1, 2], "v": [1, 2]},
        index=pd.MultiIndex.from_tuples([("y", 0), ("x", 1)], names=["l1", "l2"]),
    )
    assert_frame_equal(result, expected)
