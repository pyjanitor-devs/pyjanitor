import pandas as pd
import pytest


@pytest.mark.functions
@pytest.mark.parametrize(
    "df, column_name, jointly, excepted",
    [
        (
            pd.DataFrame({"a": [5, 10], "b": [0, 5]}),
            None,
            True,
            pd.DataFrame({"a": [0.5, 1], "b": [0, 0.5]}),
        ),
        (
            pd.DataFrame({"a": [5, 10], "b": [0, 5]}),
            None,
            False,
            pd.DataFrame({"a": [0, 1.0], "b": [0, 1.0]}),
        ),
        (
            pd.DataFrame({"a": [5, 10], "b": [0, 5]}),
            ["a", "b"],
            True,
            pd.DataFrame({"a": [0.5, 1.0], "b": [0, 0.5]}),
        ),
        (
            pd.DataFrame({"a": [5, 10], "b": [0, 5]}),
            ["a", "b"],
            False,
            pd.DataFrame({"a": [0, 1.0], "b": [0, 1.0]}),
        ),
        (
            pd.DataFrame({"a": [5, 10], "b": [0, 5]}),
            pd.Index(["a", "b"]),
            False,
            pd.DataFrame({"a": [0, 1.0], "b": [0, 1.0]}),
        ),
        (
            pd.DataFrame({"a": [5, 10], "b": [0, 5]}),
            pd.Index(["a", "b"]),
            True,
            pd.DataFrame({"a": [0.5, 1], "b": [0, 0.5]}),
        ),
        (
            pd.DataFrame({"a": [5, 10], "b": [0, 5]}),
            "a",
            True,
            pd.DataFrame({"a": [0, 1.0], "b": [0, 5]}),
        ),
        (
            pd.DataFrame({"a": [5, 10], "b": [0, 5]}),
            "a",
            False,
            pd.DataFrame({"a": [0, 1.0], "b": [0, 5]}),
        ),
        (
            pd.DataFrame({1: [5, 10], "b": [0, 5]}),
            1,
            True,
            pd.DataFrame({1: [0, 1.0], "b": [0, 5]}),
        ),
        (
            pd.DataFrame({1: [5, 10], "b": [0, 5]}),
            1,
            False,
            pd.DataFrame({1: [0, 1.0], "b": [0, 5]}),
        ),
    ],
)
def test_min_max_scale_column_name_type(df, column_name, jointly, excepted):
    """Test min-max scaling with different column name types."""
    result = df.min_max_scale(column_name=column_name, jointly=jointly)
    assert result.equals(excepted)


@pytest.mark.functions
def test_min_max_scale_custom_new_min_max(dataframe):
    """Test min-max scaling with custom minimum and maximum values."""
    df = dataframe.min_max_scale(column_name="a", feature_range=(1, 2))
    assert df["a"].min() == 1
    assert df["a"].max() == 2


@pytest.mark.functions
@pytest.mark.parametrize(
    "feature_range",
    [
        range(2),
        (1, 2, 3),
        ("1", 2),
        [1, "2"],
        ["1", "2"],
        [2, 1],
    ],
)
def test_min_max_new_min_max_errors(dataframe, feature_range):
    """Test errors for invalid feature ranges."""
    with pytest.raises(ValueError):
        dataframe.min_max_scale(feature_range=feature_range)


@pytest.mark.functions
@pytest.mark.parametrize(
    "feature_range, expected",
    [
        ((0, 1), 0),
        ((2, 10), 2),
    ],
)
def test_min_max_scale_constant_column(feature_range, expected):
    """Test scaling of columns containing constant values."""
    df = pd.DataFrame({"a": [5, 5, 5]})
    result = df.min_max_scale(feature_range=feature_range)

    assert result["a"].tolist() == [expected, expected, expected]
    assert result["a"].notna().all()


@pytest.mark.functions
def test_min_max_scale_constant_selected_column():
    """Test scaling a selected column containing constant values."""
    df = pd.DataFrame({"a": [5, 5, 5], "b": [1, 2, 3]})

    result = df.min_max_scale(column_name="a", feature_range=(0, 1))

    assert result["a"].tolist() == [0, 0, 0]
    assert result["b"].tolist() == [1, 2, 3]
