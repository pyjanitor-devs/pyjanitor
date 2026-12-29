import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from janitor.functions import jitter  # noqa: F401


@pytest.mark.functions
def test_datatypes_check(dataframe):
    """Test that data types are checked correctly when using jitter."""
    # `scale` should be a numeric value > 0
    with pytest.raises(TypeError):
        assert dataframe.jitter(column_name="a", dest_column_name="a_jitter", scale="x")

    # `random_state` should be an integer or 1-d array
    # (see documentation for np.random.seed)
    with pytest.raises(TypeError):
        assert dataframe.jitter(
            column_name="a",
            dest_column_name="a_jitter",
            scale=1,
            random_state="x",
        )

    # `clip` should only contain numeric values
    with pytest.raises(TypeError):
        assert dataframe.jitter(
            column_name="a",
            dest_column_name="a_jitter",
            scale=1,
            clip=["x", 2],
        )

    # The column to jitter should be numeric
    with pytest.raises(TypeError):
        assert dataframe.jitter(
            column_name="cities", dest_column_name="cities_jitter", scale=1
        )

    # `scale` should be greater than 0
    with pytest.raises(ValueError):
        assert dataframe.jitter(column_name="a", dest_column_name="a_jitter", scale=-5)

    # `clip` should be a size-2 tuple of numeric values
    with pytest.raises(ValueError):
        assert dataframe.jitter(
            column_name="a",
            dest_column_name="a_jitter",
            scale=1,
            clip=[-10, 10, 5],
        )

    # `clip[0]` should be less than `clip[1]`
    with pytest.raises(ValueError):
        assert dataframe.jitter(
            column_name="a", dest_column_name="a_jitter", scale=1, clip=[10, 5]
        )


@pytest.mark.functions
def test_jitter(dataframe):
    """Test that the jitter function executes without error."""
    # Functional test to ensure jitter runs without error
    dataframe.jitter(column_name="a", dest_column_name="a_jitter", scale=1.0)


@pytest.mark.functions
def test_jitter_with_nans(missingdata_df):
    """Test jittering with NaNs.

    This is just an execution test.
    """
    # Functional test to ensure jitter runs without error if NaNs are present
    missingdata_df.jitter(column_name="a", dest_column_name="a_jitter", scale=1.0)


@pytest.mark.functions
def test_jitter_random_state(dataframe):
    """Test jittering with a random seed.

    This is just an execution test.
    """
    # Functional test to ensure jitter runs when setting random seed
    dataframe.jitter(
        column_name="a",
        dest_column_name="a_jitter",
        scale=1.0,
        random_state=77,
    )


@pytest.mark.functions
def test_jitter_clip(dataframe):
    """Test jittering with clipping."""
    # Ensure clip works as intended
    df = dataframe.jitter(
        column_name="a",
        dest_column_name="a_jitter",
        scale=1.0,
        clip=[1.5, 2.5],
    )
    assert (min(df["a_jitter"]) >= 1.5) & (max(df["a_jitter"]) <= 2.5)


@pytest.mark.functions
def test_jitter_results():
    """Test correctness of the jitter function.

    Ensure the mean of the jittered values is approximately
    equal to the mean of the original values (within 10% error),
    and that the standard deviation of the jittered value
    is approximately equal to the `scale` parameter.
    """
    error_tolerance = 0.10  # 10%
    scale = 2.0

    df = pd.DataFrame({"original": [1] * 1000})
    results = df.jitter(
        column_name="original", dest_column_name="jittered", scale=scale
    )
    assert (
        abs(
            (results["jittered"].mean() - results["original"].mean())
            / results["original"].mean()
        )
        <= error_tolerance
    )
    assert abs((results["jittered"].std() - scale) / scale) <= error_tolerance


@pytest.mark.functions
@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_jitter_nullable_dtype(dtype):
    """Test that jitter accepts pandas nullable numeric columns."""
    df = pd.DataFrame({"a": pd.array([3, 4, 5, None], dtype=dtype)})
    expected = pd.DataFrame({"a": [3.0, 4.0, 5.0, np.nan]}).jitter(
        column_name="a", dest_column_name="a_jit", scale=1, random_state=42
    )
    result = df.jitter(
        column_name="a", dest_column_name="a_jit", scale=1, random_state=42
    )
    assert_series_equal(result["a_jit"], expected["a_jit"])


@pytest.mark.functions
@pytest.mark.parametrize("dtype", ["bool", "boolean"])
def test_jitter_boolean_column(dtype):
    """Test that boolean columns, nullable or not, are rejected."""
    df = pd.DataFrame({"a": pd.array([True, False], dtype=dtype)})
    with pytest.raises(TypeError, match="a must be a numeric column"):
        df.jitter(column_name="a", dest_column_name="a_jit", scale=1)
