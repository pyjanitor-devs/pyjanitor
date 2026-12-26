from random import randint

import pandas as pd
import pytest

import janitor  # noqa: F401
import janitor.timeseries  # noqa: F401
from janitor.errors import JanitorError


@pytest.fixture
def timeseries_dataframe() -> pd.DataFrame:
    """
    Returns a time series dataframe
    """
    ts_index = pd.date_range("1/1/2019", periods=1000, freq="1h")
    v1 = [randint(1, 2000) for i in range(1000)]
    test_df = pd.DataFrame({"v1": v1}, index=ts_index)
    return test_df


# NOTE: The tests possibly can be merged back together later
# if they are parametrized properly.
# NOTE: These tests use `df.equals(other_df)`,
# because the desired `pd.assert_frame_equal(df, other_df)`
# constantly failed on the CI systems.
# It's a task for later to fix.


@pytest.mark.timeseries
def test_sort_timestamps_monotonically(timeseries_dataframe):
    """Test sort_timestamps_monotonically for ascending order"""
    df = timeseries_dataframe.shuffle(reset_index=False).sort_timestamps_monotonically()
    assert df.equals(timeseries_dataframe)


@pytest.mark.timeseries
def test_sort_timestamps_monotonically_decreasing(timeseries_dataframe):
    """Test sort_timestamps_monotonically for descending order"""
    df2 = timeseries_dataframe.sort_index(ascending=False)
    df3 = df2.sort_timestamps_monotonically("decreasing")
    assert df3.equals(df2)


@pytest.mark.timeseries
def test_sort_timestamps_monotonically_strict(timeseries_dataframe):
    """Test sort_timestamps_monotonically for index duplication handling"""
    df = timeseries_dataframe.shuffle(reset_index=False)
    random_number = df.index[randint(0, len(timeseries_dataframe) - 1)]
    df = pd.concat([df, df.loc[[random_number], :]]).sort_timestamps_monotonically(
        direction="increasing", strict=True
    )
    assert df.equals(timeseries_dataframe)


@pytest.mark.timeseries
@pytest.mark.parametrize("direction", ["ascending", "Increasing", ""])
def test_sort_timestamps_monotonically_unknown_direction(
    timeseries_dataframe, direction
):
    """Test that an unknown direction raises instead of sorting in reverse"""
    expected_error_msg = (
        f"Unrecognized direction: '{direction}'. "
        "Must be one of: ['increasing', 'decreasing']."
    )

    with pytest.raises(JanitorError) as error_info:
        timeseries_dataframe.sort_timestamps_monotonically(direction=direction)

    assert str(error_info.value) == expected_error_msg
