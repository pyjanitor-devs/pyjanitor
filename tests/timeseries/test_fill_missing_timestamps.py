from random import randint

import pandas as pd
import pytest

from janitor.timeseries import _get_missing_timestamps, fill_missing_timestamps


# Random data for testing
@pytest.fixture
def timeseries_dataframe() -> pd.DataFrame:
    """
    Returns a time series dataframe
    """
    ts_index = pd.date_range("1/1/2019", periods=1000, freq="1h")
    v1 = [randint(1, 2000) for i in range(1000)]
    test_df = pd.DataFrame({"v1": v1}, index=ts_index)
    return test_df


@pytest.mark.timeseries
def test_fill_missing_timestamps(timeseries_dataframe):
    """Test that filling missing timestamps works as expected."""
    # Remove random row from the data frame
    random_number = randint(1, len(timeseries_dataframe))
    df1 = timeseries_dataframe.drop(timeseries_dataframe.index[random_number])

    # Fill missing timestamps
    # fix for GH#1184 is to use the start and end from
    # timeseries_dataframe
    # imagine that the last row of df1 is removed, or the first entry
    # the length check in the assert line will fail
    result = fill_missing_timestamps(
        df1,
        frequency="1h",
        first_time_stamp=timeseries_dataframe.index.min(),
        last_time_stamp=timeseries_dataframe.index.max(),
    )

    # Testing if the missing timestamp has been filled
    assert len(result) == len(timeseries_dataframe)

    # Testing if indices are exactly the same after filling
    original_index = timeseries_dataframe.index
    new_index = result.index
    delta = original_index.difference(new_index)

    assert delta.empty is True


@pytest.mark.timeseries
def test__get_missing_timestamps(timeseries_dataframe):
    """Test utility function for identifying the missing timestamps."""
    from random import sample

    timeseries_dataframe.index.freq = None
    timestamps_to_drop = sample(timeseries_dataframe.index.tolist(), 3)
    df = timeseries_dataframe.drop(index=timestamps_to_drop)
    missing_timestamps = _get_missing_timestamps(
        df,
        frequency="1h",
        first_time_stamp=timeseries_dataframe.index.min(),
        last_time_stamp=timeseries_dataframe.index.max(),
    )
    assert set(missing_timestamps.index) == set(timestamps_to_drop)


@pytest.mark.timeseries
@pytest.mark.parametrize(
    "index, frequency",
    [
        (["2020-01-01 00:00", "2020-01-01 00:30", "2020-01-01 01:00"], "1h"),
        (["2020-01-01 00:00", "2020-01-01 00:30", "2020-01-01 02:00"], "1h"),
        (["2024-01-01", "2024-01-08", "2024-01-22"], "W"),
        (["2024-01-15", "2024-02-01", "2024-03-01"], "MS"),
    ],
)
def test_fill_missing_timestamps_off_grid_raises(index, frequency):
    """Test that timestamps off the frequency grid raise instead of vanishing."""
    df = pd.DataFrame({"v1": [1, 2, 3]}, index=pd.to_datetime(index))
    with pytest.raises(ValueError, match="not on the"):
        fill_missing_timestamps(df, frequency)


@pytest.mark.timeseries
def test_fill_missing_timestamps_off_grid_outside_bounds():
    """Test that rows outside the given bounds do not raise."""
    index = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 03:30"])
    df = pd.DataFrame({"v1": [1, 2, 3]}, index=index)
    result = fill_missing_timestamps(
        df, "1h", last_time_stamp=pd.Timestamp("2020-01-01 02:00")
    )
    assert len(result) == 3


@pytest.mark.timeseries
def test_fill_missing_timestamps_off_grid_inside_given_bounds():
    """Test that bounds do not disable the grid check."""
    index = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:30", "2020-01-01 02:00"])
    df = pd.DataFrame({"v1": [1, 2, 3]}, index=index)
    with pytest.raises(ValueError, match="not on the"):
        fill_missing_timestamps(
            df,
            "1h",
            first_time_stamp=pd.Timestamp("2020-01-01 00:00"),
            last_time_stamp=pd.Timestamp("2020-01-01 02:00"),
        )


@pytest.mark.timeseries
@pytest.mark.parametrize(
    "index, frequency, grid_start",
    [
        (["2024-01-01", "2024-01-08"], "W", "2024-01-07"),
        (["2024-01-01", "2024-02-01"], "ME", "2024-01-31"),
        (["2024-01-15", "2024-02-01"], "MS", "2024-02-01"),
    ],
)
def test_fill_missing_timestamps_off_grid_message_names_grid_start(
    index, frequency, grid_start
):
    """Test that the message names a start date that lies on the grid."""
    df = pd.DataFrame({"v1": [1, 2]}, index=pd.to_datetime(index))
    with pytest.raises(ValueError, match=f"grid starts at {grid_start}"):
        fill_missing_timestamps(df, frequency)


@pytest.mark.timeseries
def test_fill_missing_timestamps_off_grid_counts_rows():
    """Test that duplicated off-grid timestamps are counted per row."""
    index = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:30", "2020-01-01 00:30"])
    df = pd.DataFrame({"v1": [1, 2, 3]}, index=index)
    with pytest.raises(ValueError, match=r"^2 index timestamp\(s\)"):
        fill_missing_timestamps(df, "1h")


@pytest.mark.timeseries
def test__get_missing_timestamps_off_grid_raises():
    """Test that _get_missing_timestamps raises on off-grid input."""
    index = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:30"])
    df = pd.DataFrame({"v1": [1, 2]}, index=index)
    with pytest.raises(ValueError, match="not on the"):
        _get_missing_timestamps(df, "1h")


@pytest.mark.timeseries
def test_fill_missing_timestamps_off_grid_fixed_frequency_anchor():
    """Test that a fixed frequency anchors the grid at the first timestamp."""
    index = pd.to_datetime(["2020-01-01 00:30", "2020-01-01 02:30"])
    df = pd.DataFrame({"v1": [1, 2]}, index=index)
    result = fill_missing_timestamps(df, "1h")
    assert list(result.index) == list(
        pd.date_range("2020-01-01 00:30", periods=3, freq="1h")
    )


@pytest.mark.timeseries
def test_fill_missing_timestamps_off_grid_message_remedies():
    """Test that each remedy named in the message makes the call succeed."""
    hourly = pd.DataFrame(
        {"v1": [1, 2, 3]},
        index=pd.to_datetime(
            ["2020-01-01 00:00", "2020-01-01 00:30", "2020-01-01 02:00"]
        ),
    )
    with pytest.raises(ValueError) as excinfo:
        fill_missing_timestamps(hourly, "1h")
    message = str(excinfo.value)
    assert "DataFrame.resample('1h')" in message
    assert ".first()" in message
    assert ".mean()" in message
    assert "floor" not in message

    # remedy 1: resample with each named aggregation
    for aggregation in ("first", "mean"):
        resampled = getattr(hourly.resample("1h"), aggregation)()
        result = fill_missing_timestamps(resampled, "1h")
        assert list(result.index) == list(
            pd.date_range("2020-01-01 00:00", periods=3, freq="1h")
        )

    # remedy 2: pass a frequency whose grid contains the index
    weekly = pd.DataFrame(
        {"v1": [1, 2, 3]},
        index=pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-22"]),
    )
    with pytest.raises(ValueError, match="'W-MON'"):
        fill_missing_timestamps(weekly, "W")
    result = fill_missing_timestamps(weekly, "W-MON")
    assert len(result) == 4
    assert result["v1"].notna().sum() == 3
