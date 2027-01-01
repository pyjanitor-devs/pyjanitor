"""Time series-specific data cleaning functions."""

import itertools
from typing import Dict, Union

import pandas as pd
import pandas_flavor as pf

from .errors import JanitorError
from .utils import check, refactored_function


@pf.register_dataframe_method
@refactored_function(
    message=(
        "This function will be deprecated in a 1.x release. "
        "Please use `pd.DataFrame.asfreq` or `pd.DataFrame.reindex` "
        "with `pd.date_range` instead."
    )
)
def fill_missing_timestamps(
    df: pd.DataFrame,
    frequency: str,
    first_time_stamp: pd.Timestamp = None,
    last_time_stamp: pd.Timestamp = None,
) -> pd.DataFrame:
    """

    !!!warning

        This function will be deprecated in a 1.x release;
        use `pd.DataFrame.asfreq` or `pd.DataFrame.reindex` with
        `pd.date_range` instead. See the examples below.

    Fills a DataFrame with missing timestamps based on a defined frequency.

    If timestamps are missing, this function will re-index the DataFrame.
    If timestamps are not missing, then the function will return the DataFrame
    unmodified. The index between the bounds must lie on the frequency grid.
    Fixed frequencies such as `"h"` anchor the grid at the first timestamp,
    so an index of 00:30 and 01:30 lies on the grid. Anchored frequencies
    such as `"W"` or `"MS"` use calendar dates.

    Examples:
        Functional usage

        >>> import pandas as pd
        >>> import janitor.timeseries
        >>> df = janitor.timeseries.fill_missing_timestamps(
        ...     df=pd.DataFrame(...),
        ...     frequency="1h",
        ... )  # doctest: +SKIP

        Method chaining example:

        >>> import pandas as pd
        >>> import janitor.timeseries
        >>> df = pd.DataFrame(...).fill_missing_timestamps(
        ...     frequency="1h"
        ... )  # doctest: +SKIP

        The same result in plain pandas, which is what to use going forward.

        >>> index = pd.to_datetime(
        ...     ["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 04:00"]
        ... )
        >>> df = pd.DataFrame({"v": [1.0, 2.0, 3.0]}, index=index)

        With no bounds, `asfreq` fills the gaps between the first
        and last timestamp:

        >>> df.asfreq("1h")
                               v
        2020-01-01 00:00:00  1.0
        2020-01-01 01:00:00  2.0
        2020-01-01 02:00:00  NaN
        2020-01-01 03:00:00  NaN
        2020-01-01 04:00:00  3.0

        `first_time_stamp` and `last_time_stamp` map to `pd.date_range`
        and `reindex`; this is also the only case `asfreq` cannot cover:

        >>> grid = pd.date_range("2019-12-31 23:00", "2020-01-01 05:00", freq="1h")
        >>> df.reindex(grid)
                               v
        2019-12-31 23:00:00  NaN
        2020-01-01 00:00:00  1.0
        2020-01-01 01:00:00  2.0
        2020-01-01 02:00:00  NaN
        2020-01-01 03:00:00  NaN
        2020-01-01 04:00:00  3.0
        2020-01-01 05:00:00  NaN

        To list only the missing timestamps:

        >>> df.asfreq("1h").index.difference(df.index).strftime("%H:%M").tolist()
        ['02:00', '03:00']

    !!!note

        This function raises a `ValueError` if an index timestamp between
        the bounds is not on the frequency grid. `asfreq` and `reindex` do
        not check this: they drop such rows silently, as they do for any
        timestamp outside the bounds. To keep the check, compare the index
        with the grid before you reindex:

        >>> grid = pd.date_range(df.index.min(), df.index.max(), freq="1h")
        >>> bool(df.index.difference(grid).empty)
        True

        `DataFrame.resample` snaps off-grid timestamps to the grid instead,
        but it needs an aggregation.

        This function drops the name of the index, because it reindexes
        onto a fresh `pd.date_range`. `asfreq` keeps the name. With
        `reindex`, pass `name=df.index.name` to `pd.date_range` to keep it.

    Args:
        df: DataFrame which needs to be tested for missing timestamps
        frequency: Sampling frequency of the data.
            Acceptable frequency strings are available
            [here](https://pandas.pydata.org/docs/user_guide/timeseries.html#timeseries-offset-aliases).
            Check offset aliases under time series in user guide
        first_time_stamp: Timestamp expected to start from;
            defaults to `None`. If no input is provided, assumes the
            minimum value in `time_series`.
        last_time_stamp: Timestamp expected to end with; defaults to `None`.
            If no input is provided, assumes the maximum value in
            `time_series`.

    Returns:
        DataFrame that has a complete set of contiguous datetimes.

    Raises:
        ValueError: If a timestamp of the index between `first_time_stamp`
            and `last_time_stamp` is not on the frequency grid.
    """
    return _fill_missing_timestamps(df, frequency, first_time_stamp, last_time_stamp)


def _fill_missing_timestamps(
    df: pd.DataFrame,
    frequency: str,
    first_time_stamp: pd.Timestamp = None,
    last_time_stamp: pd.Timestamp = None,
) -> pd.DataFrame:
    """Implementation of `fill_missing_timestamps`, without the warning."""
    # Check all the inputs are the correct data type
    check("frequency", frequency, [str])
    check("first_time_stamp", first_time_stamp, [pd.Timestamp, type(None)])
    check("last_time_stamp", last_time_stamp, [pd.Timestamp, type(None)])

    if first_time_stamp is None:
        first_time_stamp = df.index.min()
    if last_time_stamp is None:
        last_time_stamp = df.index.max()

    # Generate expected timestamps
    expected_timestamps = pd.date_range(
        start=first_time_stamp, end=last_time_stamp, freq=frequency
    )

    # reindex drops rows that are not on the grid
    in_range = df.index[(df.index >= first_time_stamp) & (df.index <= last_time_stamp)]
    off_grid = in_range.difference(expected_timestamps)
    if not off_grid.empty:
        n_rows = int(in_range.isin(off_grid).sum())
        grid_start = pd.date_range(start=first_time_stamp, periods=1, freq=frequency)[0]
        raise ValueError(
            f"{n_rows} index timestamp(s) between {first_time_stamp} "
            f"and {last_time_stamp} are not on the {frequency!r} grid, for "
            f"example {off_grid[0]}. The grid starts at {grid_start}. Align "
            f"the index first with `DataFrame.resample({frequency!r})` and an "
            "aggregation such as `.first()` or `.mean()`, or pass a "
            "frequency whose grid contains the index, such as 'W-MON' for "
            "Monday dates."
        )

    return df.reindex(expected_timestamps)


def _get_missing_timestamps(
    df: pd.DataFrame,
    frequency: str,
    first_time_stamp: pd.Timestamp = None,
    last_time_stamp: pd.Timestamp = None,
) -> pd.DataFrame:
    """Return the timestamps that are missing in a DataFrame.

    This function takes in a DataFrame, and checks its index
    against a DataFrame that contains the expected timestamps.
    Here, we assume that the expected timestamps are going to be
    of a larger size than the timestamps available in the input
    DataFrame `df`.

    If there are any missing timestamps in the input DataFrame,
    this function will return those missing timestamps from the
    expected DataFrame.

    Raises:
        ValueError: If `fill_missing_timestamps` finds an index timestamp
            between the bounds that is not on the frequency grid.
    """
    expected_df = _fill_missing_timestamps(
        df, frequency, first_time_stamp, last_time_stamp
    )

    missing_timestamps = expected_df.index.difference(df.index)

    return expected_df.loc[missing_timestamps]


@pf.register_dataframe_method
def sort_timestamps_monotonically(
    df: pd.DataFrame, direction: str = "increasing", strict: bool = False
) -> pd.DataFrame:
    """Sort DataFrame such that index is monotonic.

    If timestamps are monotonic, this function will return
    the DataFrame unmodified. If timestamps are not monotonic,
    then the function will sort the DataFrame.

    Examples:
        Functional usage

        >>> import pandas as pd
        >>> import janitor.timeseries
        >>> df = janitor.timeseries.sort_timestamps_monotonically(
        ...     df=pd.DataFrame(...),
        ...     direction="increasing",
        ... )  # doctest: +SKIP

        Method chaining example:

        >>> import pandas as pd
        >>> import janitor.timeseries
        >>> df = pd.DataFrame(...).sort_timestamps_monotonically(
        ...     direction="increasing"
        ... )  # doctest: +SKIP

    Args:
        df: DataFrame which needs to be tested for monotonicity.
        direction: Type of monotonicity desired.
            Acceptable arguments are `'increasing'` or `'decreasing'`.
        strict: Flag to enable/disable strict monotonicity.
            If set to `True`, will remove duplicates in the index
            by retaining first occurrence of value in index.
            If set to `False`, will not test for duplicates in the index.

    Returns:
        DataFrame that has monotonically increasing (or decreasing)
            timestamps.
    """
    # Check all the inputs are the correct data type
    check("df", df, [pd.DataFrame])
    check("direction", direction, [str])
    check("strict", strict, [bool])

    # Remove duplicates if requested
    if strict:
        df = df[~df.index.duplicated(keep="first")]

    # Sort timestamps
    if direction == "increasing":
        df = df.sort_index()
    else:
        df = df.sort_index(ascending=False)

    # Return the DataFrame
    return df


def _flag_jumps_single_col(
    df: pd.DataFrame,
    col: str,
    scale: str,
    direction: str,
    threshold: Union[int, float],
) -> pd.Series:
    """
    Creates a boolean column that flags whether or not the change
    between consecutive rows in the provided DataFrame column exceeds a
    provided threshold.

    Comparisons are always performed utilizing a GREATER THAN
    threshold check. Thus, flags correspond to values that EXCEED
    the provided threshold.

    The method used to create consecutive row comparisons is set by the
    `scale` argument. A `scale=absolute` corresponds to a difference
    method (`.diff()`) and a `scale=percentage` corresponds to a
    percentage change methods (`pct_change()`).

    A `direction` argument is used to determine how to handle the sign
    of the difference or percentage change methods.
    A `direction=increasing` will only consider consecutive rows that
    are increasing in value and exceeding the provided threshold.
    A `direction=decreasing` will only consider consecutive rows that
    are decreasing in value and exceeding the provided threshold.
    If `direction=any`, the absolute value is taken for both the
    difference method and the percentage change methods and the sign
    between consecutive rows is ignored.
    """
    check("scale", scale, [str])
    check("direction", direction, [str])
    check("threshold", threshold, [int, float])

    scale_types = ["absolute", "percentage"]
    if scale not in scale_types:
        raise JanitorError(
            f"Unrecognized scale: '{scale}'. Must be one of: {scale_types}."
        )

    direction_types = ["increasing", "decreasing", "any"]
    if direction not in direction_types:
        raise JanitorError(
            f"Unrecognized direction: '{direction}'. Must be one of: {direction_types}."
        )

    if threshold < 0:
        raise JanitorError(
            f"Unrecognized threshold: {threshold}. "
            "This value must be >= 0.0. "
            "Use 'direction' to specify positive or negative intent."
        )

    single_col = df[col]
    single_col_diffs = single_col.diff()

    if scale == "percentage":
        single_col_pcts = single_col.pct_change()

        if direction == "increasing":
            # Using diffs ensures correct sign is used for incr/decr
            # (see issue #711)
            out = (single_col_diffs > 0) & (single_col_pcts.abs() > threshold)

        elif direction == "decreasing":
            # Using diffs ensures correct sign is used for incr/decr
            # (see issue #711)
            out = (single_col_diffs < 0) & (single_col_pcts.abs() > threshold)

        else:
            out = single_col_pcts.abs() > threshold

    else:
        if direction == "increasing":
            out = single_col_diffs > threshold

        elif direction == "decreasing":
            out = (single_col_diffs < 0) & (single_col_diffs.abs() > threshold)

        else:
            out = single_col_diffs.abs() > threshold

    out = out.astype(int)

    return out


@pf.register_dataframe_method
def flag_jumps(
    df: pd.DataFrame,
    scale: Union[str, Dict[str, str]] = "percentage",
    direction: Union[str, Dict[str, str]] = "any",
    threshold: Union[int, float, Dict[str, Union[int, float]]] = 0.0,
    strict: bool = False,
) -> pd.DataFrame:
    """Create boolean column(s) that flag whether or not the change
    between consecutive rows exceeds a provided threshold.

    Examples:

        Applies specified criteria across all columns of the DataFrame
        and appends a flag column for each column in the DataFrame

        >>> df = pd.DataFrame(...).flag_jumps(
        ...     scale="absolute", direction="any", threshold=2
        ... )  # doctest: +SKIP

        Applies specific criteria to certain DataFrame columns,
        applies default criteria to columns *not* specifically listed and
        appends a flag column for each column in the DataFrame

        >>> df = pd.DataFrame(...).flag_jumps(
        ...     scale=dict(col1="absolute", col2="percentage"),
        ...     direction=dict(col1="increasing", col2="any"),
        ...     threshold=dict(col1=1, col2=0.5),
        ... )  # doctest: +SKIP

        Applies specific criteria to certain DataFrame columns,
        applies default criteria to columns *not* specifically listed and
        appends a flag column for only those columns found in specified
        criteria

        >>> df = pd.DataFrame(...).flag_jumps(
        ...     scale=dict(col1="absolute"),
        ...     threshold=dict(col2=1),
        ...     strict=True,
        ... )  # doctest: +SKIP

    Args:
        df: DataFrame which needs to be flagged for changes between
            consecutive rows above a certain threshold.
        scale:
            Type of scaling approach to use.
            Acceptable arguments are

            * `'absolute'` (consider the difference between rows)
            * `'percentage'` (consider the percentage change between rows).

        direction: Type of method used to handle the sign change when
            comparing consecutive rows.
            Acceptable arguments are

            * `'increasing'` (only consider rows that are increasing in value)
            * `'decreasing'` (only consider rows that are decreasing in value)
            * `'any'` (consider rows that are either increasing or decreasing;
                sign is ignored).
        threshold: The value to check if consecutive row comparisons
            exceed. Always uses a greater than comparison. Must be `>= 0.0`.
        strict: Flag to enable/disable appending of a flag column for
            each column in the provided DataFrame. If set to `True`, will
            only append a flag column for those columns found in at least
            one of the input dictionaries. If set to `False`, will append
            a flag column for each column found in the provided DataFrame.
            If criteria is not specified, the defaults for each criteria
            is used.

    Raises:
        JanitorError: If `strict=True` and at least one of
            `scale`, `direction`, or `threshold` inputs is not a
            dictionary.
        JanitorError: If `scale` is not one of
            `("absolute", "percentage")`.
        JanitorError: If `direction` is not one of
            `("increasing", "decreasing", "any")`.
        JanitorError: If `threshold` is less than `0.0`.

    Returns:
        DataFrame that has `flag jump` columns.

    <!--
    # noqa: DAR101
    -->
    """
    df = df.copy()

    if strict:
        if any(isinstance(arg, dict) for arg in (scale, direction, threshold)) is False:
            raise JanitorError(
                "When enacting 'strict=True', 'scale', 'direction', or "
                + "'threshold' must be a dictionary."
            )

        # Only append a flag col for the cols that appear
        # in at least one of the input dicts
        arg_keys = [
            arg.keys() for arg in (scale, direction, threshold) if isinstance(arg, dict)
        ]
        cols = set(itertools.chain.from_iterable(arg_keys))

    else:
        # Append a flag col for each col in the DataFrame
        cols = df.columns

    columns_to_add = {}
    for col in sorted(cols):
        # Allow arguments to be a mix of dict and single instances
        s = scale.get(col, "percentage") if isinstance(scale, dict) else scale
        d = direction.get(col, "any") if isinstance(direction, dict) else direction
        t = threshold.get(col, 0.0) if isinstance(threshold, dict) else threshold

        columns_to_add[f"{col}_jump_flag"] = _flag_jumps_single_col(
            df, col, scale=s, direction=d, threshold=t
        )

    df = df.assign(**columns_to_add)

    return df
