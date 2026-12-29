from typing import Callable, Dict, Hashable, List, Optional, Tuple, Union

import pandas as pd
import pandas_flavor as pf

from janitor.utils import (
    check,
    check_column,
    deprecated_alias,
    refactored_function,
)


def _get_transform_column_result(
    series: pd.Series,
    function: Callable,
    elementwise: bool,
) -> pd.Series:
    """Perform the actual computation for Series transformation."""
    if elementwise:
        return series.apply(function)
    return function(series)


@pf.register_dataframe_method
@deprecated_alias(col_name="column_name", dest_col_name="dest_column_name")
@refactored_function(
    message=(
        "This function will be deprecated in a 1.x release. "
        "Please use `pd.DataFrame.assign` with `pd.col` instead."
    )
)
def transform_column(
    df: pd.DataFrame,
    column_name: Hashable,
    function: Callable,
    dest_column_name: Optional[str] = None,
    elementwise: bool = True,
) -> pd.DataFrame:
    """Transform the given column using the provided function.

    Meant to be the method-chaining equivalent of:
    ```python
    df[dest_column_name] = df[column_name].apply(function)
    ```

    Functions can be applied in one of two ways:

    - **Element-wise** (default; `elementwise=True`). Then, the individual
    column elements will be passed in as the first argument of `function`.
    - **Column-wise** (`elementwise=False`). Then, `function` is expected to
    take in a pandas Series and return a sequence that is of identical length
    to the original.

    If `dest_column_name` is provided, then the transformation result is stored
    in that column. Otherwise, the transformed result is stored under the name
    of the original column.

    This method does not mutate the original DataFrame.

    !!!warning

        This function will be deprecated in a 1.x release;
        use `pd.DataFrame.assign` with `pd.col` instead.

    !!! tip "Plain pandas equivalent"

        Pandas 3 can do the same in one `assign` call, which also keeps
        working in the middle of a chain because `pd.col` refers to the
        frame as it is at that step:

        - Element-wise: `df.assign(a=pd.col("a").map(function))`
        - Column-wise: `df.assign(a=pd.col("a").pipe(function))`
        - New column: `df.assign(new=pd.col("a").map(function))`

        For a column-wise function, use `.pipe`. `function(pd.col("a"))`
        works only when `function` accepts an expression, as a NumPy ufunc
        such as `np.log10` does; `pd.to_datetime(pd.col("a"))` raises
        `TypeError`.

        What `transform_column` adds is a check: it raises if
        `dest_column_name` is a different column that already exists, instead
        of overwriting it.

    Examples:
        Transform a column in-place with an element-wise function.

        >>> import pandas as pd
        >>> import janitor
        >>> df = pd.DataFrame(
        ...     {
        ...         "a": [2, 3, 4],
        ...         "b": ["area", "pyjanitor", "grapefruit"],
        ...     }
        ... )
        >>> df
           a           b
        0  2        area
        1  3   pyjanitor
        2  4  grapefruit
        >>> df.transform_column(
        ...     column_name="a",
        ...     function=lambda x: x**2 - 1,
        ... )
            a           b
        0   3        area
        1   8   pyjanitor
        2  15  grapefruit

    Examples:
        Transform a column in-place with an column-wise function.

        >>> df.transform_column(
        ...     column_name="b",
        ...     function=lambda srs: srs.str[:5],
        ...     elementwise=False,
        ... )
           a      b
        0  2   area
        1  3  pyjan
        2  4  grape

        The same results with plain pandas.

        >>> df.assign(a=pd.col("a").map(lambda x: x**2 - 1))
            a           b
        0   3        area
        1   8   pyjanitor
        2  15  grapefruit
        >>> df.assign(b=pd.col("b").str[:5])
           a      b
        0  2   area
        1  3  pyjan
        2  4  grape
        >>> df.assign(b_len=pd.col("b").map(len))
           a           b  b_len
        0  2        area      4
        1  3   pyjanitor      9
        2  4  grapefruit     10

        A column-wise function that needs a real Series, such as
        `pd.to_datetime`, goes through `.pipe`:

        >>> dates = pd.DataFrame({"d": ["2020-01-01", "2021-02-03"]})
        >>> dates.transform_column("d", pd.to_datetime, elementwise=False)
                   d
        0 2020-01-01
        1 2021-02-03
        >>> dates.assign(d=pd.col("d").pipe(pd.to_datetime))
                   d
        0 2020-01-01
        1 2021-02-03

    Args:
        df: A pandas DataFrame.
        column_name: The column to transform.
        function: A function to apply on the column.
        dest_column_name: The column name to store the transformation result
            in. Defaults to None, which will result in the original column
            name being overwritten. If a name is provided here, then a new
            column with the transformed values will be created.
        elementwise: Whether to apply the function elementwise or not.
            If `elementwise` is True, then the function's first argument
            should be the data type of each datum in the column of data,
            and should return a transformed datum.
            If `elementwise` is False, then the function's should expect
            a pandas Series passed into it, and return a pandas Series.

    Returns:
        A pandas DataFrame with a transformed column.
    """
    check_column(df, column_name)

    if dest_column_name is None:
        dest_column_name = column_name
    elif dest_column_name != column_name:
        # If `dest_column_name` is provided and equals `column_name`, then we
        # assume that the user's intent is to perform an in-place
        # transformation (Same behaviour as when `dest_column_name` = None).
        # Otherwise we throw an error if `dest_column_name` already exists in
        # df.
        check_column(df, dest_column_name, present=False)

    result = _get_transform_column_result(
        df[column_name],
        function,
        elementwise,
    )

    return df.assign(**{dest_column_name: result})


@pf.register_dataframe_method
@deprecated_alias(columns="column_names", new_names="new_column_names")
@refactored_function(
    message=(
        "This function will be deprecated in a 1.x release. "
        "Please use `pd.DataFrame.assign` with `pd.col` instead."
    )
)
def transform_columns(
    df: pd.DataFrame,
    column_names: Union[List[str], Tuple[str]],
    function: Callable,
    suffix: Optional[str] = None,
    elementwise: bool = True,
    new_column_names: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Transform multiple columns through the same transformation.

    This method does not mutate the original DataFrame.

    Super syntactic sugar!
    Essentially wraps [`transform_column`][janitor.functions.transform_columns.transform_column]
    and calls it repeatedly over all column names provided.

    User can optionally supply either a suffix to create a new set of columns
    with the specified suffix, or provide a dictionary mapping each original
    column name in `column_names` to its corresponding new column name.
    Note that all column names must be strings.

    !!!warning

        This function will be deprecated in a 1.x release;
        use `pd.DataFrame.assign` with `pd.col` instead.

    !!! tip "Plain pandas equivalent"

        Pandas 3 can do the same in one `assign` call. Build the keyword
        arguments with a dict comprehension over `pd.col`:

        - In place: `df.assign(**{c: pd.col(c).map(function) for c in cols})`
        - With a suffix:
          `df.assign(**{c + suffix: pd.col(c).map(function) for c in cols})`
        - With a mapping: use `new_column_names.get(c, c)` as the key.
        - Column-wise: `pd.col(c).pipe(function)` in place of
          `pd.col(c).map(function)`. Avoid `function(pd.col(c))`; it works
          only for functions that accept an expression, such as `np.log10`.

        What `transform_columns` adds is a check: it raises if a new column
        name is a different column that already exists, instead of
        overwriting it.

    Examples:
        log10 transform a list of columns, replacing original columns.

        >>> import numpy as np
        >>> import pandas as pd
        >>> import janitor
        >>> df = pd.DataFrame(
        ...     {
        ...         "col1": [5, 10, 15],
        ...         "col2": [3, 6, 9],
        ...         "col3": [10, 100, 1_000],
        ...     }
        ... )
        >>> df
           col1  col2  col3
        0     5     3    10
        1    10     6   100
        2    15     9  1000
        >>> df.transform_columns(["col1", "col2", "col3"], np.log10)
               col1      col2  col3
        0  0.698970  0.477121   1.0
        1  1.000000  0.778151   2.0
        2  1.176091  0.954243   3.0

        Using the `suffix` parameter to create new columns.

        >>> df.transform_columns(["col1", "col3"], np.log10, suffix="_log")
           col1  col2  col3  col1_log  col3_log
        0     5     3    10  0.698970       1.0
        1    10     6   100  1.000000       2.0
        2    15     9  1000  1.176091       3.0

        Using the `new_column_names` parameter to create new columns.

        >>> df.transform_columns(
        ...     ["col1", "col3"],
        ...     np.log10,
        ...     new_column_names={"col1": "transform1"},
        ... )
           col1  col2  col3  transform1
        0     5     3   1.0    0.698970
        1    10     6   2.0    1.000000
        2    15     9   3.0    1.176091

        The same results with plain pandas.

        >>> all_cols = ["col1", "col2", "col3"]
        >>> some_cols = ["col1", "col3"]
        >>> new_names = {"col1": "transform1"}
        >>> in_place = {c: pd.col(c).map(np.log10) for c in all_cols}
        >>> df.assign(**in_place)
               col1      col2  col3
        0  0.698970  0.477121   1.0
        1  1.000000  0.778151   2.0
        2  1.176091  0.954243   3.0
        >>> suffixed = {f"{c}_log": pd.col(c).map(np.log10) for c in some_cols}
        >>> df.assign(**suffixed)
           col1  col2  col3  col1_log  col3_log
        0     5     3    10  0.698970       1.0
        1    10     6   100  1.000000       2.0
        2    15     9  1000  1.176091       3.0
        >>> renamed = {new_names.get(c, c): pd.col(c).map(np.log10) for c in some_cols}
        >>> df.assign(**renamed)
           col1  col2  col3  transform1
        0     5     3   1.0    0.698970
        1    10     6   2.0    1.000000
        2    15     9   3.0    1.176091

    Args:
        df: A pandas DataFrame.
        column_names: An iterable of columns to transform.
        function: A function to apply on each column.
        suffix: Suffix to use when creating new columns to hold
            the transformed values.
        elementwise: Passed on to [`transform_column`][janitor.functions.transform_columns.transform_column]; whether or not
            to apply the transformation function elementwise (True)
            or columnwise (False).
        new_column_names: An explicit mapping of old column names in
            `column_names` to new column names. If any column specified in
            `column_names` is not a key in this dictionary, the transformation
            will happen in-place for that column.

    Raises:
        ValueError: If both `suffix` and `new_column_names` are specified.

    Returns:
        A pandas DataFrame with transformed columns.
    """  # noqa: E501
    check("column_names", column_names, [list, tuple])
    check_column(df, column_names)

    if suffix is not None and new_column_names is not None:
        raise ValueError(
            "Only one of `suffix` or `new_column_names` should be specified."
        )

    if suffix:
        check("suffix", suffix, [str])
        dest_column_names = {col: col + suffix for col in column_names}
    elif new_column_names:
        check("new_column_names", new_column_names, [dict])
        dest_column_names = {
            col: new_column_names.get(col, col) for col in column_names
        }
    else:
        dest_column_names = dict(zip(column_names, column_names))

    results = {}
    for old_col, new_col in dest_column_names.items():
        if old_col != new_col:
            check_column(df, new_col, present=False)
        results[new_col] = _get_transform_column_result(
            df[old_col],
            function,
            elementwise=elementwise,
        )

    return df.assign(**results)
