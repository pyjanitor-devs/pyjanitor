"""Implementation of mutate."""

from __future__ import annotations

from functools import singledispatch

import pandas as pd
import pandas_flavor as pf
from pandas.core.col import Expression
from pandas.core.common import apply_if_callable
from pandas.core.groupby.generic import DataFrameGroupBy

from janitor.functions.select import get_index_labels
from janitor.functions.utils import _copy_groupby
from janitor.utils import refactored_function


@pf.register_dataframe_groupby_method
def assign(df: DataFrameGroupBy, **kwargs) -> DataFrameGroupBy:
    """

    !!! info "New in version 0.32.17"

    Assigns new columns to a GroupBy object.

    Returns a new object with all original columns in addition to new ones.

    Existing columns that are re-assigned will be overwritten.
    The existing grouping is reused, so re-assigning a grouping column
    changes its values but not the groups; call `get_columns` and
    group again to regroup on the new values.

    !!! tip "When to use `assign`, and when plain pandas is enough"

        `assign` keeps the grouping across columns. That is the whole point,
        so it pays off in two situations:

        - A later column uses an earlier one that is also computed per group
          (the `dplyr` pattern `group_by(g) |> mutate(m = mean(x), z = x - m,
          zmax = max(z))`).
        - You assign a column and then aggregate on the same groups. The
          grouping is reused, so the aggregation does not regroup. On 5M
          rows this was about 1.25x faster than regrouping with
          `df.assign(...).groupby(by)` or grouping the new column by hand.

        Plain pandas is just as good, and just as fast, when you only
        broadcast a group value back to the rows. Keep one groupby and reuse it:
        `df.assign(x_mean=grp["x"].transform("mean"))`. Reuse it only
        while the frame is unchanged: after a filter or a reassignment,
        build the groupby again, or the group values will not line up
        with the rows.

        `assign` takes one keyword per column. To apply one function to many
        columns, unpack one vectorised `grp[cols].transform("mean")` into
        `assign`:
        `grp.assign(**grp[cols].transform("mean").add_suffix("_mean"))`.
        This is shorter. On 2M rows it was slower for 2 columns and 15-30%
        faster from 10 columns up. `df.join(grp[cols].transform("mean")
        .add_suffix("_mean"))` is as fast.

        Prefer pandas' built-in function names (`"mean"`, `"sum"`, `"size"`,
        ...) to a lambda passed to `transform` or to `groupby.apply`; they
        avoid a Python call per group and are usually far faster. A lambda
        that is a keyword of `assign` is different: it runs once, on the
        grouped object.

    Examples:
        >>> import pandas as pd
        >>> import janitor
        >>> data = {
        ...     "a": [1, 1, 0, 1, 0],
        ...     "b": [1, 0, 0, 1, 0],
        ...     "c": [10, 5, 1, 5, 10],
        ...     "d": [3, 1, 2, 1, 2],
        ... }
        >>> df = pd.DataFrame(data)
        >>> df
           a  b   c  d
        0  1  1  10  3
        1  1  0   5  1
        2  0  0   1  2
        3  1  1   5  1
        4  0  0  10  2
        >>> grp = df.groupby(["a", "b"])
        >>> grp.assign(e=pd.col("c") * pd.col("d")).get_columns("*")
           a  b   c  d   e
        0  1  1  10  3  30
        1  1  0   5  1   5
        2  0  0   1  2   2
        3  1  1   5  1   5
        4  0  0  10  2  20
        >>> grp.assign(e=grp["d"].transform("sum")).get_columns("*")
           a  b   c  d  e
        0  1  1  10  3  4
        1  1  0   5  1  1
        2  0  0   1  2  4
        3  1  1   5  1  4
        4  0  0  10  2  4

        Later columns can use earlier ones, still per group:

        >>> df = pd.DataFrame(
        ...     {
        ...         "g": ["a", "a", "a", "b", "b"],
        ...         "x": [1.0, 2.0, 6.0, 4.0, 8.0],
        ...         "y": [2.0, 2.0, 3.0, 1.0, 4.0],
        ...     }
        ... )
        >>> grp = df.groupby("g")
        >>> out = grp.assign(
        ...     m=grp["x"].transform("mean"),
        ...     z=pd.col("x") - pd.col("m"),
        ...     zmax=lambda g: g["z"].transform("max"),  # runs once, not per group
        ... )
        >>> out.get_columns("*")
           g    x    y    m    z  zmax
        0  a  1.0  2.0  3.0 -2.0   3.0
        1  a  2.0  2.0  3.0 -1.0   3.0
        2  a  6.0  3.0  3.0  3.0   3.0
        3  b  4.0  1.0  6.0 -2.0   2.0
        4  b  8.0  4.0  6.0  2.0   2.0

        Assign, then aggregate on the same groups. The grouping is reused,
        so there is no `df.assign(...).groupby("g")`:

        >>> ratio = grp["x"].transform("sum") / grp["y"].transform("sum")
        >>> grp.assign(ratio=ratio)["ratio"].mean()
        g
        a    1.285714
        b    2.400000
        Name: ratio, dtype: float64

        One function over several columns:

        >>> cols = ["x", "y"]
        >>> means = grp[cols].transform("mean").add_suffix("_mean")
        >>> grp.assign(**means).get_columns("*")
           g    x    y  x_mean    y_mean
        0  a  1.0  2.0     3.0  2.333333
        1  a  2.0  2.0     3.0  2.333333
        2  a  6.0  3.0     3.0  2.333333
        3  b  4.0  1.0     6.0  2.500000
        4  b  8.0  4.0     6.0  2.500000

    Args:
        df: A pandas DataFrameGroupBy object.
        **kwargs: The column names are keywords.
            If the value is an Expression,
            the Expression is evaluated on the underlying DataFrame,
            otherwise it is evaluated on the grouped object.

    Returns:
        A pandas DataFrameGroupBy object.
    """
    df = _copy_groupby(df)
    df_ = df.obj.copy(deep=False)
    df.obj = df_
    for k, v in kwargs.items():
        if isinstance(v, Expression):
            outcome = apply_if_callable(v, df.obj)
        else:
            outcome = apply_if_callable(v, df)
        df.obj[k] = outcome
        # a callable may have cached the frame before this column existed
        df.__dict__.pop("_cache", None)
    return df


@pf.register_dataframe_groupby_method
@refactored_function(
    message=("This function is deprecated. Please use `jn.get_columns` instead.")
)
def ungroup(
    df: DataFrameGroupBy,
) -> pd.DataFrame:
    """

    !!!warning "This function is deprecated. Use `jn.get_columns` instead."

    !!! info "New in version 0.32.0"

    Ungroups a GroupBy object into a DataFrame.

    Examples:
        >>> import pandas as pd
        >>> import janitor
        >>> data = {
        ...     "avg_jump": [3, 4, 1, 2, 3, 4],
        ...     "avg_run": [3, 4, 1, 3, 2, 4],
        ...     "combine_id": [100200, 100200, 101200, 101200, 102201, 103202],
        ... }
        >>> df = pd.DataFrame(data)
        >>> df
           avg_jump  avg_run  combine_id
        0         3        3      100200
        1         4        4      100200
        2         1        1      101200
        3         2        3      101200
        4         3        2      102201
        5         4        4      103202
        >>> df.groupby("combine_id").mutate("mean").ungroup()
           avg_jump  avg_run  combine_id
        0       3.5      3.5      100200
        1       3.5      3.5      100200
        2       1.5      2.0      101200
        3       1.5      2.0      101200
        4       3.0      2.0      102201
        5       4.0      4.0      103202

    Args:
        df: A pandas GroupBy object.

    Returns:
        A pandas DataFrame.
    """
    return df.obj


@pf.register_dataframe_groupby_method
@pf.register_dataframe_method
@refactored_function(
    message=("This function is deprecated. Please use `pd.DataFrame.assign` instead.")
)
def mutate(
    df: pd.DataFrame | DataFrameGroupBy,
    *args: tuple[dict | tuple],
) -> pd.DataFrame | DataFrameGroupBy:
    """

    !!!warning "This function is deprecated. Use `pd.DataFrame.assign` instead."

    !!! info "New in version 0.31.0"

    !!!note

        Before reaching for `mutate`, try `pd.DataFrame.assign`.

    mutate creates new columns that are functions of existing columns.
    It can also modify columns (if the name is the same as an existing column).

    The argument provided to *args* should be either
    a dictionary, a callable or a tuple; however,
    anything can be passed, as long as it can
    be aligned with the original DataFrame.


    - **dictionary argument**:
    If the argument is a dictionary,
    the value in the `{key:value}` pairing
    should be either a string, a callable or a tuple.

        - If the value in the dictionary
        is a string or a callable,
        the key of the dictionary
        should be an existing column name.

        !!!note

            - If the value is a string,
            the string should be a pandas string function,
            e.g "sum", "mean", etc.

        - If the value of the dictionary is a tuple,
        it should be of length 2, and of the form
        `(column_name, mutation_func)`,
        where `column_name` should exist in the DataFrame,
        and `mutation_func` should be either a string or a callable.
        The key in the dictionary can be a new column name.

        !!!note

            - If `mutation_func` is a string,
            the string should be a pandas string function,
            e.g "sum", "mean", etc.



    - **tuple argument**:
    If the argument is a tuple, it should be of length 2,
    and of the form
    `(column_name, mutation_func)`,
    where `column_name` should exist in the DataFrame,
    and `mutation_func` should be either a string or a callable.

        !!!note

            - if `mutation_func` is a string,
            the string should be a pandas string function,
            e.g "sum", "mean", etc.

        !!!note

            - `column_name` can be anything supported by the
            [`select`][janitor.functions.select.select] syntax;
            as such multiple columns can be processed here -
            they will be processed individually.



    - **callable argument**:
    If the argument is a callable, the callable is applied
    on the DataFrame.
    The result from the callable should be a pandas Series
    or DataFrame.

    Mutation does not occur on the original DataFrame.

    Examples:
        >>> import pandas as pd
        >>> import numpy as np
        >>> import janitor
        >>> df = pd.DataFrame(
        ...     {
        ...         "col1": [5, 10, 15],
        ...         "col2": [3, 6, 9],
        ...         "col3": [10, 100, 1_000],
        ...     }
        ... )

        Transformation via a dictionary:
        >>> df.mutate({"col4": ("col1", np.log10), "col1": np.log10})
               col1  col2  col3      col4
        0  0.698970     3    10  0.698970
        1  1.000000     6   100  1.000000
        2  1.176091     9  1000  1.176091

        Transformation via a tuple:
        >>> df.mutate(("col1", np.log10))
               col1  col2  col3
        0  0.698970     3    10
        1  1.000000     6   100
        2  1.176091     9  1000
        >>> df.mutate(("col*", np.log10))
               col1      col2  col3
        0  0.698970  0.477121   1.0
        1  1.000000  0.778151   2.0
        2  1.176091  0.954243   3.0

        Transformation via a callable:
        >>> df.mutate(lambda df: df.sum(axis=1).rename("total"))
           col1  col2  col3  total
        0     5     3    10     18
        1    10     6   100    116
        2    15     9  1000   1024

    Args:
        df: A pandas DataFrame or GroupBy object.
        args: Either a dictionary or a tuple.

    Raises:
        ValueError: If a tuple is passed and the length is not 2.

    Returns:
        A pandas DataFrame, Series, or GroupBy object.
    """  # noqa: E501
    if isinstance(df, DataFrameGroupBy):
        df = _copy_groupby(df)
        df_ = df.obj.copy(deep=None)
        df.obj = df_
        for arg in args:
            df_ = _mutator(arg, df=df_, by=df)
            # a whole-frame callable may have cached the frame before this column
            df.__dict__.pop("_cache", None)
        return df
    df = df.copy(deep=None)
    for arg in args:
        df = _mutator(arg, df=df, by=None)
    return df


@singledispatch
def _mutator(arg, df, by):
    if by is None:
        val = df
    else:
        val = by
    outcome = _process_maybe_callable(func=arg, obj=val)
    if isinstance(outcome, pd.Series):
        if not outcome.name:
            raise ValueError("Ensure the pandas Series object has a name")
        df[outcome.name] = outcome
        return df
    if isinstance(outcome, pd.DataFrame):
        for column in outcome:
            df[column] = outcome[column]
        return df
    raise TypeError(
        "The output from the mutation should be a named Series or a DataFrame"
    )


@_mutator.register(dict)
def _(arg, df, by):
    """Dispatch function for dictionary"""
    if by is None:
        val = df
    else:
        val = by
    for column_name, mutator in arg.items():
        if isinstance(mutator, tuple):
            column, func = mutator
            column = _apply_func_to_obj(mutator=func, obj=val[column])
        else:
            column = _apply_func_to_obj(mutator=mutator, obj=val[column_name])
        df[column_name] = column
    return df


@_mutator.register(tuple)
def _(arg, df, by):
    """Dispatch function for tuple"""
    if len(arg) != 2:
        raise ValueError("the tuple has to be a length of 2")
    column_names, mutator = arg
    column_names = get_index_labels(arg=[column_names], df=df, axis="columns")
    mapping = {column_name: mutator for column_name in column_names}
    return _mutator(mapping, df=df, by=by)


def _process_maybe_callable(func: callable, obj):
    """Function to handle callables"""
    try:
        column = obj.transform(func)
    except:  # noqa: E722
        column = apply_if_callable(maybe_callable=func, obj=obj)
    return column


def _process_maybe_string(func: str, obj):
    """Function to handle pandas string functions"""
    # treat as a pandas approved string function
    # https://pandas.pydata.org/docs/user_guide/groupby.html#built-in-aggregation-methods
    return obj.transform(func)


def _apply_func_to_obj(mutator, obj):
    """Handle str/callables within a dictionary"""
    if isinstance(mutator, str):
        return _process_maybe_string(func=mutator, obj=obj)
    return _process_maybe_callable(func=mutator, obj=obj)
