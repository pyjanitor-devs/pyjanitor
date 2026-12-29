from __future__ import annotations

import operator
import re
import warnings
from functools import reduce
from typing import Any, Callable, Pattern

import numpy as np
import pandas as pd
import pandas_flavor as pf
from pandas.api.types import is_extension_array_dtype
from pandas.core.dtypes.cast import find_common_type
from pandas.core.dtypes.concat import concat_compat
from pandas.core.groupby.generic import DataFrameGroupBy

from janitor.functions.select import (
    _index_converter,
    _select_index,
    get_index_labels,
)
from janitor.utils import check


@pf.register_dataframe_method
def pivot_longer(
    df: pd.DataFrame,
    index: Any = None,
    column_names: Any = None,
    names_to: list | tuple | str = None,
    values_to: str = "value",
    column_level: int | str = None,
    names_sep: str | Pattern = None,
    names_pattern: list | tuple | str | Pattern = None,
    names_transform: str | Callable | dict = None,
    dropna: bool = False,
    sort_by_appearance: bool = False,
    ignore_index: bool = True,
) -> pd.DataFrame:
    """Unpivots a DataFrame from *wide* to *long* format.

    This method does not mutate the original DataFrame.

    It is modeled after the `pivot_longer` function in R's tidyr package,
    and also takes inspiration from R's data.table package.

    This function is useful to massage a DataFrame into a format where
    one or more columns are considered measured variables, and all other
    columns are considered as identifier variables.

    All measured variables are *unpivoted* (and typically duplicated) along the
    row axis.

    Column selection in `index` and `column_names` is possible using the
    [`select`][janitor.functions.select.select] syntax.

    For more granular control on the unpivoting, have a look at
    [`pivot_longer_spec`][janitor.functions.pivot.pivot_longer_spec].

    Examples:
        >>> import pandas as pd
        >>> import janitor
        >>> df = pd.DataFrame(
        ...     {
        ...         "Sepal.Length": [5.1, 5.9],
        ...         "Sepal.Width": [3.5, 3.0],
        ...         "Petal.Length": [1.4, 5.1],
        ...         "Petal.Width": [0.2, 1.8],
        ...         "Species": ["setosa", "virginica"],
        ...     }
        ... )
        >>> df
           Sepal.Length  Sepal.Width  Petal.Length  Petal.Width    Species
        0           5.1          3.5           1.4          0.2     setosa
        1           5.9          3.0           5.1          1.8  virginica

        Replicate pandas' melt:
        >>> df.pivot_longer(index="Species")
             Species      variable  value
        0     setosa  Sepal.Length    5.1
        1  virginica  Sepal.Length    5.9
        2     setosa   Sepal.Width    3.5
        3  virginica   Sepal.Width    3.0
        4     setosa  Petal.Length    1.4
        5  virginica  Petal.Length    5.1
        6     setosa   Petal.Width    0.2
        7  virginica   Petal.Width    1.8

        Convenient, flexible column selection in the `index` via the
        [`select`][janitor.functions.select.select] syntax:
        >>> from pandas.api.types import is_string_dtype
        >>> df.pivot_longer(index=is_string_dtype)
             Species      variable  value
        0     setosa  Sepal.Length    5.1
        1  virginica  Sepal.Length    5.9
        2     setosa   Sepal.Width    3.5
        3  virginica   Sepal.Width    3.0
        4     setosa  Petal.Length    1.4
        5  virginica  Petal.Length    5.1
        6     setosa   Petal.Width    0.2
        7  virginica   Petal.Width    1.8

        Split the column labels into individual columns:
        >>> df.pivot_longer(
        ...     index="Species",
        ...     names_to=("part", "dimension"),
        ...     names_sep=".",
        ...     sort_by_appearance=True,
        ... )
             Species   part dimension  value
        0     setosa  Sepal    Length    5.1
        1     setosa  Sepal     Width    3.5
        2     setosa  Petal    Length    1.4
        3     setosa  Petal     Width    0.2
        4  virginica  Sepal    Length    5.9
        5  virginica  Sepal     Width    3.0
        6  virginica  Petal    Length    5.1
        7  virginica  Petal     Width    1.8

        Retain parts of the column names as headers:
        >>> df.pivot_longer(
        ...     index="Species",
        ...     names_to=("part", ".value"),
        ...     names_sep=".",
        ...     sort_by_appearance=True,
        ... )
             Species   part  Length  Width
        0     setosa  Sepal     5.1    3.5
        1     setosa  Petal     1.4    0.2
        2  virginica  Sepal     5.9    3.0
        3  virginica  Petal     5.1    1.8

        Split the column labels based on regex:
        >>> df = pd.DataFrame({"id": [1], "new_sp_m5564": [2], "newrel_f65": [3]})
        >>> df
           id  new_sp_m5564  newrel_f65
        0   1             2           3
        >>> df.pivot_longer(
        ...     index="id",
        ...     names_to=("diagnosis", "gender", "age"),
        ...     names_pattern=r"new_?(.+)_(.)(\\d+)",
        ... )  # doctest: +NORMALIZE_WHITESPACE
           id diagnosis gender   age  value
        0   1        sp      m  5564      2
        1   1       rel      f    65      3

        Split the column labels for the above dataframe using named groups in `names_pattern`:
        >>> df.pivot_longer(  # doctest: +NORMALIZE_WHITESPACE
        ...     index="id",
        ...     names_pattern=r"new_?(?P<diagnosis>.+)_(?P<gender>.)(?P<age>\\d+)",
        ... )
            id diagnosis gender   age  value
        0   1        sp      m  5564      2
        1   1       rel      f    65      3

        Convert the dtypes of specific columns with `names_transform`:
        >>> result = df.pivot_longer(
        ...     index="id",
        ...     names_to=("diagnosis", "gender", "age"),
        ...     names_pattern=r"new_?(.+)_(.)(\\d+)",
        ...     names_transform={"gender": "category", "age": "int"},
        ... )
        >>> result.dtypes  # doctest: +NORMALIZE_WHITESPACE
        id           int64
        diagnosis      str
        gender    category
        age          int64
        value        int64
        dtype: object

        Use multiple `.value` to reshape the dataframe:
        >>> df = pd.DataFrame(
        ...     [
        ...         {
        ...             "x_1_mean": 10,
        ...             "x_2_mean": 20,
        ...             "y_1_mean": 30,
        ...             "y_2_mean": 40,
        ...             "unit": 50,
        ...         }
        ...     ]
        ... )
        >>> df
           x_1_mean  x_2_mean  y_1_mean  y_2_mean  unit
        0        10        20        30        40    50
        >>> df.pivot_longer(
        ...     index="unit",
        ...     names_to=(".value", "time", ".value"),
        ...     names_pattern=r"(x|y)_([0-9])(_mean)",
        ... )
           unit time  x_mean  y_mean
        0    50    1      10      30
        1    50    2      20      40

        Replicate the above with named groups in `names_pattern` - use `_` instead of `.value`:
        >>> df.pivot_longer(
        ...     index="unit",
        ...     names_pattern=r"(?P<_>x|y)_(?P<time>[0-9])(?P<__>_mean)",
        ... )
           unit time  x_mean  y_mean
        0    50    1      10      30
        1    50    2      20      40

        Convenient, flexible column selection in the `column_names` via
        the [`select`][janitor.functions.select.select] syntax:
        >>> df.pivot_longer(
        ...     column_names="*mean",
        ...     names_to=(".value", "time", ".value"),
        ...     names_pattern=r"(x|y)_([0-9])(_mean)",
        ... )
           unit time  x_mean  y_mean
        0    50    1      10      30
        1    50    2      20      40

        >>> df.pivot_longer(
        ...     column_names=slice("x_1_mean", "y_2_mean"),
        ...     names_to=(".value", "time", ".value"),
        ...     names_pattern=r"(x|y)_([0-9])(_mean)",
        ... )
           unit time  x_mean  y_mean
        0    50    1      10      30
        1    50    2      20      40

        Reshape the dataframe by passing a sequence to `names_pattern`:
        >>> df = pd.DataFrame(
        ...     {
        ...         "hr1": [514, 573],
        ...         "hr2": [545, 526],
        ...         "team": ["Red Sox", "Yankees"],
        ...         "year1": [2007, 2007],
        ...         "year2": [2008, 2008],
        ...     }
        ... )
        >>> df
           hr1  hr2     team  year1  year2
        0  514  545  Red Sox   2007   2008
        1  573  526  Yankees   2007   2008
        >>> df.pivot_longer(
        ...     index="team", names_to=["year", "hr"], names_pattern=["year", "hr"]
        ... )
              team   hr  year
        0  Red Sox  514  2007
        1  Yankees  573  2007
        2  Red Sox  545  2008
        3  Yankees  526  2008


        Reshape the above dataframe by passing a dictionary to `names_pattern`:
        >>> df.pivot_longer(index="team", names_pattern={"year": "year", "hr": "hr"})
              team   hr  year
        0  Red Sox  514  2007
        1  Yankees  573  2007
        2  Red Sox  545  2008
        3  Yankees  526  2008

        Multiple values_to:
        >>> df = pd.DataFrame(
        ...     {
        ...         "City": ["Houston", "Austin", "Hoover"],
        ...         "State": ["Texas", "Texas", "Alabama"],
        ...         "Name": ["Aria", "Penelope", "Niko"],
        ...         "Mango": [4, 10, 90],
        ...         "Orange": [10, 8, 14],
        ...         "Watermelon": [40, 99, 43],
        ...         "Gin": [16, 200, 34],
        ...         "Vodka": [20, 33, 18],
        ...     },
        ... )
        >>> df
              City    State      Name  Mango  Orange  Watermelon  Gin  Vodka
        0  Houston    Texas      Aria      4      10          40   16     20
        1   Austin    Texas  Penelope     10       8          99  200     33
        2   Hoover  Alabama      Niko     90      14          43   34     18
        >>> df.pivot_longer(
        ...     index=["City", "State"],
        ...     column_names=slice("Mango", "Vodka"),
        ...     names_to=("Fruit", "Drink"),
        ...     values_to=("Pounds", "Ounces"),
        ...     names_pattern=["M|O|W", "G|V"],
        ... )
              City    State       Fruit  Drink  Pounds  Ounces
        0  Houston    Texas       Mango    Gin       4    16.0
        1   Austin    Texas       Mango    Gin      10   200.0
        2   Hoover  Alabama       Mango    Gin      90    34.0
        3  Houston    Texas      Orange  Vodka      10    20.0
        4   Austin    Texas      Orange  Vodka       8    33.0
        5   Hoover  Alabama      Orange  Vodka      14    18.0
        6  Houston    Texas  Watermelon    NaN      40     NaN
        7   Austin    Texas  Watermelon    NaN      99     NaN
        8   Hoover  Alabama  Watermelon    NaN      43     NaN

        Replicate the above transformation with a nested dictionary passed to `names_pattern`
        - the outer keys in the `names_pattern` dictionary are passed to `names_to`,
        while the inner keys are passed to `values_to`:
        >>> df.pivot_longer(
        ...     index=["City", "State"],
        ...     column_names=slice("Mango", "Vodka"),
        ...     names_pattern={
        ...         "Fruit": {"Pounds": "M|O|W"},
        ...         "Drink": {"Ounces": "G|V"},
        ...     },
        ... )
              City    State       Fruit  Drink  Pounds  Ounces
        0  Houston    Texas       Mango    Gin       4    16.0
        1   Austin    Texas       Mango    Gin      10   200.0
        2   Hoover  Alabama       Mango    Gin      90    34.0
        3  Houston    Texas      Orange  Vodka      10    20.0
        4   Austin    Texas      Orange  Vodka       8    33.0
        5   Hoover  Alabama      Orange  Vodka      14    18.0
        6  Houston    Texas  Watermelon    NaN      40     NaN
        7   Austin    Texas  Watermelon    NaN      99     NaN
        8   Hoover  Alabama  Watermelon    NaN      43     NaN

    !!! abstract "Version Changed"

        - 0.24.0
            - Added `dropna` parameter.
        - 0.24.1
            - `names_pattern` can accept a dictionary.
            - named groups supported in `names_pattern`.

    Args:
        df: A pandas DataFrame.
        index: Name(s) of columns to use as identifier variables.
            Should be either a single column name, or a list/tuple of
            column names.
            `index` should be a list of tuples if the columns are a MultiIndex.
            Column selection is possible using the
            [`select`][janitor.functions.select.select] syntax.
        column_names: Name(s) of columns to unpivot. Should be either
            a single column name or a list/tuple of column names.
            `column_names` should be a list of tuples
            if the columns are a MultiIndex.
            Column selection is possible using the
            [`select`][janitor.functions.select.select] syntax.
        names_to: Name of new column as a string that will contain
            what were previously the column names in `column_names`.
            The default is `variable` if no value is provided. It can
            also be a list/tuple of strings that will serve as new column
            names, if `name_sep` or `names_pattern` is provided.
            If `.value` is in `names_to`, new column names will be extracted
            from part of the existing column names and overrides `values_to`.
        values_to: Name of new column as a string that will contain what
            were previously the values of the columns in `column_names`.
            values_to can also be a list/tuple
            and requires that names_pattern is also a list/tuple.
        column_level: If columns are a MultiIndex, then use this level to
            unpivot the DataFrame. Provided for compatibility with pandas' melt,
            and applies only if neither `names_sep` nor `names_pattern` is
            provided.
        names_sep: Determines how the column name is broken up, if
            `names_to` contains multiple values. It takes the same
            specification as pandas' `str.split` method, and can be a string
            or regular expression. `names_sep` does not work with MultiIndex
            columns.
        names_pattern: Determines how the column name is broken up.
            It can be a regular expression containing matching groups.
            Under the hood it is processed with pandas' `str.extract` function.
            If it is a single regex, the number of groups must match
            the length of `names_to`.
            Named groups are supported, if `names_to` is none. `_` is used
            instead of `.value` as a placeholder in named groups.
            `_` can be overloaded for multiple `.value`
            calls - `_`, `__`, `___`, ...
            `names_pattern` can also be a list/tuple of regular expressions
            It can also be a list/tuple of strings;
            the strings will be treated as regular expressions.
            Under the hood it is processed with pandas' `str.contains` function.
            For a list/tuple of regular expressions,
            `names_to` must also be a list/tuple and the lengths of both
            arguments must match.
            `names_pattern` can also be a dictionary, where the keys are
            the new column names, while the values can be a regular expression
            or a string which will be evaluated as a regular expression.
            Alternatively, a nested dictionary can be used, where the sub
            key(s) are associated with `values_to`. Please have a look
            at the examples for usage.
            `names_pattern` does not work with MultiIndex columns.
        names_transform: Use this option to change the types of columns that
            have been transformed to rows. This does not applies to the values' columns.
            Accepts any argument that is acceptable by `pd.astype`.
        dropna: Determines whether or not to drop nulls
            from the values columns. Default is `False`.
        sort_by_appearance: Boolean value that determines
            the final look of the DataFrame. If `True`, the unpivoted DataFrame
            will be stacked in order of first appearance.
        ignore_index: If `True`,
            the original index is ignored. If `False`, the original index
            is retained and the index labels will be repeated as necessary.

    Raises:
        ValueError: If `column_names` selects no columns.

    Returns:
        A pandas DataFrame that has been unpivoted from wide to long
            format.
    """  # noqa: E501

    # this code builds on the wonderful work of @benjaminjack’s PR
    # https://github.com/benjaminjack/pyjanitor/commit/e3df817903c20dd21634461c8a92aec137963ed0

    return _computations_pivot_longer(
        df=df,
        index=index,
        column_names=column_names,
        column_level=column_level,
        names_to=names_to,
        values_to=values_to,
        names_sep=names_sep,
        names_pattern=names_pattern,
        names_transform=names_transform,
        dropna=dropna,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
    )


def pivot_longer_spec(
    df: pd.DataFrame,
    spec: pd.DataFrame,
    sort_by_appearance: bool = False,
    ignore_index: bool = True,
    dropna: bool = False,
    df_columns_is_unique: bool = True,
) -> pd.DataFrame:
    """A declarative interface to pivot a DataFrame from wide to long form,
    where you describe how the data will be unpivoted,
    using a DataFrame.

    This gives you, the user,
    more control over unpivoting, where you create a “spec”
    data frame that describes exactly how data stored
    in the column names becomes variables.

    It can come in handy for situations where
    [`pivot_longer`][janitor.functions.pivot.pivot_longer]
    seems inadequate for the transformation.

    !!! info "New in version 0.28.0"

    Examples:
        >>> import pandas as pd
        >>> import janitor
        >>> df = pd.DataFrame(
        ...     {
        ...         "Sepal.Length": [5.1, 5.9],
        ...         "Sepal.Width": [3.5, 3.0],
        ...         "Petal.Length": [1.4, 5.1],
        ...         "Petal.Width": [0.2, 1.8],
        ...         "Species": ["setosa", "virginica"],
        ...     }
        ... )
        >>> df
           Sepal.Length  Sepal.Width  Petal.Length  Petal.Width    Species
        0           5.1          3.5           1.4          0.2     setosa
        1           5.9          3.0           5.1          1.8  virginica
        >>> spec = {
        ...     ".name": ["Sepal.Length", "Petal.Length", "Sepal.Width", "Petal.Width"],
        ...     ".value": ["Length", "Length", "Width", "Width"],
        ...     "part": ["Sepal", "Petal", "Sepal", "Petal"],
        ... }
        >>> spec = pd.DataFrame(spec)
        >>> spec
                  .name  .value   part
        0  Sepal.Length  Length  Sepal
        1  Petal.Length  Length  Petal
        2   Sepal.Width   Width  Sepal
        3   Petal.Width   Width  Petal
        >>> pivot_longer_spec(df=df, spec=spec)
             Species   part  Length  Width
        0     setosa  Sepal     5.1    3.5
        1  virginica  Sepal     5.9    3.0
        2     setosa  Petal     1.4    0.2
        3  virginica  Petal     5.1    1.8

    Args:
        df: The source DataFrame to unpivot.
        spec: A specification DataFrame.
            At a minimum, the spec DataFrame
            must have a '.name' and a '.value' columns.
            The '.name' column  should contain the
            columns in the source DataFrame that will be
            transformed to long form.
            The '.value' column gives the name of the column(s)
            that the values in the source DataFrame will go into.
            Additional columns in spec should be named to match columns
            in the long format of the dataset and contain values
            corresponding to columns pivoted from the wide format.
            Note that these additional columns should not already exist
            in the source DataFrame.
        sort_by_appearance: Boolean value that determines
            the final look of the DataFrame. If `True`, the unpivoted DataFrame
            will be stacked in order of first appearance.
        ignore_index: If `True`,
            the original index is ignored. If `False`, the original index
            is retained and the index labels will be repeated as necessary.
        dropna: Determines whether or not to drop nulls
            from the values columns. Default is `False`.
        df_columns_is_unique: Boolean value to indicate if the source
            DataFrame's columns is unique. Default is `True`.

    Raises:
        KeyError: If '.name' or '.value' is missing from the spec's columns.
        ValueError: If the spec's columns is not unique,
            the labels in spec['.name'] is not unique,
            or a label in spec['.value'] collides with an identifier
            or additional spec column.

    Returns:
        A pandas DataFrame.
    """
    check("spec", spec, [pd.DataFrame])
    if not spec.columns.is_unique:
        raise ValueError("Kindly ensure the spec's columns is unique.")
    if ".name" not in spec.columns:
        raise KeyError("Kindly ensure the spec DataFrame has a `.name` column.")
    if ".value" not in spec.columns:
        raise KeyError("Kindly ensure the spec DataFrame has a `.value` column.")
    if spec.columns.tolist()[:2] != [".name", ".value"]:
        raise ValueError(
            "The first two columns of the spec DataFrame "
            "should be '.name' and '.value', "
            "with '.name' coming before '.value'."
        )
    if not spec[".name"].is_unique:
        raise ValueError("The labels in the `.name` column should be unique.")
    exclude = df.columns.intersection(spec.columns)
    if not exclude.empty:
        raise ValueError(
            f"Labels {(*exclude,)} in the spec DataFrame already exist "
            "as column labels in the source DataFrame. "
            "Kindly ensure the spec DataFrame's columns "
            "are not present in the source DataFrame."
        )
    check("dropna", dropna, [bool])
    check("sort_by_appearance", sort_by_appearance, [bool])
    check("ignore_index", ignore_index, [bool])
    check("df_columns_is_unique", df_columns_is_unique, [bool])
    index = df.columns.difference(spec[".name"], sort=False)
    index = {name: df[name]._values for name in index}
    others = [label for label in spec if label not in {".name", ".value"}]
    _check_dot_value_collisions(
        dot_value=spec[".value"].array,
        index=index,
        others=others,
        source="spec",
    )
    df = df.loc[:, spec[".name"]]
    if not df_columns_is_unique:
        spec = pd.DataFrame({".name": df.columns}).merge(spec, on=".name", how="inner")
    return _pivot_longer_dot_value(
        df=df,
        spec=spec.drop(columns=".name"),
        index=index,
        others=others,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
        dropna=dropna,
    )


def _data_checks_pivot_longer(
    df,
    index,
    column_names,
    names_to,
    values_to,
    column_level,
    names_sep,
    names_pattern,
    names_transform,
    dropna,
    sort_by_appearance,
    ignore_index,
) -> tuple:
    """
    This function raises errors if the arguments have the wrong python type,
    or if an unneeded argument is provided. It also raises errors for some
    other scenarios(e.g if there are no matches returned for the regular
    expression in `names_pattern`, or if the dataframe has MultiIndex
    columns and `names_sep` or `names_pattern` is provided).

    This function is executed before proceeding to the computation phase.

    Type annotations are not provided because this function is where type
    checking happens.
    """
    if any((names_sep, names_pattern)) and (isinstance(df.columns, pd.MultiIndex)):
        raise ValueError(
            "Unpivoting a MultiIndex column dataframe "
            "when names_sep or names_pattern is supplied "
            "is not supported."
        )

    if column_level is not None:
        check("column_level", column_level, [int, str])
        new_columns = df.columns.get_level_values(column_level)
        df = df.copy(deep=False)
        df.columns = new_columns

    if (index is None) and (column_names is None):
        column_names = slice(None)
        index = []

    elif (index is not None) and (column_names is not None):
        column_names = _select_index([column_names], df, axis="columns")
        index = _select_index([index], df, axis="columns")
        index = df.columns[index]

    elif (index is None) and (column_names is not None):
        column_names = _select_index([column_names], df, axis="columns")
        index = _index_converter(column_names, df.columns)
        index = pd.Index(pd.unique(index))
        index = index.get_indexer(range(df.columns.size)) == -1
        index = df.columns[index]

    elif (index is not None) and (column_names is None):
        index = _select_index([index], df, axis="columns")
        column_names = _index_converter(index, df.columns)
        column_names = pd.Index(pd.unique(column_names))
        column_names = column_names.get_indexer(range(df.columns.size)) == -1
        column_names = column_names.nonzero()[0]
        if not column_names.size:
            column_names = None
        index = df.columns[index]

    if column_names is not None:
        column_names = _index_converter(column_names, df.columns)
        if not column_names.size:
            raise ValueError("pivot_longer() requires at least one column to pivot.")

    if column_names is None:
        return None
    # ideally index names should be unique
    # it is the column_names that may be duplicated
    # since we are ultimately flipping them into long form
    index = {name: df[name]._values for name in index}
    # When every column is pivoted in its original order, `df` is still the
    # caller's frame. Any later `df.columns = ...` must first make a shallow
    # copy when `df_copied` is False, or it renames the caller's columns.
    df_copied = column_level is not None
    if not (
        column_names.size == df.columns.size
        and np.array_equal(column_names, np.arange(df.columns.size))
    ):
        df = df.iloc[:, column_names]
        df_copied = True

    if names_to is not None:
        if isinstance(names_to, str):
            names_to = [names_to]
        elif isinstance(names_to, tuple):
            names_to = [*names_to]

        check("names_to", names_to, [list, str, tuple])

        uniques = set()
        for word in names_to:
            check(f"'{word}' in names_to", word, [str])
            if (word in uniques) and (word != ".value"):
                raise ValueError(f"'{word}' is duplicated in names_to.")
            uniques.add(word)

    else:
        if not any((names_sep, names_pattern)):
            names_to = ["variable"]

    check("values_to", values_to, [str, list, tuple])
    if isinstance(values_to, (list, tuple)):
        if not isinstance(names_pattern, (list, tuple)):
            raise TypeError(
                "values_to can be a list/tuple only if names_pattern is a list/tuple."
            )
        if index:
            exclude = set(values_to).intersection(index)
            if exclude:
                raise ValueError(
                    f"Labels {(*exclude,)} in values_to already exist as "
                    "column labels assigned to the dataframe's "
                    "index parameter. Kindly use unique labels."
                )
    if (
        (names_sep is None)
        and (names_pattern is None)
        and index
        and (values_to in index)
    ):
        raise ValueError(
            "The argument provided to values_to "
            "already exist as a column label "
            "assigned to the dataframe's index parameter. "
            "Kindly use a unique label."
        )

    if names_sep and names_pattern:
        raise ValueError("Only one of names_pattern or names_sep should be provided.")

    if names_pattern is not None:
        check("names_pattern", names_pattern, [str, Pattern, list, tuple, dict])
        if isinstance(names_pattern, (str, Pattern)):
            regex = re.compile(names_pattern)
            if names_to is None:
                if regex.groupindex:
                    names_to = regex.groupindex.keys()
                    names_to = [
                        (".value" if ("_" in name) and (len(set(name)) == 1) else name)
                        for name in names_to
                    ]
                    len_names_to = len(names_to)
                else:
                    raise ValueError("Kindly provide values for names_to.")
            else:
                len_names_to = len(names_to)
            if len_names_to != regex.groups:
                raise ValueError(
                    f"The length of names_to does not match "
                    "the number of groups in names_pattern. "
                    f"The length of names_to is {len_names_to} "
                    "while the number of groups in the regex "
                    f"is {regex.groups}."
                )

        elif isinstance(names_pattern, (list, tuple)):
            if names_to is None:
                raise ValueError("Kindly provide values for names_to.")
            for word in names_pattern:
                check(f"'{word}' in names_pattern", word, [str, Pattern])
            len_names_to = len(names_to)
            if len(names_pattern) != len_names_to:
                raise ValueError(
                    f"The length of names_to does not match "
                    "the number of regexes in names_pattern. "
                    f"The length of names_to is {len_names_to} "
                    f"while the number of regexes is {len(names_pattern)}."
                )

            if names_to and (".value" in names_to):
                raise ValueError(
                    ".value is not accepted in names_to "
                    "if names_pattern is a list/tuple."
                )

            if isinstance(values_to, (list, tuple)):
                if len(values_to) != len(names_pattern):
                    raise ValueError(
                        f"The length of values_to does not match "
                        "the number of regexes in names_pattern. "
                        f"The length of values_to is {len(values_to)} "
                        f"while the number of regexes is {len(names_pattern)}."
                    )
                uniques = set()
                for word in values_to:
                    check(f"{word} in values_to", word, [str])
                    if word in names_to:
                        raise ValueError(
                            f"'{word}' in values_to already exists in names_to."
                        )

                    if word in uniques:
                        raise ValueError(f"'{word}' is duplicated in values_to.")
                    uniques.add(word)
        # outer keys belong to names_to
        # if the values are dicts,
        # then the inner key belongs to values_to
        # inner keys should not exist in the outer keys
        # non keys belong to names_pattern
        elif isinstance(names_pattern, dict):
            if names_to is not None:
                raise ValueError(
                    "names_to should be None when names_pattern is a dictionary"
                )
            for key, value in names_pattern.items():
                check(f"'{key}' in names_pattern", key, [str])
                if index and (key in index):
                    raise ValueError(
                        f"'{key}' in the names_pattern dictionary "
                        "already exists as a column label "
                        "assigned to the index parameter. "
                        "Kindly use a unique name"
                    )
            names_to = list(names_pattern)
            is_dict = (isinstance(arg, dict) for _, arg in names_pattern.items())
            if all(is_dict):
                values_to = []
                patterns = []
                for key, value in names_pattern.items():
                    if len(value) != 1:
                        raise ValueError(
                            "The length of the dictionary paired "
                            f"with '{key}' in names_pattern "
                            "should be length 1, instead got "
                            f"{len(value)}"
                        )
                    for k, v in value.items():
                        if not isinstance(k, str):
                            raise TypeError(
                                "The key in the nested dictionary "
                                f"for '{key}' in names_pattern "
                                "should be a string, instead got {type(k)}"
                            )
                        if k in names_pattern:
                            raise ValueError(
                                f"'{k}' in the nested dictionary "
                                "already exists as one of the main "
                                "keys in names_pattern"
                            )
                        if index and (k in index):
                            raise ValueError(
                                f"'{k}' in the nested dictionary "
                                "already exists as a column label "
                                "assigned to the index parameter. "
                                "Kindly use a unique name"
                            )
                        check(
                            f"The value paired with '{k}' "
                            "in the nested dictionary in names_pattern",
                            v,
                            [str, Pattern],
                        )
                        patterns.append(v)
                        values_to.append(k)
            else:
                patterns = []
                for key, value in names_pattern.items():
                    check(
                        f"The value paired with '{key}' "
                        "in the names_pattern dictionary",
                        value,
                        [str, Pattern],
                    )

                    patterns.append(value)
            names_pattern = patterns
            patterns = None

    if names_sep is not None:
        check("names_sep", names_sep, [str, Pattern])
        if names_to is None:
            raise ValueError("Kindly provide values for names_to.")

    dot_value = (names_to is not None) and (
        (".value" in names_to) or (isinstance(names_pattern, (list, tuple)))
    )

    # avoid duplicate columns in the final output
    if (names_to is not None) and (not dot_value):
        if values_to in names_to:
            raise ValueError(
                "The argument provided for values_to "
                "already exists in names_to; "
                "Kindly use a unique name."
            )
        # idea is that if there is no `.value`
        # then the label should not exist in the index
        # there is no need to check the columns
        # since that is what we are replacing with names_to
        if index:
            exclude = set(names_to).intersection(index)
            if exclude:
                raise ValueError(
                    f"Labels {(*exclude,)} in names_to already exist "
                    "as column labels assigned to the dataframe's "
                    "index parameter. Kindly provide unique label(s)."
                )

    check("dropna", dropna, [bool])

    check("sort_by_appearance", sort_by_appearance, [bool])

    check("ignore_index", ignore_index, [bool])

    if isinstance(df.columns, pd.MultiIndex):
        if not any(df.columns.names):
            if len(names_to) == 1:
                names = [f"{names_to[0]}_{i}" for i in range(df.columns.nlevels)]
                if not df_copied:
                    df = df.copy(deep=False)
                df.columns = df.columns.set_names(names)
            elif len(names_to) == df.columns.nlevels:
                if not df_copied:
                    df = df.copy(deep=False)
                df.columns = df.columns.set_names(names_to)
            else:
                raise ValueError(
                    "The length of names_to does not match "
                    "the number of levels in the columns. "
                    f"names_to has a length of {len(names_to)}, "
                    "while the number of column levels is "
                    f"{df.columns.nlevels}."
                )
        elif None in df.columns.names:
            raise ValueError(
                "Kindly ensure there is no None in the names for the column levels."
            )
    elif (
        not isinstance(df.columns, pd.MultiIndex)
        and not any((names_sep, names_pattern))
        and (not df.columns.names[0])
    ):
        if not df_copied:
            df = df.copy(deep=False)
        df.columns = pd.Index(df.columns, name=names_to[0])

    return (
        df,
        index,
        names_to,
        values_to,
        names_sep,
        names_pattern,
        names_transform,
        dropna,
        sort_by_appearance,
        ignore_index,
    )


def _computations_pivot_longer(
    df: pd.DataFrame,
    index: Any,
    column_names: Any,
    names_to: list | tuple | str | None,
    values_to: str,
    column_level: int | str,
    names_sep: str | Pattern,
    names_pattern: list | tuple | str | Pattern | None,
    names_transform: str | Callable | dict | None,
    dropna: bool,
    sort_by_appearance: bool,
    ignore_index: bool,
) -> pd.DataFrame:
    """
    This is where the final dataframe in long form is created.
    """
    # the core idea for the combination/reshape
    # is that the index will be tiled, while the rest will be repeated
    # where necessary ------->
    # if index is [1,2,3] then tiling makes it [1,2,3,1,2,3,...]
    # for column names, if it is [1,2,3], then repeats [1,1,1,2,2,2,3,3,3]
    # if sort_by_appearance is True, then the index will be repeated,
    # while the rest will be tiled ------------>
    # if index is [1,2,3] then repeats [1,1,1,2,2,2,3,3,3]
    # if column_names is [1,2,3] then tiling makes it [1,2,3,1,2,3,...]
    # for performance reasons, we dump down into arrays,
    # and build a new dataframe, with copy = False
    # since we have already made a copy of the original df

    checks = _data_checks_pivot_longer(
        df=df,
        index=index,
        column_names=column_names,
        column_level=column_level,
        names_to=names_to,
        values_to=values_to,
        names_sep=names_sep,
        names_pattern=names_pattern,
        names_transform=names_transform,
        dropna=dropna,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
    )

    if checks is None:
        return df

    (
        df,
        index,
        names_to,
        values_to,
        names_sep,
        names_pattern,
        names_transform,
        dropna,
        sort_by_appearance,
        ignore_index,
    ) = checks
    if all((names_pattern is None, names_sep is None)):
        spec = df.columns
        others = spec.names
        spec = {name: spec.get_level_values(name) for name in spec.names}
        spec = pd.DataFrame(spec, copy=False)
        spec[".value"] = values_to
        if names_transform is not None:
            spec = _names_transform(
                spec=spec, others=others, names_transform=names_transform
            )
        return _pivot_longer_dot_value(
            df=df,
            index=index,
            others=others,
            sort_by_appearance=sort_by_appearance,
            ignore_index=ignore_index,
            dropna=dropna,
            spec=spec,
        )

    if names_sep is not None:
        return _pivot_longer_names_sep(
            df=df,
            index=index,
            names_to=names_to,
            names_sep=names_sep,
            names_transform=names_transform,
            values_to=values_to,
            dropna=dropna,
            sort_by_appearance=sort_by_appearance,
            ignore_index=ignore_index,
        )

    if isinstance(names_pattern, (str, Pattern)):
        return _pivot_longer_names_pattern_str(
            df=df,
            index=index,
            names_to=names_to,
            names_pattern=names_pattern,
            names_transform=names_transform,
            values_to=values_to,
            dropna=dropna,
            sort_by_appearance=sort_by_appearance,
            ignore_index=ignore_index,
        )

    if isinstance(values_to, (list, tuple)):
        return _pivot_longer_values_to_sequence(
            df=df,
            index=index,
            names_to=names_to,
            names_pattern=names_pattern,
            names_transform=names_transform,
            dropna=dropna,
            sort_by_appearance=sort_by_appearance,
            values_to=values_to,
            ignore_index=ignore_index,
        )

    return _pivot_longer_names_pattern_sequence(
        df=df,
        index=index,
        names_to=names_to,
        names_pattern=names_pattern,
        dropna=dropna,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
    )


def _pivot_longer_values_to_sequence(
    df: pd.DataFrame,
    index: dict,
    names_to: list,
    names_pattern: list | tuple,
    names_transform: str | Callable | dict | None,
    dropna: bool,
    sort_by_appearance: bool,
    values_to: list | tuple,
    ignore_index: bool,
) -> pd.DataFrame:
    """
    This takes care of pivoting scenarios where
    values_to is a list/tuple.
    """
    columns = df.columns
    booleans = [
        columns.str.contains(regex, na=False, regex=True) for regex in names_pattern
    ]
    # within each match, check the individual matches
    # and raise an error if any is False
    boolean_masks = (arr.any().item() for arr in booleans)
    boolean_masks = zip(names_pattern, boolean_masks)
    boolean_masks = (name for name, mask in boolean_masks if not mask)
    for pattern in boolean_masks:
        raise ValueError(f"No match was returned for the regex {pattern}")
    values = np.select(booleans, values_to, None)
    columns = np.select(booleans, names_to, None)
    # only matched columns are retained
    booleans = pd.notna(values)
    df = df.loc[:, booleans]
    values = values[booleans]
    columns = columns[booleans]
    # the aim is to ensure that values_to and names_to
    # are properly paired
    # let's take an example from SO
    # https://stackoverflow.com/q/51519101/7175713
    # In [6]: multiple_values_to
    #       City    State      Name  Mango  Orange  Watermelon  Gin  Vodka
    # 0  Houston    Texas      Aria      4      10          40   16     20
    # 1   Austin    Texas  Penelope     10       8          99  200     33
    # 2   Hoover  Alabama      Niko     90      14          43   34     18

    ###
    #  multiple_values_to.pivot_longer(
    #     index=["City", "State"],
    #     column_names=slice("Mango", "Vodka"),
    #     names_to=("Fruit", "Drink"),
    #     values_to=("Pounds", "Ounces"),
    #     names_pattern=[r"M|O|W", r"G|V"],
    #     names_transform={"Fruit": "category", "Drink": "category"},
    # )

    # from the above, we can see the expected pairing
    # values_to > names_to > column_names
    # pounds->fruits->[mango, orange, watermelon]
    # ounces->drink->[gin, vodka]
    # there are only two columns for ounces, drink
    # compared to three columns for pounds, fruit
    # we need to properly pair these entries
    # in the final spec DataFrame
    # to match pounds, fruit
    # that is what the code below covers
    # with a combination of zip and zip_longest
    # pairing the columns with zip_longest we get:
    # [(mango, gin), (orange, vodka), (watermelon, None)]
    # we then pair appropriately with (pounds, ounces)
    # and (fruit, drink)
    # which ultimately gives us this spec:
    #    .value       Fruit  Drink
    # 0  Pounds       Mango    Gin
    # 1  Pounds      Orange  Vodka
    # 2  Pounds  Watermelon   None
    # 3  Ounces       Mango    Gin
    # 4  Ounces      Orange  Vodka

    spec = pd.DataFrame({".value": values, "others": columns, ".name": df.columns})
    grouped = spec.groupby("others", sort=False, observed=True, dropna=False)
    spec.index = grouped.cumcount()
    selection = grouped[".name"]
    selection = [arr.rename(key) for key, arr in selection]
    selection = pd.concat(selection, axis=1, sort=False)
    spec = spec.join(selection, how="left").loc[:, [".value", *names_to]]
    if names_transform is not None:
        spec = _names_transform(
            spec=spec, others=[*names_to], names_transform=names_transform
        )
    return _pivot_longer_dot_value(
        df=df,
        index=index,
        others=[*names_to],
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
        dropna=dropna,
        spec=spec,
    )


def _pivot_longer_names_pattern_sequence(
    df: pd.DataFrame,
    index: dict,
    names_to: list,
    names_pattern: list | tuple,
    dropna: bool,
    sort_by_appearance: bool,
    ignore_index: bool,
) -> pd.DataFrame:
    """
    This takes care of pivoting scenarios where
    names_pattern is provided, and is a list/tuple.
    """
    columns = df.columns
    booleans = [
        columns.str.contains(regex, na=False, regex=True) for regex in names_pattern
    ]
    # within each match, check the individual matches
    # and raise an error if any is False
    boolean_masks = (arr.any().item() for arr in booleans)
    boolean_masks = zip(names_pattern, boolean_masks)
    boolean_masks = (name for name, mask in boolean_masks if not mask)
    for pattern in boolean_masks:
        raise ValueError(f"No match was returned for the regex {pattern}")
    values = np.select(booleans, names_to, None)
    # only matched columns are retained
    booleans = pd.notna(values)
    df = df.loc[:, booleans]
    values = values[booleans]
    spec = {".value": values}
    spec = pd.DataFrame(spec, copy=False)
    return _pivot_longer_dot_value(
        df=df,
        index=index,
        others=None,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
        dropna=dropna,
        spec=spec,
    )


def _pivot_longer_names_pattern_str(
    df: pd.DataFrame,
    index: dict,
    names_to: list,
    names_pattern: str | Pattern,
    names_transform: bool,
    values_to: str,
    dropna: bool,
    sort_by_appearance: bool,
    ignore_index: bool,
) -> pd.DataFrame:
    """
    This takes care of pivoting scenarios where
    names_pattern is provided, and is a string/regex.
    """
    spec = df.columns.str.extract(names_pattern, expand=True)

    nulls_found = spec.isna()

    if nulls_found.any(axis=None):
        no_match = df.columns[nulls_found.any(axis="columns")]
        raise ValueError(
            f"Column labels {(*no_match,)} "
            "could not be matched with any of the groups "
            "in the provided regex. Kindly provide a regular expression "
            "(with the correct groups) that matches all labels in the columns."
        )

    if ".value" in names_to:
        spec, index, others = _dot_value_extra_checks(
            index=index, names_to=names_to, spec=spec
        )
    else:
        spec.columns = names_to
        spec[".value"] = values_to
        others = [name for name in spec if name != ".value"]
    if names_transform is not None:
        spec = _names_transform(
            spec=spec, others=others, names_transform=names_transform
        )
    return _pivot_longer_dot_value(
        df=df,
        index=index,
        others=others,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
        dropna=dropna,
        spec=spec,
    )


def _pivot_longer_names_sep(
    df: pd.DataFrame,
    index: dict,
    names_to: list,
    names_sep: str | Pattern,
    values_to: str,
    names_transform: str | dict | Callable | None,
    dropna: bool,
    sort_by_appearance: bool,
    ignore_index: bool,
) -> pd.DataFrame:
    """
    This takes care of pivoting scenarios where
    names_sep is provided.
    """

    spec = pd.Series(df.columns).str.split(names_sep, expand=True)
    len_spec_columns = len(spec.columns)
    len_names_to = len(names_to)

    if len_names_to != len_spec_columns:
        raise ValueError(
            f"The length of names_to does not match "
            "the number of levels extracted. "
            f"The length of names_to is {len_names_to} "
            "while the number of levels extracted is "
            f"{len_spec_columns}."
        )

    if ".value" in names_to:
        spec, index, others = _dot_value_extra_checks(
            index=index, names_to=names_to, spec=spec
        )
    else:
        spec.columns = names_to
        spec[".value"] = values_to
        others = [name for name in spec if name != ".value"]
    if names_transform is not None:
        spec = _names_transform(
            spec=spec, others=others, names_transform=names_transform
        )
    return _pivot_longer_dot_value(
        df=df,
        index=index,
        others=others,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
        dropna=dropna,
        spec=spec,
    )


def _pivot_longer_dot_value(
    df: pd.DataFrame,
    spec: pd.DataFrame,
    index: dict,
    others: list,
    sort_by_appearance: bool,
    ignore_index: bool,
    dropna: bool,
) -> pd.DataFrame:
    """
    Pivots the dataframe into the final form,
    for scenarios where names_pattern is a string/regex,
    or names_sep is provided, and .value is in names_to.

    Returns a DataFrame.
    """
    if not others:
        return _stack_dot_value_only(
            spec=spec,
            df=df,
            index=index,
            ignore_index=ignore_index,
            sort_by_appearance=sort_by_appearance,
            dropna=dropna,
        )
    return _stack_dot_value(
        spec=spec,
        others=others,
        df=df,
        index=index,
        ignore_index=ignore_index,
        sort_by_appearance=sort_by_appearance,
        dropna=dropna,
    )


def _dot_value_extra_checks(
    index: dict,
    names_to: list,
    spec: pd.DataFrame,
) -> tuple:
    """
    Extra checks if '.value' is present
    in names_to.
    """

    others = [name for name in names_to if name != ".value"]
    if names_to.count(".value") > 1:
        arrays = [pos for pos, name in zip(spec.columns, names_to) if name == ".value"]
        arrays = [spec.pop(pos) for pos in arrays]
        arr = reduce(operator.add, arrays)
        if others:
            spec.columns = others
        spec[".value"] = arr
    else:
        spec.columns = names_to
    dot_value = spec[".value"].array
    _check_dot_value_collisions(
        dot_value=dot_value,
        index=index,
        others=others,
        source="names_to",
    )
    return spec, index, others


def _check_dot_value_collisions(
    dot_value: Any,
    index: dict,
    others: list,
    source: str,
) -> None:
    """Raise if output value labels collide with other output columns."""
    for word in others:
        boolean = dot_value == word
        if boolean.any():
            if source == "spec":
                raise ValueError(
                    f"Label '{word}' in the spec's `.value` column already "
                    "exists as another column label in the spec DataFrame. "
                    "Kindly provide unique label(s)."
                )
            raise ValueError(
                f"Label '{word}' in names_to already exists "
                "in the new dataframe's columns. "
                "Kindly provide unique label(s)."
            )
    if index:
        exclude = set(index).intersection(dot_value)
        if exclude:
            raise ValueError(
                f"Labels {(*exclude,)} already exist "
                "as column labels assigned to the dataframe's "
                "index parameter. Kindly provide unique label(s)."
            )


def _stack_dot_value_only(
    spec: pd.DataFrame,
    df: pd.DataFrame,
    sort_by_appearance: bool,
    index: dict,
    ignore_index: bool,
    dropna: bool,
) -> pd.DataFrame:
    """
    Flip the .value into long form.
    Applicable when only .value column exists in spec
    """
    grouped = spec.groupby(".value", sort=False, observed=True, dropna=False)
    ngroups = grouped.ngroups
    if ngroups == 1:
        return _stack_dot_value_only_single_label(
            spec=spec[".value"],
            df=df,
            sort_by_appearance=sort_by_appearance,
            index=index,
            ignore_index=ignore_index,
            dropna=dropna,
        )
    return _stack_dot_value_only_multiple_labels(
        spec=spec[".value"],
        grouped=grouped,
        index=index,
        ignore_index=ignore_index,
        df=df,
        sort_by_appearance=sort_by_appearance,
        dropna=dropna,
    )


def _stack_dot_value_only_single_label(
    spec: pd.Series,
    df: pd.DataFrame,
    sort_by_appearance: bool,
    index: dict,
    ignore_index: bool,
    dropna: bool,
) -> pd.DataFrame:
    """
    Flip the .value into long form.
    Applicable when only .value column exists in spec,
    and .value.unique==1
    """
    reps = len(spec)
    len_df = len(df)
    any_extension_array = df.dtypes.map(is_extension_array_dtype).any(axis=None).item()
    if sort_by_appearance and any_extension_array:
        contents = _build_content_extension_array(df=df)
        indexer = _build_indexer_reorder_contents(
            length=len_df,
            reps=reps,
        )
        contents = contents.take(indexer)
    elif any_extension_array:
        contents = _build_content_extension_array(df=df)
    elif sort_by_appearance:
        contents = _ravel_values(df, order="C")
    else:
        contents = _ravel_values(df, order="F")
    key = spec._values[0]
    contents = {key: contents}
    nulls = _build_nulls(contents=contents, dropna=dropna)
    index = _build_index(
        index=index,
        len_df=len_df,
        reps=reps,
        sort_by_appearance=sort_by_appearance,
    )
    df_index = _build_df_index(
        index=df.index,
        len_df=len_df,
        reps=reps,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
    )
    contents = {**index, **contents}
    df = _build_df(contents=contents, df_index=df_index)
    df = _remove_nulls_from_df(df=df, nulls=nulls, ignore_index=ignore_index)
    return df


def _stack_dot_value_only_multiple_labels(
    spec: pd.Series,
    grouped: DataFrameGroupBy,
    df: pd.DataFrame,
    sort_by_appearance: bool,
    index: dict,
    ignore_index: bool,
    dropna: bool,
) -> pd.DataFrame:
    """
    Flip the .value into long form.
    Applicable when only .value column exists in spec
    and .value.nunique > 1
    """
    # summary of implementation logic:
    # for this usecase, only .value exists,
    # there is no `ohers` ->
    # spec:
    # .value .name
    #     x     x1
    #     x     x2
    #     y     y1
    #     y     y2
    #
    # in the spec dataframe above,
    # we can see the pairing between .value and .name
    # we can also observe that there are two unique labels
    # in .value -> x and y
    # what we need to ensure is that when creating the long form
    # both x and y have the same number of entries
    # i.e if there are 2 counts of x and 3 counts of y,
    # then the final dataframe must have 3 counts of x
    # and 3 counts of y (the max size is what determines the final count)
    # if the counts of x do not match the counts of y,
    # then the label with the lesser size is augmented with
    # an array of nans
    # also, since pandas supports duplicate columns
    # we get the positions of columns,
    # instead of the column names.
    # the column labels are interleaved
    # on a first come first serve approach
    # so if we have a dataframe like below:
    #        id  x1  x2  y1  y2
    #    0   1   4   5   7  10
    #    1   2   5   6   8  11
    #    2   3   6   7   9  12
    # then x1 will pair with y1, and x2 will pair with y2
    # if the dataframe column positions were alternated, like below:
    #        id  x2  x1  y1  y2
    #    0   1   5   4   7  10
    #    1   2   6   5   8  11
    #    2   3   7   6   9  12
    # then x2 will pair with y1 and x1 will pair with y2
    # this is because `others` does not exist here -
    # `others` would have acted as a guard/combiner
    counts = grouped.size()
    reps = counts.max()
    len_df = len(df)
    contents = {}
    # Group column positions by integer group code rather than label lookups
    # so duplicate labels, missing labels (NaN/NA), and wide schemas stay O(N).
    codes = grouped.ngroup().to_numpy(dtype=np.intp, copy=False)
    order = np.argsort(codes, kind="stable")
    group_counts = np.bincount(codes, minlength=counts.size)
    offsets = np.empty(counts.size + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(group_counts, out=offsets[1:])
    # Build the homogeneous value matrix once. Group indices are positional,
    # avoiding repeated duplicate-label scans for each .value group.
    fast_values = _fast_numpy_value_matrix(df)
    if fast_values is not None:
        values_alias_input = _values_alias_input(fast_values, df)
        for idx, label in enumerate(counts.index):
            positions = order[offsets[idx] : offsets[idx + 1]]
            contents[label] = _fast_ravel_group(
                values=fast_values,
                positions=positions,
                reps=reps,
                sort_by_appearance=sort_by_appearance,
                values_alias_input=values_alias_input,
            )
    else:
        block_meta = _extract_block_metadata(df)
        indexer_box = [None]
        null_cache = {}
        for idx, label in enumerate(counts.index):
            positions = order[offsets[idx] : offsets[idx + 1]]
            contents[label] = _gather_value_group(
                positions=positions,
                reps=reps,
                len_df=len_df,
                sort_by_appearance=sort_by_appearance,
                block_meta=block_meta,
                indexer_box=indexer_box,
                null_cache=null_cache,
            )
    nulls = _build_nulls(contents=contents, dropna=dropna)
    index = _build_index(
        index=index,
        len_df=len_df,
        reps=reps,
        sort_by_appearance=sort_by_appearance,
    )
    df_index = _build_df_index(
        index=df.index,
        len_df=len_df,
        reps=reps,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
    )
    contents = {**index, **contents}
    df = _build_df(contents=contents, df_index=df_index)
    df = _remove_nulls_from_df(df=df, nulls=nulls, ignore_index=ignore_index)
    return df


def _stack_dot_value(
    spec: pd.DataFrame,
    others: list,
    df: pd.DataFrame,
    sort_by_appearance: bool,
    index: dict,
    ignore_index: bool,
    dropna: bool,
) -> pd.DataFrame:
    """
    Flip the .value into long form.
    """
    grouped = spec.groupby(".value", sort=False, observed=True, dropna=False)
    if grouped.ngroups == 1:
        return _stack_dot_value_single_label(
            spec=spec,
            index=index,
            ignore_index=ignore_index,
            sort_by_appearance=sort_by_appearance,
            df=df,
            dropna=dropna,
        )
    if spec.duplicated().any(axis=None):
        raise ValueError("spec contains duplicate entries, cannot reshape.")
    return _stack_dot_value_multiple_labels(
        spec=spec,
        grouped=grouped,
        df=df,
        others=others,
        sort_by_appearance=sort_by_appearance,
        index=index,
        ignore_index=ignore_index,
        dropna=dropna,
    )


def _stack_dot_value_single_label(
    spec: pd.DataFrame,
    df: pd.DataFrame,
    sort_by_appearance: bool,
    index: dict,
    ignore_index: bool,
    dropna: bool,
) -> pd.DataFrame:
    """
    Flip the .value into long form.
    Applicable where .value.nunique == 1
    """
    reps = len(spec)
    len_df = len(df)
    any_extension_array = df.dtypes.map(is_extension_array_dtype).any(axis=None).item()
    if sort_by_appearance and any_extension_array:
        contents = _build_content_extension_array(df=df)
        indexer = _build_indexer_reorder_contents(
            length=len_df,
            reps=reps,
        )
        contents = contents.take(indexer)
    elif any_extension_array:
        contents = _build_content_extension_array(df=df)
    elif sort_by_appearance:
        contents = _ravel_values(df, order="C")
    else:
        contents = _ravel_values(df, order="F")
    key = spec.pop(".value")
    key = key._values[0]
    contents = {key: contents}
    nulls = _build_nulls(contents=contents, dropna=dropna)
    index = _build_index(
        index=index,
        len_df=len_df,
        reps=reps,
        sort_by_appearance=sort_by_appearance,
    )
    df_index = _build_df_index(
        index=df.index,
        len_df=len_df,
        reps=reps,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
    )
    indexer = _build_indexer_for_spec(
        len_df=len_df, reps=reps, sort_by_appearance=sort_by_appearance
    )
    spec = {key: arr._values[indexer] for key, arr in spec.items()}
    contents = {**index, **spec, **contents}
    df = _build_df(contents=contents, df_index=df_index)
    df = _remove_nulls_from_df(df=df, nulls=nulls, ignore_index=ignore_index)
    return df


def _stack_dot_value_multiple_labels(
    spec: pd.DataFrame,
    grouped: DataFrameGroupBy,
    others: list,
    df: pd.DataFrame,
    sort_by_appearance: bool,
    index: dict,
    ignore_index: bool,
    dropna: bool,
) -> pd.DataFrame:
    """
    Flip the .value into long form.
    Applicable where .value.nunique > 1
    """
    # summary of implementation logic:
    # think of the `others` as a grouper
    # e.g df:
    #    Sepal.Length  Sepal.Width  Petal.Length  Petal.Width    Species
    # 0           5.1          3.5           1.4          0.2     setosa
    # 1           5.9          3.0           5.1          1.8  virginica
    # spec:
    #           .name  .value   part
    # 0  Sepal.Length  Length  Sepal
    # 1  Petal.Length  Length  Petal
    # 2   Sepal.Width   Width  Sepal
    # 3   Petal.Width   Width  Petal
    #
    # just like with _reshape_by_spec, we can see the pairing
    # between .value and the the column names('.name')
    # but also, we have a pairing for others -
    # in the spec dataframe above, it is `part`
    # we can see how `part` acts as a guard/grouper
    # for .value and .name ->
    #
    # other > .value > .name
    # Sepal-> {  Length,         Width}
    # Sepal->{[Sepal.Length, Sepal.Width]}
    # Petal->{   Length,         Width}
    # Petal->{Petal.Length,  Petal.Width}
    #
    # the above translates into this form:
    #
    # part    Length              Width
    # Sepal   Sepal.Length      Sepal.Width
    # Petal   Petal.Length      Petal.Width
    #
    # the final dataframe will contain the values for each
    # of the relevant column names
    # if there is an imbalance in the grouping,
    # then null arrays are introduced to keep things balanced
    # e.g, lets assume spec is of the form below:
    # spec:
    #           .name  .value   part
    # 0  Sepal.Length  Length  Sepal
    # 1  Petal.Length  Length  Petal
    # 2   Sepal.Width   Width  Sepal
    # 3   Petal.Width   Width  Metal
    #
    # we can see that `part` has three unique labels ->
    # Sepal -> 2 counts
    # Petal -> 1 count
    # Metal -> 1 count
    #
    # obviously there is an imbalance here,
    # and this reflects in the grouping
    #
    # other > .value > .name
    # Sepal-> {  Length,         Width}
    # Sepal->{[Sepal.Length, Sepal.Width]}
    # Petal->{   Length,         Width}
    # Petal->{Petal.Length,       None}
    # Metal->{   Length,         Width}
    # Metal->{    None,       Petal.Width}
    #
    # which translates into ->
    #
    # part    Length              Width
    # Sepal   Sepal.Length      Sepal.Width
    # Petal   Petal.Length      None
    # Metal   None              Petal.Width
    #
    # Based on the grouping above,
    # when creating the final DataFrame,
    # the entries with None will be filled with null arrays
    # to keep the balance
    #
    # if .value is just a single label
    # we can shortcut all the approach above
    # also, we use column positions, instead of column names
    # since pandas supports duplicate columns
    # also the combination of .value and others should be unique
    # identification per label in other should be clear/distinct
    positions = grouped.ngroup()
    _value = grouped._grouper.result_index
    grouped = spec.groupby(others, sort=False, observed=True, dropna=False)
    positions_ = grouped.ngroup()
    _others = grouped._grouper.result_index
    len_df = len(df)
    reps = _others.size
    n_values = _value.size
    # Map each (.value, others) pair directly to its source column position
    # (-1 denotes a missing combination), avoiding MultiIndex reindex/sort_index.
    pos_val = positions.to_numpy(dtype=np.intp, copy=False)
    pos_other = positions_.to_numpy(dtype=np.intp, copy=False)
    col_map = np.full((n_values, reps), -1, dtype=np.intp)
    col_map[pos_val, pos_other] = np.arange(pos_val.size, dtype=np.intp)
    contents = {}
    fast_values = _fast_numpy_value_matrix(df)
    if fast_values is not None:
        values_alias_input = _values_alias_input(fast_values, df)
        na_dtype = (
            fast_values.dtype
            if np.issubdtype(fast_values.dtype, np.floating)
            else np.dtype(np.float64)
        )
        for label in range(n_values):
            contents[_value[label]] = _fast_ravel_group(
                values=fast_values,
                positions=col_map[label],
                reps=reps,
                sort_by_appearance=sort_by_appearance,
                values_alias_input=values_alias_input,
                na_dtype=na_dtype,
            )
    else:
        block_meta = _extract_block_metadata(df)
        indexer_box = [None]
        null_cache = {}
        for label in range(n_values):
            contents[_value[label]] = _gather_value_group(
                positions=col_map[label],
                reps=reps,
                len_df=len_df,
                sort_by_appearance=sort_by_appearance,
                block_meta=block_meta,
                indexer_box=indexer_box,
                null_cache=null_cache,
            )
    nulls = _build_nulls(contents=contents, dropna=dropna)
    index = _build_index(
        index=index,
        len_df=len_df,
        reps=reps,
        sort_by_appearance=sort_by_appearance,
    )
    df_index = _build_df_index(
        index=df.index,
        len_df=len_df,
        reps=reps,
        sort_by_appearance=sort_by_appearance,
        ignore_index=ignore_index,
    )
    indexer = _build_indexer_for_spec(
        len_df=len_df, reps=reps, sort_by_appearance=sort_by_appearance
    )
    spec = grouped._grouper.result_index
    spec = {key: spec.get_level_values(key) for key in spec.names}
    spec = {key: arr._values for key, arr in spec.items()}
    spec = {key: arr[indexer] for key, arr in spec.items()}
    contents = {**index, **spec, **contents}
    df = _build_df(contents=contents, df_index=df_index)
    df = _remove_nulls_from_df(df=df, nulls=nulls, ignore_index=ignore_index)
    return df


def _build_indexer_for_spec(
    len_df: int, reps: int, sort_by_appearance: bool
) -> np.ndarray:
    """Build indexer for reordering arrays in spec"""
    indexer = np.arange(reps)
    if sort_by_appearance:
        return np.tile(indexer, len_df)
    return indexer.repeat(len_df)


def _build_indexer_reorder_contents(length: int, reps: int) -> np.ndarray:
    """Build indexer for reordering arrays in contents.

    Raises ValueError if reps <= 0, matching the original
    implementation's error contract (see Issue #1655 - this PR is
    performance-only and must not silently change error behavior).

    For degenerate shapes (length < 1 or reps == 1), builds the
    index directly via arange rather than broadcasting.

    For wide frames (reps >= 8), uses a broadcast formulation that
    constructs the row-by-column offsets directly with a single
    output allocation, reducing peak memory relative to the
    reshape/Fortran-ravel path which temporarily holds roughly
    twice the output size.

    For tall frames with few repetitions (reps < 8), retains the
    original reshape/Fortran-ravel path which is faster in this
    regime since building and broadcasting the tall rows ruler
    costs more than the temporary copy.
    """
    if reps <= 0:
        raise ValueError(f"reps must be a positive integer, got {reps}.")
    if length < 1 or reps == 1:
        return np.arange(length * reps)
    if reps < 8:
        # Tall frames with few reps: reshape path is faster here
        indexer = np.arange(length * reps)
        indexer = indexer.reshape((reps, -1))
        return indexer.ravel(order="F")
    # Wide frames (reps >= 8): single allocation reduces peak memory
    rows = np.arange(length)[:, None]
    columns = np.arange(reps) * length
    return np.add(rows, columns).ravel()


def _build_content_extension_array(df: pd.DataFrame) -> np.ndarray:
    """Build content array for extension arrays"""
    df = [arr._values for _, arr in df.items()]
    df = concat_compat(df)
    return df


def _ravel_values(df: pd.DataFrame, order: str):
    """Flatten values without exposing a view of the input frame."""
    values = df._values
    flat = values.ravel(order=order)
    if np.may_share_memory(
        getattr(flat, "_ndarray", flat), getattr(values, "_ndarray", values)
    ):
        flat = flat.copy()
    return flat


def _fast_numpy_value_matrix(df: pd.DataFrame) -> np.ndarray | None:
    """Return a homogeneous NumPy value matrix, or request the legacy path.

    Extension and mixed dtypes retain their existing per-label behavior.
    """
    dtypes = df.dtypes
    if dtypes.empty or dtypes.nunique() != 1:
        return None
    if not isinstance(dtypes.iloc[0], np.dtype):
        return None
    values = df._values
    if not isinstance(values, np.ndarray):
        return None
    return values


def _values_alias_input(values: np.ndarray | None, df: pd.DataFrame) -> bool:
    """Whether the homogeneous NumPy matrix overlaps the input frame's blocks.

    Consolidating fragmented pandas blocks creates a fresh array, so views
    into that array do not mutate the original frame. Inspect once per input,
    not once for every value group.
    """
    if values is None:
        return False
    return any(np.may_share_memory(values, block.values) for block in df._mgr.blocks)


def _fast_ravel_group(
    values: np.ndarray,
    positions: np.ndarray,
    reps: int,
    sort_by_appearance: bool,
    values_alias_input: bool = True,
    na_dtype: np.dtype = np.dtype(np.float64),
) -> np.ndarray:
    """Flatten one positional value group without retaining source views.

    Contiguous column groups use a view prior to flattening; other groups
    require a single positional gather. If some groups are shorter than the
    widest group (or contain missing ``-1`` slots), pad missing columns in the
    same order and dtype as the legacy path.
    """
    positions = np.asarray(positions, dtype=np.intp)
    if (positions < 0).any():
        if values.shape[0] == 0:
            common = find_common_type([values.dtype, na_dtype])
            return np.empty(0, dtype=common)
        nan_col = np.full(values.shape[0], np.nan, dtype=na_dtype)
        parts = [
            values[:, position] if position >= 0 else nan_col for position in positions
        ]
        flat = concat_compat(parts)
        if sort_by_appearance:
            flat = flat.reshape((values.shape[0], reps), order="F").ravel(order="C")
        return flat
    if positions.size < reps:
        # concat_compat preserves the legacy dtype/padding semantics, and
        # creates a fresh array. Avoid a needless positional gather first.
        parts = [values[:, position] for position in positions]
        parts.append(np.full(values.shape[0] * (reps - positions.size), np.nan))
        flat = concat_compat(parts)
        if sort_by_appearance:
            flat = flat.reshape((values.shape[0], reps), order="F").ravel(order="C")
        return flat
    if positions.size == 1:
        columns = values[:, positions[0] : positions[0] + 1]
    elif np.all(np.diff(positions) == 1):
        columns = values[:, positions[0] : positions[-1] + 1]
    else:
        columns = values[:, positions]
    flat = columns.ravel(order="C" if sort_by_appearance else "F")
    # Pandas Copy-on-Write cannot guard raw NumPy views of its input blocks.
    # Consolidated frames already own a separate matrix; do not copy twice.
    if values_alias_input and np.may_share_memory(flat, values):
        flat = flat.copy()
    return flat


# The block-aware gather below reads pandas internals: `df._mgr.blocks`,
# `Block.mgr_locs.as_array`, and `._ndarray` / `._simple_new` on
# DatetimeArray and TimedeltaArray. It assumes 2D blocks hold only a NumPy
# array, DatetimeArray or TimedeltaArray, and that other extension arrays sit
# in 1D blocks, as in pandas>=3.0.0 (the floor in pyproject.toml). The parity
# and aliasing tests in tests/functions/test_pivot_longer_performance.py
# guard these assumptions across pandas upgrades.
def _extract_block_metadata(df: pd.DataFrame) -> tuple:
    """Extract per-column block coordinates once without allocating Series."""
    ncols = df.shape[1]
    col_bid = np.empty(ncols, dtype=np.intp)
    col_bpos = np.empty(ncols, dtype=np.intp)
    col_is_ext = np.empty(ncols, dtype=bool)
    block_values = []
    block_ndim = []
    block_is_ndarray = []
    block_is_fast_2d = []
    for bid, blk in enumerate(df._mgr.blocks):
        vals = blk.values
        locs = blk.mgr_locs.as_array
        is_ndarray = isinstance(vals, np.ndarray)
        is_ext = is_extension_array_dtype(vals.dtype)
        ndim = vals.ndim
        block_values.append(vals)
        block_ndim.append(ndim)
        block_is_ndarray.append(is_ndarray)
        block_is_fast_2d.append(
            ndim == 2
            and (
                is_ndarray
                or isinstance(vals, (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray))
            )
        )
        col_bid[locs] = bid
        col_is_ext[locs] = is_ext
        if ndim == 1:
            col_bpos[locs[0]] = 0
        else:
            col_bpos[locs] = np.arange(len(locs), dtype=np.intp)
    return (
        block_values,
        block_ndim,
        block_is_ndarray,
        block_is_fast_2d,
        col_bid,
        col_bpos,
        col_is_ext,
    )


def _reindex_na_dtype(block_values: list) -> np.dtype:
    """NaN dtype for missing (.value, names) slots, as `DataFrame.reindex` chose it.

    The old path filled these slots with `df.reindex(columns=...)`. Its
    `BlockManager._make_na_block` takes the common dtype of all the frame's
    blocks, not just the group's, and keeps it for the NaN fill only if it is
    floating (GH45857); otherwise the fill is float64. So an all-float32 frame
    pads with float32 NaN, and one float32 group in a float64 frame does not.
    """
    if not block_values:
        return np.dtype(np.float64)
    common = find_common_type([vals.dtype for vals in block_values])
    dtype_type = getattr(common, "type", None)
    if isinstance(dtype_type, type) and np.issubdtype(dtype_type, np.floating):
        return np.dtype(dtype_type)
    return np.dtype(np.float64)


def _gather_value_group(
    positions: np.ndarray,
    reps: int,
    len_df: int,
    sort_by_appearance: bool,
    block_meta: tuple,
    indexer_box: list,
    null_cache: dict,
):
    """Gather and flatten one positional .value group from DataFrame blocks.

    Handles three regimes without per-label DataFrame slicing or reindexing:
    1. All columns reside in a single 2D ndarray / DatetimeArray / TimedeltaArray block.
    2. All columns reside in 2D NumPy blocks with a compatible numeric/bool dtype.
    3. Extension arrays, mixed NumPy+extension, object upcasts, or missing slots via
       direct block extraction and ``concat_compat``.
    """
    (
        block_values,
        block_ndim,
        block_is_ndarray,
        block_is_fast_2d,
        col_bid,
        col_bpos,
        col_is_ext,
    ) = block_meta
    pos = np.asarray(positions, dtype=np.intp)
    n_pos = pos.size
    has_neg = bool((pos < 0).any())
    has_missing = has_neg or (n_pos < reps)

    if not has_missing:
        bids = col_bid[pos]
        first_bid = int(bids[0])
        # Fast path 1: single 2D ndarray, DatetimeArray, or TimedeltaArray block.
        if block_is_fast_2d[first_bid] and (n_pos == 1 or np.all(bids == first_bid)):
            bvals = block_values[first_bid]
            bpos = col_bpos[pos]
            raw = bvals if block_is_ndarray[first_bid] else bvals._ndarray
            if n_pos == 1:
                sub = raw[bpos[0] : bpos[0] + 1]
                contiguous = True
            elif bpos[-1] - bpos[0] + 1 == n_pos and np.all(np.diff(bpos) == 1):
                sub = raw[bpos[0] : bpos[-1] + 1]
                contiguous = True
            else:
                sub = raw[bpos]
                contiguous = False
            # Block storage is (n_blk_cols, len_df), transposed vs (len_df, n_pos).
            flat = sub.ravel(order="F" if sort_by_appearance else "C")
            if contiguous and np.may_share_memory(flat, raw):
                flat = flat.copy()
            if not block_is_ndarray[first_bid]:
                return type(bvals)._simple_new(flat, dtype=bvals.dtype)
            return flat

        # Fast path 2: multiple 2D NumPy blocks with a numeric/bool common dtype.
        if not col_is_ext[pos].any():
            uniq_bids = np.unique(bids)
            if all(
                block_is_ndarray[int(b)] and block_ndim[int(b)] == 2 for b in uniq_bids
            ):
                common = find_common_type(
                    [block_values[int(b)].dtype for b in uniq_bids]
                )
                if isinstance(common, np.dtype) and common.kind in (
                    "b",
                    "i",
                    "u",
                    "f",
                    "c",
                ):
                    if sort_by_appearance:
                        out = np.empty((len_df, n_pos), dtype=common)
                        for b in uniq_bids:
                            mask = bids == b
                            out[:, mask] = block_values[int(b)][col_bpos[pos[mask]]].T
                        return out.ravel(order="C")
                    out = np.empty((n_pos, len_df), dtype=common)
                    for b in uniq_bids:
                        mask = bids == b
                        out[mask] = block_values[int(b)][col_bpos[pos[mask]]]
                    return out.ravel(order="C")

    # General path: extension arrays, mixed dtypes, object upcasts, or missing slots.
    # Missing (.value, names) slots came from `df.reindex`; see _reindex_na_dtype.
    if has_neg:
        na_dtype = null_cache.get("_na_dtype")
        if na_dtype is None:
            na_dtype = _reindex_na_dtype(block_values)
            null_cache["_na_dtype"] = na_dtype
        cache_key = (len_df, na_dtype)
        nan_col = null_cache.get(cache_key)
        if nan_col is None:
            nan_col = np.full(len_df, np.nan, dtype=na_dtype)
            null_cache[cache_key] = nan_col
        parts = []
        any_ext = False
        for p in pos:
            if p >= 0:
                bid = int(col_bid[p])
                vals = block_values[bid]
                parts.append(vals if block_ndim[bid] == 1 else vals[int(col_bpos[p])])
                if col_is_ext[p]:
                    any_ext = True
            else:
                parts.append(nan_col)
    else:
        parts = []
        for p in pos:
            bid = int(col_bid[p])
            vals = block_values[bid]
            parts.append(vals if block_ndim[bid] == 1 else vals[int(col_bpos[p])])
        any_ext = bool(col_is_ext[pos].any())
        if n_pos < reps:
            # A short .value-only group was padded with `np.full(..., np.nan)`,
            # always float64, and `concat_compat` chose the result dtype. Doing
            # the same gives the old dtype, e.g. Int64 + float64 NaN -> Float64.
            pad_len = len_df * (reps - n_pos)
            cache_key = (pad_len, np.dtype(np.float64))
            nan_pad = null_cache.get(cache_key)
            if nan_pad is None:
                nan_pad = np.full(pad_len, np.nan)
                null_cache[cache_key] = nan_pad
            parts.append(nan_pad)

    if len(parts) == 1:
        flat = parts[0].copy()
    elif (
        len_df == 0
        and has_neg
        and not any_ext
        and all(isinstance(part, np.ndarray) for part in parts)
    ):
        flat = np.empty(0, dtype=find_common_type([part.dtype for part in parts]))
    else:
        flat = concat_compat(parts)

    if sort_by_appearance:
        if any_ext or is_extension_array_dtype(flat.dtype):
            if indexer_box[0] is None:
                indexer_box[0] = _build_indexer_reorder_contents(
                    length=len_df,
                    reps=reps,
                )
            flat = flat.take(indexer_box[0])
        else:
            flat = flat.reshape((len_df, reps), order="F").ravel(order="C")
    return flat


def _build_index(index: dict, len_df: int, reps: int, sort_by_appearance: bool) -> dict:
    """Build index dictionary"""
    if not index:
        return index
    index_ = {}
    indexer = None
    for arr_name, arr in index.items():
        if is_extension_array_dtype(arr):
            if indexer is None:
                indexer = np.arange(len_df)
                if sort_by_appearance:
                    indexer = indexer.repeat(reps)
                else:
                    indexer = np.tile(indexer, reps)
            arr = arr[indexer]
        elif sort_by_appearance:
            arr = arr.repeat(reps)
        else:
            tiled = np.tile(arr, reps)
            if np.may_share_memory(
                getattr(tiled, "_ndarray", tiled), getattr(arr, "_ndarray", arr)
            ):
                tiled = tiled.copy()
            arr = tiled
        index_[arr_name] = arr
    return index_


def _build_df_index(
    index: pd.Index,
    len_df: int,
    reps: int,
    sort_by_appearance: bool,
    ignore_index: bool,
) -> pd.Index:
    """Rebuild the dataframe's index, if required"""
    if ignore_index:
        return None
    indexer = np.arange(len_df)
    if sort_by_appearance:
        indexer = indexer.repeat(reps)
    else:
        indexer = np.tile(indexer, reps)
    return index[indexer]


def _build_nulls(contents: dict, dropna: bool) -> np.ndarray | None:
    """Build nulls array"""
    if not dropna:
        return None
    arrays = iter(contents.values())
    # Own the first mask because subsequent reductions mutate it in place.
    nulls = pd.isna(next(arrays)).copy()
    for arr in arrays:
        np.logical_and(nulls, pd.isna(arr), out=nulls)
    if not nulls.any():
        return None
    return nulls


def _build_df(contents: dict, df_index: pd.Index | None) -> pd.DataFrame:
    """Build the dataframe."""
    if df_index is None:
        return pd.DataFrame(data=contents, copy=False)
    return pd.DataFrame(data=contents, index=df_index, copy=False)


def _remove_nulls_from_df(
    df: pd.DataFrame, nulls: np.ndarray, ignore_index: bool
) -> pd.DataFrame:
    """Remove nulls from the dataframe"""
    if nulls is None:
        return df
    df = df.loc[~nulls]
    if ignore_index:
        df.index = range(len(df))
    return df


def _names_transform(
    spec: pd.DataFrame, others: list, names_transform: str | Callable | dict
) -> pd.DataFrame:
    """
    Convert names extracted from the dataframe's columns
    to specified dtype(s) in names_transform.
    """
    if not others:
        return spec
    if isinstance(names_transform, dict):
        for label in others:
            dtype = names_transform.get(label)
            if not dtype:
                continue
            spec[label] = spec[label].astype(dtype)
        return spec
    if isinstance(names_transform, str):
        for label in others:
            spec[label] = spec[label].astype(names_transform)
        return spec
    for label in others:
        try:
            # built-in functions (float, int, ...)
            spec[label] = spec[label].astype(names_transform)
        except TypeError:
            spec[label] = names_transform(spec[label])
    return spec


@pf.register_dataframe_method
def pivot_wider(
    df: pd.DataFrame,
    names_from: Any,
    index: Any = None,
    values_from: Any = None,
    flatten_levels: bool = True,
    names_sep: str = "_",
    names_glue: str = None,
    reset_index: bool = True,
    names_expand: bool = False,
    index_expand: bool = False,
) -> pd.DataFrame:
    """Reshapes data from *long* to *wide* form.

    The number of columns are increased, while decreasing
    the number of rows. It is the inverse of the
    [`pivot_longer`][janitor.functions.pivot.pivot_longer]
    method, and is a wrapper around `pd.DataFrame.pivot` method.

    This method does not mutate the original DataFrame.

    Column selection in `index`, `names_from` and `values_from`
    is possible using the
    [`select`][janitor.functions.select.select] syntax.

    A ValueError is raised if the combination
    of the `index` and `names_from` is not unique.

    By default, values from `values_from` are always
    at the top level if the columns are not flattened.
    If flattened, the values from `values_from` are usually
    at the start of each label in the columns.

    Examples:
        >>> import pandas as pd
        >>> import janitor
        >>> df = [
        ...     {"dep": 5.5, "step": 1, "a": 20, "b": 30},
        ...     {"dep": 5.5, "step": 2, "a": 25, "b": 37},
        ...     {"dep": 6.1, "step": 1, "a": 22, "b": 19},
        ...     {"dep": 6.1, "step": 2, "a": 18, "b": 29},
        ... ]
        >>> df = pd.DataFrame(df)
        >>> df
           dep  step   a   b
        0  5.5     1  20  30
        1  5.5     2  25  37
        2  6.1     1  22  19
        3  6.1     2  18  29

        Pivot and flatten columns:
        >>> df.pivot_wider(  # doctest: +SKIP
        ...     index="dep",
        ...     names_from="step",
        ... )
           dep  a_1  a_2  b_1  b_2
        0  5.5   20   25   30   37
        1  6.1   22   18   19   29

        Modify columns with `names_sep`:
        >>> df.pivot_wider(  # doctest: +SKIP
        ...     index="dep",
        ...     names_from="step",
        ...     names_sep="",
        ... )
           dep  a1  a2  b1  b2
        0  5.5  20  25  30  37
        1  6.1  22  18  19  29

        Modify columns with `names_glue`:
        >>> df.pivot_wider(  # doctest: +SKIP
        ...     index="dep",
        ...     names_from="step",
        ...     names_glue="{_value}_step{step}",
        ... )
           dep  a_step1  a_step2  b_step1  b_step2
        0  5.5       20       25       30       37
        1  6.1       22       18       19       29

        Expand columns to expose implicit missing values
        - this applies only to categorical columns:
        >>> weekdays = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
        >>> daily = pd.DataFrame(
        ...     {
        ...         "day": pd.Categorical(
        ...             values=("Tue", "Thu", "Fri", "Mon"), categories=weekdays
        ...         ),
        ...         "value": (2, 3, 1, 5),
        ...     },
        ...     index=[0, 0, 0, 0],
        ... )
        >>> daily
           day  value
        0  Tue      2
        0  Thu      3
        0  Fri      1
        0  Mon      5
        >>> daily.pivot_wider(names_from="day", values_from="value")  # doctest: +SKIP
           Tue  Thu  Fri  Mon
        0    2    3    1    5
        >>> (
        ...     daily.pivot_wider(  # doctest: +SKIP
        ...         names_from="day", values_from="value", names_expand=True
        ...     )
        ... )
           Mon  Tue  Wed  Thu  Fri  Sat  Sun
        0    5    2  NaN    3    1  NaN  NaN

        Expand the index to expose implicit missing values
        - this applies only to categorical columns:
        >>> daily = daily.assign(letter=list("ABBA"))
        >>> daily
           day  value letter
        0  Tue      2      A
        0  Thu      3      B
        0  Fri      1      B
        0  Mon      5      A
        >>> daily.pivot_wider(
        ...     index="day", names_from="letter", values_from="value"
        ... )  # doctest: +SKIP
           day    A    B
        0  Tue  2.0  NaN
        1  Thu  NaN  3.0
        2  Fri  NaN  1.0
        3  Mon  5.0  NaN
        >>> (
        ...     daily.pivot_wider(  # doctest: +SKIP
        ...         index="day",
        ...         names_from="letter",
        ...         values_from="value",
        ...         index_expand=True,
        ...     )
        ... )
           day    A    B
        0  Mon  5.0  NaN
        1  Tue  2.0  NaN
        2  Wed  NaN  NaN
        3  Thu  NaN  3.0
        4  Fri  NaN  1.0
        5  Sat  NaN  NaN
        6  Sun  NaN  NaN


    !!! abstract "Version Changed"

        - 0.24.0
            - Added `reset_index`, `names_expand` and `index_expand` parameters.

    Args:
        df: A pandas DataFrame.
        index: Name(s) of columns to use as identifier variables.
            It should be either a single column name, or a list of column names.
            If `index` is not provided, the DataFrame's index is used.
            Column selection is possible using the
            [`select`][janitor.functions.select.select] syntax.
        names_from: Name(s) of column(s) to use to make the new
            DataFrame's columns. Should be either a single column name,
            or a list of column names.
            Column selection is possible using the
            [`select`][janitor.functions.select.select] syntax.
        values_from: Name(s) of column(s) that will be used for populating
            the new DataFrame's values.
            If `values_from` is not specified,  all remaining columns
            will be used.
            Column selection is possible using the
            [`select`][janitor.functions.select.select] syntax.
        flatten_levels: If `False`, the DataFrame stays as a MultiIndex.
        names_sep: If `names_from` or `values_from` contain multiple
            variables, this will be used to join the values into a single string
            to use as a column name. Default is `_`.
            Applicable only if `flatten_levels` is `True`.
        names_glue: A string to control the output of the flattened columns.
            It offers flexibility in creating custom column names,
            and uses python's `str.format_map` under the hood.
            Simply create the string template,
            using the column labels in `names_from`,
            and special `_value` as a placeholder for `values_from`.
            Applicable only if `flatten_levels` is `True`.
        reset_index: Determines whether to restore `index`
            as a column/columns. Applicable only if `index` is provided,
            and `flatten_levels` is `True`.
        names_expand: Expand columns to show all the categories.
            Applies only if `names_from` is a categorical column.
        index_expand: Expand the index to show all the categories.
            Applies only if `index` is a categorical column.

    Raises:
        ValueError: If `names_from` selects no columns or no columns remain
            to use as values.

    Returns:
        A pandas DataFrame that has been unpivoted from long to wide form.
    """  # noqa: E501

    # no need for an explicit copy --> df = df.copy()
    # `pd.pivot` creates one
    return _computations_pivot_wider(
        df,
        index,
        names_from,
        values_from,
        flatten_levels,
        names_sep,
        names_glue,
        reset_index,
        names_expand,
        index_expand,
    )


def _computations_pivot_wider(
    df: pd.DataFrame,
    index: Any,
    names_from: list | str | None,
    values_from: list | str | None,
    flatten_levels: bool,
    names_sep: str,
    names_glue: str | None,
    reset_index: bool,
    names_expand: bool,
    index_expand: bool,
) -> pd.DataFrame:
    """
    This is the main workhorse of the `pivot_wider` function.

    It is a wrapper around `pd.pivot`.
    The output for multiple `names_from` and/or `values_from`
    can be controlled with `names_glue` and/or `names_sep`.

    A dataframe pivoted from long to wide form is returned.
    """

    (
        df,
        index,
        names_from,
        values_from,
        flatten_levels,
        names_sep,
        names_glue,
        reset_index,
        names_expand,
        index_expand,
    ) = _data_checks_pivot_wider(
        df,
        index,
        names_from,
        values_from,
        flatten_levels,
        names_sep,
        names_glue,
        reset_index,
        names_expand,
        index_expand,
    )
    if index is None:
        # avoids the KeyError issue that arises from passing index=None
        out = df.pivot(columns=names_from, values=values_from)  # noqa: PD010
    else:
        out = df.pivot(  # noqa: PD010
            index=index, columns=names_from, values=values_from
        )
    indexer = out.index
    if index_expand and index:
        any_categoricals = (indexer.get_level_values(name) for name in index)
        any_categoricals = (
            isinstance(entry, pd.CategoricalIndex) for entry in any_categoricals
        )
        any_categoricals = any(any_categoricals)
        if any_categoricals:
            indexer = _expand(indexer, retain_categories=True)
            out = out.reindex(index=indexer)

    indexer = out.columns
    if names_expand:
        any_categoricals = (indexer.get_level_values(name) for name in names_from)
        any_categoricals = (
            isinstance(entry, pd.CategoricalIndex) for entry in any_categoricals
        )
        any_categoricals = any(any_categoricals)
        if any_categoricals:
            retain_categories = True
            if flatten_levels & (
                (names_glue is not None)
                | isinstance(indexer, pd.MultiIndex)
                | ((index is not None) & reset_index)
            ):
                retain_categories = False
            indexer = _expand(indexer, retain_categories=retain_categories)
            out = out.reindex(columns=indexer)

    indexer = None
    if any((out.empty, not flatten_levels)):
        return out

    if isinstance(out.columns, pd.MultiIndex) and names_glue:
        new_columns = out.columns
        if ("_value" in names_from) and (None in new_columns.names):
            warnings.warn(
                "For names_glue, _value is used as a placeholder "
                "for the values_from section. "
                "However, there is a '_value' in names_from; "
                "this might result in incorrect output. "
                "If possible, kindly change the column label "
                "from '_value' to another name, "
                "to avoid erroneous results."
            )
        try:
            # there'll only be one None
            names_from = ["_value" if ent is None else ent for ent in new_columns.names]
            new_columns = [
                names_glue.format_map(dict(zip(names_from, entry)))
                for entry in new_columns
            ]
        except KeyError as error:
            raise KeyError(f"{error} is not a column label in names_from.") from error

        out.columns = new_columns
    elif names_glue:
        try:
            new_columns = [
                names_glue.format_map({names_from[0]: entry}) for entry in out.columns
            ]
        except KeyError as error:
            raise KeyError(f"{error} is not a column label in names_from.") from error
        out.columns = new_columns
    else:
        names_sep = "_" if names_sep is None else names_sep
        out = out.collapse_levels(sep=names_sep)

    if index and reset_index:
        out = out.reset_index()

    if out.columns.names:
        out.columns.names = [None]

    return out


def _data_checks_pivot_wider(
    df,
    index,
    names_from,
    values_from,
    flatten_levels,
    names_sep,
    names_glue,
    reset_index,
    names_expand,
    index_expand,
) -> tuple:
    """
    This function raises errors if the arguments have the wrong
    python type, or if the column does not exist in the dataframe.
    This function is executed before proceeding to the computation phase.
    Type annotations are not provided because this function is where type
    checking happens.
    """
    if names_from is None:
        raise ValueError("pivot_wider() is missing 1 required argument: 'names_from'")
    names_from = get_index_labels([names_from], df, axis="columns")
    if names_from.empty:
        raise ValueError("pivot_wider() requires at least one names_from column.")
    try:
        # hack to align with pd.pivot
        # this means the user passed a scalar
        # that exists in the columns,
        # and does not require dynamic evaluation (via the janitor.select function)
        # if, over time, the below check becomes unwieldy
        # or we have to support too many edge cases,
        # then we can abort this step altogether,
        # and inform users to
        # set flatten_levels to False
        # and manage the output afterwards
        _ = df.columns.get_loc(values_from)
    except (pd.errors.InvalidIndexError, KeyError, TypeError):
        values_from_ = None
    else:
        values_from_ = values_from
    if (values_from is None) and (index is not None):
        index = get_index_labels([index], df, axis="columns")
        values_from = df.columns.difference(names_from).difference(index)
    elif (values_from is not None) and (index is None):
        values_from = get_index_labels([values_from], df, axis="columns")
        index = df.columns.difference(names_from).difference(values_from)
    elif (values_from is None) and (index is None):
        values_from = df.columns.difference(names_from)
        index = pd.Index([])
    elif (values_from is not None) and (index is not None):
        values_from = get_index_labels([values_from], df, axis="columns")
        index = get_index_labels([index], df, axis="columns")
    if index.empty:
        index = None
    else:
        index = list(index)
    if values_from_:
        values_from = values_from_
    else:
        values_from = list(values_from)
    if not values_from:
        raise ValueError("pivot_wider() found no columns left to use as values.")
    names_from = list(names_from)
    check("flatten_levels", flatten_levels, [bool])
    if names_sep is not None:
        check("names_sep", names_sep, [str])
    if names_glue is not None:
        check("names_glue", names_glue, [str])
    check("reset_index", reset_index, [bool])
    check("names_expand", names_expand, [bool])
    check("index_expand", index_expand, [bool])
    return (
        df,
        index,
        names_from,
        values_from,
        flatten_levels,
        names_sep,
        names_glue,
        reset_index,
        names_expand,
        index_expand,
    )


def _expand(indexer, retain_categories):
    """
    Expand Index to all categories.
    Applies to categorical index, and used
    in _computations_pivot_wider for scenarios where
    names_expand and/or index_expand is True.
    Categories are preserved where possible.
    If `retain_categories` is False, a fastpath is taken
    to generate all possible combinations.

    Returns an Index.
    """
    if indexer.nlevels > 1:
        names = indexer.names
        if not retain_categories:
            indexer = pd.MultiIndex.from_product(indexer.levels, names=names)
        else:
            indexer = [indexer.get_level_values(n) for n in range(indexer.nlevels)]
            indexer = [
                (
                    pd.Categorical(
                        values=arr.categories,
                        categories=arr.categories,
                        ordered=arr.ordered,
                    )
                    if isinstance(arr, pd.CategoricalIndex)
                    else arr.unique()
                )
                for arr in indexer
            ]
            indexer = pd.MultiIndex.from_product(indexer, names=names)

    else:
        if not retain_categories:
            indexer = indexer.categories
        else:
            indexer = pd.Categorical(
                values=indexer.categories,
                categories=indexer.categories,
                ordered=indexer.ordered,
            )
    return indexer


def pivot_wider_spec(
    df: pd.DataFrame,
    spec: pd.DataFrame,
    index: list | tuple | str | Pattern = None,
    reset_index: bool = True,
) -> pd.DataFrame:
    """A declarative interface to pivot a DataFrame from long to wide form,
    where you describe how the data will be pivoted,
    using a DataFrame.

    This gives you, the user,
    more control over pivoting, where you create a “spec”
    data frame that describes exactly how data stored
    in the column names becomes variables.

    It can come in handy for situations where
    `pd.DataFrame.pivot`
    seems inadequate for the transformation.

    !!! info "New in version 0.31.0"

    Examples:
        >>> import pandas as pd
        >>> from janitor import pivot_wider_spec
        >>> df = pd.DataFrame(
        ...     [
        ...         {"famid": 1, "birth": 1, "age": 1, "ht": 2.8},
        ...         {"famid": 1, "birth": 1, "age": 2, "ht": 3.4},
        ...         {"famid": 1, "birth": 2, "age": 1, "ht": 2.9},
        ...         {"famid": 1, "birth": 2, "age": 2, "ht": 3.8},
        ...         {"famid": 1, "birth": 3, "age": 1, "ht": 2.2},
        ...         {"famid": 1, "birth": 3, "age": 2, "ht": 2.9},
        ...         {"famid": 2, "birth": 1, "age": 1, "ht": 2.0},
        ...         {"famid": 2, "birth": 1, "age": 2, "ht": 3.2},
        ...         {"famid": 2, "birth": 2, "age": 1, "ht": 1.8},
        ...         {"famid": 2, "birth": 2, "age": 2, "ht": 2.8},
        ...         {"famid": 2, "birth": 3, "age": 1, "ht": 1.9},
        ...         {"famid": 2, "birth": 3, "age": 2, "ht": 2.4},
        ...         {"famid": 3, "birth": 1, "age": 1, "ht": 2.2},
        ...         {"famid": 3, "birth": 1, "age": 2, "ht": 3.3},
        ...         {"famid": 3, "birth": 2, "age": 1, "ht": 2.3},
        ...         {"famid": 3, "birth": 2, "age": 2, "ht": 3.4},
        ...         {"famid": 3, "birth": 3, "age": 1, "ht": 2.1},
        ...         {"famid": 3, "birth": 3, "age": 2, "ht": 2.9},
        ...     ]
        ... )
        >>> df
            famid  birth  age   ht
        0       1      1    1  2.8
        1       1      1    2  3.4
        2       1      2    1  2.9
        3       1      2    2  3.8
        4       1      3    1  2.2
        5       1      3    2  2.9
        6       2      1    1  2.0
        7       2      1    2  3.2
        8       2      2    1  1.8
        9       2      2    2  2.8
        10      2      3    1  1.9
        11      2      3    2  2.4
        12      3      1    1  2.2
        13      3      1    2  3.3
        14      3      2    1  2.3
        15      3      2    2  3.4
        16      3      3    1  2.1
        17      3      3    2  2.9
        >>> spec = {".name": ["ht1", "ht2"], ".value": ["ht", "ht"], "age": [1, 2]}
        >>> spec = pd.DataFrame(spec)
        >>> spec
          .name .value  age
        0   ht1     ht    1
        1   ht2     ht    2
        >>> pivot_wider_spec(df=df, spec=spec, index=["famid", "birth"])
           famid  birth  ht1  ht2
        0      1      1  2.8  3.4
        1      1      2  2.9  3.8
        2      1      3  2.2  2.9
        3      2      1  2.0  3.2
        4      2      2  1.8  2.8
        5      2      3  1.9  2.4
        6      3      1  2.2  3.3
        7      3      2  2.3  3.4
        8      3      3  2.1  2.9

    Args:
        df: A pandas DataFrame.
        spec: A specification DataFrame.
            At a minimum, the spec DataFrame
            must have a '.name' and a '.value' columns.
            The '.name' column  should contain the
            the names of the columns in the output DataFrame.
            The '.value' column should contain the name of the column(s)
            in the source DataFrame that will be serve as the values.
            Additional columns in spec will serves as the columns
            to be flipped to wide form.
            Note that these additional columns should already exist
            in the source DataFrame.
        index: Name(s) of columns to use as identifier variables.
            It should be either a single column name, or a list of column names.
            If `index` is not provided, the DataFrame's index is used.
            Column selection is possible using the
            [`select`][janitor.functions.select.select] syntax.
        reset_index: Determines whether to reset the `index`.
            Applicable only if `index` is provided.

    Returns:
        A pandas DataFrame that has been unpivoted from long to wide form.
    """  # noqa: E501
    check("spec", spec, [pd.DataFrame])
    check("reset_index", reset_index, [bool])
    if not spec.columns.is_unique:
        raise ValueError("Kindly ensure the spec's columns is unique.")
    if ".name" not in spec.columns:
        raise KeyError("Kindly ensure the spec DataFrame has a `.name` column.")
    if ".value" not in spec.columns:
        raise KeyError("Kindly ensure the spec DataFrame has a `.value` column.")
    if spec.columns.tolist()[:2] != [".name", ".value"]:
        raise ValueError(
            "The first two columns of the spec DataFrame "
            "should be '.name' and '.value', "
            "with '.name' coming before '.value'."
        )
    if spec.columns.size == 2:
        raise ValueError(
            "Kindly provide the column(s) to use to make new frame’s columns"
        )
    columns = spec.columns[2:]
    values = spec[".value"].unique()
    if index is not None:
        index = _select_index([index], df, axis="columns")
        index = df.columns[index].tolist()
    df = df.pivot(index=index, columns=columns, values=values)
    _index = spec.columns[1:].tolist()
    spec = spec.set_index(_index).squeeze()
    df = df.reindex(columns=spec.index)
    df.columns = df.columns.map(spec)
    if reset_index and index:
        return df.reset_index()
    return df
