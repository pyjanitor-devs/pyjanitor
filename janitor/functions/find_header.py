"""Implementation of `find_header`."""

from __future__ import annotations

from typing import Any, Hashable

import numpy as np
import pandas as pd
import pandas_flavor as pf

from janitor.utils import check


def _resolve_column_series(
    df: pd.DataFrame, column: Hashable | None
) -> tuple[pd.Series, str]:
    """Select the target column Series and a human-readable description.

    Checks `df.columns` for a matching label first; if no label matches and
    `column` is a non-boolean `int`, falls back to zero-based column position.
    """
    if column is None:
        return df.iloc[:, 0], "column 0"

    if isinstance(column, (bool, np.bool_)):
        raise ValueError(
            "Column cannot be a boolean; pass a column label or integer position."
        )

    try:
        is_label = column in df.columns
    except TypeError as exc:
        raise ValueError(
            f"Column {column!r} is not a valid column label or position."
        ) from exc

    if is_label:
        selected = df[column]
        if isinstance(selected, pd.DataFrame):
            raise ValueError(f"Column {column!r} matched multiple columns.")
        return selected, f"column {column!r}"

    if isinstance(column, (int, np.integer)):
        pos = int(column)
        if 0 <= pos < df.shape[1]:
            return df.iloc[:, pos], f"column position {pos}"

    raise ValueError(f"Column {column!r} not found in DataFrame.")


def _first_true_index(mask: pd.Series, error_msg: str) -> int:
    """Return the first positional index where `mask` is True, or raise ValueError."""
    indices = np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False))
    if indices.size == 0:
        raise ValueError(error_msg)
    return int(indices[0])


def _match_target_mask(series: pd.Series, target: Any) -> pd.Series:
    """Compare each cell in `series` to `target` without broadcasting list-likes."""
    if not pd.api.types.is_list_like(target):
        return series == target

    # Compare per cell so list/tuple targets don't broadcast across rows.
    if isinstance(target, np.ndarray):
        return series.map(
            lambda val: isinstance(val, np.ndarray) and np.array_equal(val, target)
        )
    return series.map(lambda val: not isinstance(val, np.ndarray) and val == target)


@pf.register_dataframe_method
def find_header(
    df: pd.DataFrame,
    target: Any = None,
    column: Hashable | None = None,
) -> int:
    """Find the row position of a header in a DataFrame.

    Useful for spreadsheets where titles or notes precede the real table headers.
    When called with `target=None`, locates the first row without missing values.
    When `target` is provided, locates the first row whose value in `column`
    equals `target`.

    Notes:
        When `target=None`, the complete-row heuristic assumes the header row
        contains no missing values and no preceding title or metadata row is
        complete. A complete title row, a one-column DataFrame, or a header with
        a blank cell will match a non-header row (or skip the header row and
        return a data row). Pass `target` (and `column` if needed) explicitly
        for those layouts, especially before calling
        `df.row_to_names("find_header")`.

        When `column` is provided, label lookup in `df.columns` takes precedence
        over positional lookup. For integer-labelled columns such as `[1, 0]`,
        `column=1` selects the column labelled `1`, not positional index `1`.

        Cell comparison follows pandas equality semantics (for example,
        `find_header(True)` matches a cell holding `1`).

    Examples:
        Find the first complete row:

        >>> import numpy as np
        >>> import pandas as pd
        >>> import janitor
        >>> df = pd.DataFrame(
        ...     [
        ...         ["Title", np.nan],
        ...         ["ID", "Name"],
        ...         [1, "Alice"],
        ...     ]
        ... )
        >>> df.find_header()
        1

        Search for a label in column zero:

        >>> df.find_header("ID")
        1

    Args:
        df: Input pandas DataFrame.
        target: Optional value to search for in `column`.
        column: Column label or zero-based integer position to search when
            `target` is provided. Matching column labels in `df.columns` take
            precedence over positional integers. Defaults to column position 0.

    Raises:
        ValueError: If `df` is empty, if `column` is passed without `target`,
            if no complete row exists, if `column` is invalid or not found, or
            if `target` is not found.

    Returns:
        Integer positional index of the detected header row.
    """
    check("df", df, [pd.DataFrame])

    if df.empty:
        raise ValueError("Cannot find header in an empty DataFrame.")

    if target is None:
        if column is not None:
            raise ValueError("`column` cannot be provided when `target` is None.")
        return _first_true_index(
            df.notna().all(axis=1),
            "No complete row found without missing values.",
        )

    series, col_desc = _resolve_column_series(df, column)
    return _first_true_index(
        _match_target_mask(series, target),
        f"Target value {target!r} was not found in {col_desc}.",
    )
