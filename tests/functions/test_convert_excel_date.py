from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.functions
def test_convert_excel_date():
    # using openpyxl as the engine staves off an error that crops up
    # during the CI build up with xlrd
    df = (
        pd.read_excel(
            Path(pytest.EXAMPLES_DIR) / "notebooks" / "dirty_data.xlsx",
            engine="openpyxl",
        )
        .clean_names()
        .convert_excel_date("hire_date")
    )

    assert pd.api.types.is_datetime64_dtype(df["hire_date"])
    expected = pd.Series(
        [
            "2008-08-30",
            "2008-08-30",
            "2001-08-15",
            "1975-05-01",
            "2013-06-06",
            "1930-03-20",
            "1930-03-20",
            None,
            "1990-05-01",
            "1976-06-08",
            "2015-08-05",
            "1995-01-01",
            "2009-09-15",
        ],
        name="hire_date",
    )
    pd.testing.assert_series_equal(
        df["hire_date"].dt.strftime("%Y-%m-%d"), expected, check_dtype=False
    )


@pytest.mark.functions
@pytest.mark.parametrize(
    "columns, column_names",
    [
        ([0, "other"], 0),
        ([0, 1, "other"], [0, 1]),
        ([("a", "b"), ("a", "c")], ("a", "b")),
        ([("a", "b"), ("a", "c")], [("a", "b"), ("a", "c")]),
        ([0, "d", "other"], [0, "d"]),
        ([0, "other"], [0, 0]),
    ],
)
def test_convert_excel_date_non_string_column_names(columns, column_names):
    """Test that non-string Hashable column names work without mutating df."""
    target_cols = column_names if isinstance(column_names, list) else [column_names]
    data = {
        columns[0]: [39690, 37118],
        columns[1]: [39691, 37119] if columns[1] in target_cols else [1, 2],
    }
    if len(columns) > 2:
        data[columns[2]] = [1, 2]
    df = pd.DataFrame(data)
    original = df.copy(deep=True)

    result = df.convert_excel_date(column_names)

    pd.testing.assert_frame_equal(df, original)
    for col in dict.fromkeys(target_cols):
        assert pd.api.types.is_datetime64_dtype(result[col])
        expected = pd.to_datetime(original[col], unit="D", origin="1899-12-30")
        pd.testing.assert_series_equal(result[col], expected)
    for col in df.columns:
        if col not in target_cols:
            pd.testing.assert_series_equal(result[col], original[col])
