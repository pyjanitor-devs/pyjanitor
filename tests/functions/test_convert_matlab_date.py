import pandas as pd
import pytest


@pytest.mark.functions
def test_convert_matlab_date():
    mlab = [
        733_301.0,
        729_159.0,
        734_471.0,
        737_299.563_296_356_5,
        737_300.000_000_000_0,
    ]
    df = pd.DataFrame(mlab, columns=["dates"]).convert_matlab_date("dates")

    assert pd.api.types.is_datetime64_dtype(df["dates"])
    expected = pd.to_datetime(
        [
            "2007-09-16",
            "1996-05-14",
            "2010-11-29",
            "2018-08-27 13:31:08.805199120",
            "2018-08-28",
        ],
        format="mixed",
    )
    assert (df["dates"] == expected).all()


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
def test_convert_matlab_date_non_string_column_names(columns, column_names):
    """Test that non-string Hashable column names work without mutating df."""
    target_cols = column_names if isinstance(column_names, list) else [column_names]
    data = {
        columns[0]: [737125.0, 737124.0],
        columns[1]: [733301.0, 729159.0] if columns[1] in target_cols else [1, 2],
    }
    if len(columns) > 2:
        data[columns[2]] = [1, 2]
    df = pd.DataFrame(data)
    original = df.copy(deep=True)

    result = df.convert_matlab_date(column_names)

    pd.testing.assert_frame_equal(df, original)
    for col in dict.fromkeys(target_cols):
        assert pd.api.types.is_datetime64_dtype(result[col])
        expected = pd.to_datetime(original[col] - 719529, unit="D")
        pd.testing.assert_series_equal(result[col], expected)
    for col in df.columns:
        if col not in target_cols:
            pd.testing.assert_series_equal(result[col], original[col])
