from datetime import datetime

import polars as pl

import janitor.polars  # noqa: F401


def test_convert_excel_date():
    df = pl.DataFrame({"dates": [42580.3333333333]})

    expression = pl.col("dates").convert_excel_date().alias("dd")
    expression = df.with_columns(expression).get_column("dd")
    assert expression.dtype.is_temporal() is True


def test_convert_excel_date_keeps_time_of_day():
    """The fraction of an Excel serial is the time of day."""
    df = pl.DataFrame({"dates": [39690.75, 37118.0]})

    result = df.with_columns(pl.col("dates").convert_excel_date().alias("dd"))

    assert result.get_column("dd").to_list() == [
        datetime(2008, 8, 30, 18, 0),
        datetime(2001, 8, 15, 0, 0),
    ]
