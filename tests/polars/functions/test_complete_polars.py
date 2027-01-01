import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal

import janitor.polars  # noqa: F401


@pytest.fixture
def fill_df():
    """pytest fixture"""
    return pl.DataFrame(
        dict(
            group=(1, 2, 1, 2),
            item_id=(1, 2, 2, 3),
            item_name=("a", "a", "b", "b"),
            value1=(1, None, 3, 4),
            value2=range(4, 8),
        )
    )


@pytest.fixture
def taxonomy_df():
    """pytest fixture"""
    return pl.DataFrame(
        {
            "Year": [1999, 2000, 2004, 1999, 2004],
            "Taxon": [
                "Saccharina",
                "Saccharina",
                "Saccharina",
                "Agarum",
                "Agarum",
            ],
            "Abundance": [4, 5, 2, 1, 8],
        }
    )


def test_column_None(fill_df):
    """Test output if *columns is empty."""
    assert_frame_equal(fill_df.complete(), fill_df)


def test_empty_groups(fill_df):
    """Raise TypeError if wrong column type is passed."""
    msg = "The argument passed to the columns parameter "
    msg += "should either be a string, a column selector, "
    msg += "a polars expression, or a polars Series; instead got.+"
    with pytest.raises(TypeError, match=msg):
        fill_df.complete("group", {})


def test_type_sort(fill_df):
    """Raise TypeError if `sort` is not boolean."""
    with pytest.raises(TypeError):
        fill_df.complete("group", "item_id", sort=11)


def test_type_explicit(fill_df):
    """Raise TypeError if `explicit` is not boolean."""
    with pytest.raises(TypeError):
        fill_df.complete("group", "item_id", explicit=11)


def test_type_by(fill_df):
    """Raise TypeError if `by` is not a string or list of strings."""
    with pytest.raises(TypeError):
        fill_df.complete("group", "item_id", by=1)


def test_complete_1(fill_df):
    """
    Test output for janitor.complete.
    """
    trimmed = fill_df.lazy().select(~cs.starts_with("value"))
    result = (
        trimmed.select("group", pl.struct("item_id", "item_name"))
        .complete(
            cs.by_name("group"),
            "item_id",
            fill_value=0,
            explicit=False,
            sort=True,
        )
        .unnest("item_id")
    )
    expected = pl.DataFrame(
        [
            {"group": 1, "item_id": 1, "item_name": "a"},
            {"group": 1, "item_id": 2, "item_name": "a"},
            {"group": 1, "item_id": 2, "item_name": "b"},
            {"group": 1, "item_id": 3, "item_name": "b"},
            {"group": 2, "item_id": 1, "item_name": "a"},
            {"group": 2, "item_id": 2, "item_name": "a"},
            {"group": 2, "item_id": 2, "item_name": "b"},
            {"group": 2, "item_id": 3, "item_name": "b"},
        ]
    )
    assert_frame_equal(result.collect(), expected)


def test_groupby_complete():
    """
    Test output if by is present
    """
    # https://stackoverflow.com/q/77123843/7175713
    data = [
        {"Grid Cell": 1, "Site": "A", "Date": "1999-01-01", "Value": -2.45},
        {"Grid Cell": 1, "Site": "A", "Date": "1999-02-01", "Value": -3.72},
        {"Grid Cell": 1, "Site": "A", "Date": "1999-03-01", "Value": 1.34},
        {"Grid Cell": 1, "Site": "A", "Date": "1999-04-01", "Value": 4.56},
        {"Grid Cell": 1, "Site": "B", "Date": "1999-01-01", "Value": 0.23},
        {"Grid Cell": 1, "Site": "B", "Date": "1999-02-01", "Value": 3.26},
        {"Grid Cell": 1, "Site": "B", "Date": "1999-03-01", "Value": 6.76},
        {"Grid Cell": 2, "Site": "C", "Date": "2000-01-01", "Value": -7.45},
        {"Grid Cell": 2, "Site": "C", "Date": "2000-02-01", "Value": -6.43},
        {"Grid Cell": 2, "Site": "C", "Date": "2000-03-01", "Value": -2.18},
        {"Grid Cell": 2, "Site": "D", "Date": "2000-01-01", "Value": -10.72},
        {"Grid Cell": 2, "Site": "D", "Date": "2000-02-01", "Value": -8.97},
        {"Grid Cell": 2, "Site": "D", "Date": "2000-03-01", "Value": -5.32},
        {"Grid Cell": 2, "Site": "D", "Date": "2000-04-01", "Value": -1.73},
    ]

    df = pl.LazyFrame(data)
    expected = (
        df.complete("Date", "Site", by="Grid Cell")
        .select("Grid Cell", "Site", "Date", "Value")
        .sort(by=pl.all())
    )

    actual = [
        {"Grid Cell": 1, "Site": "A", "Date": "1999-01-01", "Value": -2.45},
        {"Grid Cell": 1, "Site": "A", "Date": "1999-02-01", "Value": -3.72},
        {"Grid Cell": 1, "Site": "A", "Date": "1999-03-01", "Value": 1.34},
        {"Grid Cell": 1, "Site": "A", "Date": "1999-04-01", "Value": 4.56},
        {"Grid Cell": 1, "Site": "B", "Date": "1999-01-01", "Value": 0.23},
        {"Grid Cell": 1, "Site": "B", "Date": "1999-02-01", "Value": 3.26},
        {"Grid Cell": 1, "Site": "B", "Date": "1999-03-01", "Value": 6.76},
        {"Grid Cell": 1, "Site": "B", "Date": "1999-04-01", "Value": None},
        {"Grid Cell": 2, "Site": "C", "Date": "2000-01-01", "Value": -7.45},
        {"Grid Cell": 2, "Site": "C", "Date": "2000-02-01", "Value": -6.43},
        {"Grid Cell": 2, "Site": "C", "Date": "2000-03-01", "Value": -2.18},
        {"Grid Cell": 2, "Site": "C", "Date": "2000-04-01", "Value": None},
        {"Grid Cell": 2, "Site": "D", "Date": "2000-01-01", "Value": -10.72},
        {"Grid Cell": 2, "Site": "D", "Date": "2000-02-01", "Value": -8.97},
        {"Grid Cell": 2, "Site": "D", "Date": "2000-03-01", "Value": -5.32},
        {"Grid Cell": 2, "Site": "D", "Date": "2000-04-01", "Value": -1.73},
    ]

    actual = pl.DataFrame(actual).sort(by=pl.all())

    assert_frame_equal(expected.collect(), actual)


# https://tidyr.tidyverse.org/reference/complete.html
def test_complete_2(fill_df):
    """Test output for janitor.complete."""
    result = (
        fill_df.select("group", pl.struct("item_id", "item_name"), "value1", "value2")
        .complete(
            "group",
            pl.col("item_id").unique().sort(),
            fill_value={"value1": 0, "value2": 99},
            explicit=False,
            sort=True,
        )
        .unnest("item_id")
    )
    expected = pl.DataFrame(
        [
            {
                "group": 1,
                "item_id": 1,
                "item_name": "a",
                "value1": 1,
                "value2": 4,
            },
            {
                "group": 1,
                "item_id": 2,
                "item_name": "a",
                "value1": 0,
                "value2": 99,
            },
            {
                "group": 1,
                "item_id": 2,
                "item_name": "b",
                "value1": 3,
                "value2": 6,
            },
            {
                "group": 1,
                "item_id": 3,
                "item_name": "b",
                "value1": 0,
                "value2": 99,
            },
            {
                "group": 2,
                "item_id": 1,
                "item_name": "a",
                "value1": 0,
                "value2": 99,
            },
            {
                "group": 2,
                "item_id": 2,
                "item_name": "a",
                "value1": None,
                "value2": 5,
            },
            {
                "group": 2,
                "item_id": 2,
                "item_name": "b",
                "value1": 0,
                "value2": 99,
            },
            {
                "group": 2,
                "item_id": 3,
                "item_name": "b",
                "value1": 4,
                "value2": 7,
            },
        ]
    )

    assert_frame_equal(result, expected)


def test_complete_fill_value_dict_explicit_true(fill_df):
    """Test fill_value dict with explicit=True."""
    result = (
        fill_df.select(
            "group",
            pl.struct("item_id", "item_name"),
            "value1",
            "value2",
        )
        .complete(
            "group",
            "item_id",
            fill_value={"value1": 0, "value2": 99},
            explicit=True,
            sort=True,
        )
        .unnest("item_id")
    )
    expected = pl.DataFrame(
        [
            {
                "group": 1,
                "item_id": 1,
                "item_name": "a",
                "value1": 1,
                "value2": 4,
            },
            {
                "group": 1,
                "item_id": 2,
                "item_name": "a",
                "value1": 0,
                "value2": 99,
            },
            {
                "group": 1,
                "item_id": 2,
                "item_name": "b",
                "value1": 3,
                "value2": 6,
            },
            {
                "group": 1,
                "item_id": 3,
                "item_name": "b",
                "value1": 0,
                "value2": 99,
            },
            {
                "group": 2,
                "item_id": 1,
                "item_name": "a",
                "value1": 0,
                "value2": 99,
            },
            {
                "group": 2,
                "item_id": 2,
                "item_name": "a",
                "value1": 0,
                "value2": 5,
            },
            {
                "group": 2,
                "item_id": 2,
                "item_name": "b",
                "value1": 0,
                "value2": 99,
            },
            {
                "group": 2,
                "item_id": 3,
                "item_name": "b",
                "value1": 4,
                "value2": 7,
            },
        ]
    )
    assert_frame_equal(result, expected)


def test_complete_fill_value_scalar_explicit_false(fill_df):
    """Test scalar fill_value with explicit=False."""
    result = (
        fill_df.select(
            "group",
            pl.struct("item_id", "item_name"),
            "value1",
            "value2",
        )
        .complete(
            "group",
            "item_id",
            fill_value=0,
            explicit=False,
            sort=True,
        )
        .unnest("item_id")
    )
    expected = pl.DataFrame(
        [
            {
                "group": 1,
                "item_id": 1,
                "item_name": "a",
                "value1": 1,
                "value2": 4,
            },
            {
                "group": 1,
                "item_id": 2,
                "item_name": "a",
                "value1": 0,
                "value2": 0,
            },
            {
                "group": 1,
                "item_id": 2,
                "item_name": "b",
                "value1": 3,
                "value2": 6,
            },
            {
                "group": 1,
                "item_id": 3,
                "item_name": "b",
                "value1": 0,
                "value2": 0,
            },
            {
                "group": 2,
                "item_id": 1,
                "item_name": "a",
                "value1": 0,
                "value2": 0,
            },
            {
                "group": 2,
                "item_id": 2,
                "item_name": "a",
                "value1": None,
                "value2": 5,
            },
            {
                "group": 2,
                "item_id": 2,
                "item_name": "b",
                "value1": 0,
                "value2": 0,
            },
            {
                "group": 2,
                "item_id": 3,
                "item_name": "b",
                "value1": 4,
                "value2": 7,
            },
        ]
    )
    assert_frame_equal(result, expected)


def test_complete_with_expression_column(taxonomy_df):
    """Test `complete` with an expression column."""
    result = (
        taxonomy_df.lazy()
        .complete(pl.int_range(1999, 2005).alias("Year"), "Taxon", sort=True)
        .collect()
    )
    expected = pl.DataFrame(
        [
            {"Year": 1999, "Taxon": "Agarum", "Abundance": 1},
            {"Year": 1999, "Taxon": "Saccharina", "Abundance": 4},
            {"Year": 2000, "Taxon": "Agarum", "Abundance": None},
            {"Year": 2000, "Taxon": "Saccharina", "Abundance": 5},
            {"Year": 2001, "Taxon": "Agarum", "Abundance": None},
            {"Year": 2001, "Taxon": "Saccharina", "Abundance": None},
            {"Year": 2002, "Taxon": "Agarum", "Abundance": None},
            {"Year": 2002, "Taxon": "Saccharina", "Abundance": None},
            {"Year": 2003, "Taxon": "Agarum", "Abundance": None},
            {"Year": 2003, "Taxon": "Saccharina", "Abundance": None},
            {"Year": 2004, "Taxon": "Agarum", "Abundance": 8},
            {"Year": 2004, "Taxon": "Saccharina", "Abundance": 2},
        ]
    )
    assert_frame_equal(result, expected)


# https://stackoverflow.com/questions/48914323/tidyr-complete-cases-nesting-misunderstanding
def test_complete_multiple_groupings():
    """Test that `janitor.complete` gets the correct output for multiple groupings."""
    df3 = pl.DataFrame(
        {
            "project_id": [1, 1, 1, 1, 2, 2, 2],
            "meta": ["A", "A", "B", "B", "A", "B", "C"],
            "domain1": ["d", "e", "h", "i", "d", "i", "k"],
            "question_count": [3, 3, 3, 3, 2, 2, 2],
            "tag_count": [2, 1, 3, 2, 1, 1, 2],
        }
    )

    output3 = pl.DataFrame(
        {
            "project_id": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
            "meta": ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C"],
            "domain1": ["d", "d", "e", "e", "h", "h", "i", "i", "k", "k"],
            "question_count": [3, 2, 3, 2, 3, 2, 3, 2, 3, 2],
            "tag_count": [2, 1, 1, 0, 3, 0, 2, 1, 0, 2],
        }
    )

    result = (
        df3.select(
            pl.struct("meta", "domain1"),
            pl.struct("project_id", "question_count"),
            "tag_count",
        )
        .complete(
            pl.col("meta").unique().sort(),
            "project_id",
            fill_value={"tag_count": 0},
            sort=True,
        )
        .unnest("meta", "project_id")
        .select("project_id", "meta", "domain1", "question_count", "tag_count")
    )
    assert_frame_equal(result, output3)


def test_complete_3(fill_df):
    """
    Test output for janitor.complete
    """
    assert_frame_equal(
        fill_df.complete("group", sort=True).sort("group"),
        fill_df.sort("group"),
    )


@pytest.fixture
def null_key_df():
    """DataFrame with a null in one of the key columns."""
    return pl.DataFrame(
        {
            "region": ["n", "n", "s", None],
            "year": [1, 2, 1, 2],
            "sales": [10, None, 30, 40],
        }
    )


@pytest.mark.parametrize(
    "kwargs, sales",
    [
        ({}, [None, 40, 10, None, 30, None]),
        ({"fill_value": 0}, [0, 40, 10, 0, 30, 0]),
        ({"fill_value": 0, "explicit": False}, [0, 40, 10, None, 30, 0]),
        ({"fill_value": {"sales": 0}}, [0, 40, 10, 0, 30, 0]),
        (
            {"fill_value": {"sales": 0}, "explicit": False},
            [0, 40, 10, None, 30, 0],
        ),
    ],
)
@pytest.mark.parametrize("lazy", [False, True])
def test_complete_null_in_key(null_key_df, kwargs, sales, lazy):
    """Rows with a null in the completed columns keep their data."""
    df = null_key_df.lazy() if lazy else null_key_df
    result = df.complete("region", "year", sort=True, **kwargs)
    expected = pl.DataFrame(
        {
            "region": [None, None, "n", "n", "s", "s"],
            "year": [1, 2, 1, 2, 1, 2],
            "sales": sales,
        }
    )
    assert_frame_equal(result.lazy().collect(), expected)


def test_complete_null_in_by(null_key_df):
    """Rows with a null in the `by` column keep their data."""
    result = null_key_df.complete("year", by="region")
    assert_frame_equal(result, null_key_df, check_row_order=False)
