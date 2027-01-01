import polars as pl
import pytest
from polars.testing import assert_frame_equal

import janitor.polars  # noqa: F401


@pytest.fixture
def df():
    """fixture for tests"""
    return pl.DataFrame(
        {
            "Bell__Chart": [1.234_523_45, 2.456_234, 3.234_612_5] * 3,
            "decorated-elephant": [1, 2, 3] * 3,
            "animals@#$%^": ["rabbit", "leopard", "lion"] * 3,
            "cities": ["Cambridge", "Shanghai", "Basel"] * 3,
        }
    )


def test_row_numbers_type(df):
    """
    Raise if row_numbers is not an int/slice/list
    """
    with pytest.raises(TypeError, match="row_numbers should be.+"):
        df.row_to_names({1, 2})


def test_row_numbers_slice_step(df):
    """
    Raise if row_numbers is a slice and step is passed.
    """
    with pytest.raises(ValueError, match="The step argument for slice.+"):
        df.row_to_names(slice(1, 3, 1))


def test_row_numbers_list_type(df):
    """
    Raise if row_numbers is a list
    and one of the entries is not an integer.
    """
    with pytest.raises(
        TypeError, match="entry in the row_numbers argument should be.+"
    ):
        df.row_to_names(["1", 2])


def test_row_to_names(df):
    df = df.row_to_names(2)
    assert df.columns[0] == "3.2346125"
    assert df.columns[1] == "3"
    assert df.columns[2] == "lion"
    assert df.columns[3] == "Basel"


def test_row_to_names_slice(df):
    df = df.row_to_names(slice(2, 3))
    assert df.columns[0] == "3.2346125"
    assert df.columns[1] == "3"
    assert df.columns[2] == "lion"
    assert df.columns[3] == "Basel"


def test_row_to_names_single_list(df):
    "Test output if row_numbers is a list, and contains a single item."
    df = df.row_to_names([2])
    assert df.columns[0] == "3.2346125"
    assert df.columns[1] == "3"
    assert df.columns[2] == "lion"
    assert df.columns[3] == "Basel"


def test_row_to_names_list(df):
    "Test output if row_numbers is a list."
    df = df.row_to_names([1, 2])
    assert df.columns[0] == "2.456234_3.2346125"
    assert df.columns[1] == "2_3"
    assert df.columns[2] == "leopard_lion"
    assert df.columns[3] == "Shanghai_Basel"


def test_row_to_names_delete_this_row(df):
    df = df.row_to_names(2, remove_rows=True)
    assert df.to_series(0)[0] == 1.234_523_45
    assert df.to_series(1)[0] == 1
    assert df.to_series(2)[0] == "rabbit"
    assert df.to_series(3)[0] == "Cambridge"


def test_row_to_names_list_delete_this_row(df):
    df = df.row_to_names([2], remove_rows=True)
    assert df.to_series(0)[0] == 1.234_523_45
    assert df.to_series(1)[0] == 1
    assert df.to_series(2)[0] == "rabbit"
    assert df.to_series(3)[0] == "Cambridge"


def test_row_to_names_delete_above(df):
    df = df.row_to_names(2, remove_rows_above=True)
    assert df.to_series(0)[0] == 3.234_612_5
    assert df.to_series(1)[0] == 3
    assert df.to_series(2)[0] == "lion"
    assert df.to_series(3)[0] == "Basel"


def test_row_to_names_delete_above_list(df):
    "Test output if row_numbers is a list"
    df = df.row_to_names(slice(2, 4), remove_rows_above=True)
    assert df.to_series(0)[0] == 3.234_612_5
    assert df.to_series(1)[0] == 3
    assert df.to_series(2)[0] == "lion"
    assert df.to_series(3)[0] == "Basel"


def test_row_to_names_delete_above_delete_rows(df):
    """
    Test output for remove_rows=True
    and remove_rows_above=True
    """
    df = df.row_to_names(slice(2, 4), remove_rows=True, remove_rows_above=True)
    assert df.to_series(0)[0] == 2.456234
    assert df.to_series(1)[0] == 2
    assert df.to_series(2)[0] == "leopard"
    assert df.to_series(3)[0] == "Shanghai"


def test_row_to_names_delete_above_delete_rows_scalar(df):
    """
    Test output for remove_rows=True
    and remove_rows_above=True
    """
    df = df.row_to_names(2, remove_rows=True, remove_rows_above=True)
    assert df.to_series(0)[0] == 1.23452345
    assert df.to_series(1)[0] == 1
    assert df.to_series(2)[0] == "rabbit"
    assert df.to_series(3)[0] == "Cambridge"


def test_row_to_names_open_slice(df):
    """
    Test output if row_numbers is a slice
    without a start or a stop
    """
    out = df.row_to_names(slice(None, 1), remove_rows=True)
    assert out.columns == ["1.23452345", "1", "rabbit", "Cambridge"]
    assert out.height == 8
    out = df.row_to_names(slice(-1, None), remove_rows=True, remove_rows_above=True)
    assert out.columns == ["3.2346125", "3", "lion", "Basel"]
    assert out.is_empty()


def test_row_to_names_not_a_slice_remove_rows_above(df):
    with pytest.raises(
        ValueError, match=r"The remove_rows_above argument is applicable.+"
    ):
        df.row_to_names([1, 3], remove_rows_above=True)


@pytest.mark.parametrize(
    "row_numbers, positive, remove_rows, remove_rows_above",
    [
        (-1, 8, True, False),
        (-1, 8, False, True),
        (-1, 8, True, True),
        ([-1], [8], True, False),
        ([-3, -2], [6, 7], True, False),
    ],
)
def test_row_to_names_negative_row_numbers(
    df, row_numbers, positive, remove_rows, remove_rows_above
):
    "Test that negative row numbers count from the end, as in pandas."
    kwargs = {"remove_rows": remove_rows, "remove_rows_above": remove_rows_above}
    expected = df.row_to_names(positive, **kwargs)
    result = df.row_to_names(row_numbers, **kwargs)
    assert_frame_equal(result, expected)
