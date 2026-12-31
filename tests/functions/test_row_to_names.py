import pandas as pd
import pytest


@pytest.mark.functions
def test_row_to_names(dataframe):
    df = dataframe.row_to_names(2)
    assert df.columns[0] == 3
    assert df.columns[1] == 3.234_612_5
    assert df.columns[2] == 3
    assert df.columns[3] == "lion"
    assert df.columns[4] == "Basel"


@pytest.mark.functions
def test_row_to_names_single_list(dataframe):
    "Test output if row_numbers is a list, and contains a single item."
    df = dataframe.row_to_names([2])
    assert df.columns[0] == 3
    assert df.columns[1] == 3.234_612_5
    assert df.columns[2] == 3
    assert df.columns[3] == "lion"
    assert df.columns[4] == "Basel"


@pytest.mark.functions
def test_row_to_names_list(dataframe):
    "Test output if row_numbers is a list."
    df = dataframe.row_to_names([1, 2])
    assert df.columns[0] == (2, 3)
    assert df.columns[1] == (2.456_234, 3.234_612_5)
    assert df.columns[2] == (2, 3)
    assert df.columns[3] == ("leopard", "lion")
    assert df.columns[4] == ("Shanghai", "Basel")


@pytest.mark.functions
def test_row_to_names_delete_this_row(dataframe):
    df = dataframe.row_to_names(2, remove_rows=True)
    assert df.iloc[2, 0] == 1
    assert df.iloc[2, 1] == 1.234_523_45
    assert df.iloc[2, 2] == 1
    assert df.iloc[2, 3] == "rabbit"
    assert df.iloc[2, 4] == "Cambridge"


@pytest.mark.functions
def test_row_to_names_delete_the_row_without_resetting_index(dataframe):
    """Test that executes row_to_names while deleting the given row
    index while not resetting the index"""
    df = dataframe.row_to_names(2, remove_rows=True)
    expected_index = pd.Index([0, 1, 3, 4, 5, 6, 7, 8])
    pd.testing.assert_index_equal(df.index, expected_index)


@pytest.mark.functions
def test_row_to_names_delete_above(dataframe):
    df = dataframe.row_to_names(2, remove_rows_above=True)
    assert df.iloc[0, 0] == 3
    assert df.iloc[0, 1] == 3.234_612_5
    assert df.iloc[0, 2] == 3
    assert df.iloc[0, 3] == "lion"
    assert df.iloc[0, 4] == "Basel"


@pytest.mark.functions
def test_row_to_names_delete_above_slice(dataframe):
    "Test output if row_numbers is a slice"
    df = dataframe.row_to_names(slice(2, 4), remove_rows_above=True)
    assert df.iloc[0, 0] == 3
    assert df.iloc[0, 1] == 3.234_612_5
    assert df.iloc[0, 2] == 3
    assert df.iloc[0, 3] == "lion"
    assert df.iloc[0, 4] == "Basel"


@pytest.mark.functions
def test_row_to_names_delete_above_open_slice(dataframe):
    "Test output if row_numbers is a slice without a start or a stop"
    df = dataframe.row_to_names(slice(None, 2), remove_rows_above=True)
    assert len(df) == 9
    df = dataframe.row_to_names(slice(-2, None), remove_rows_above=True)
    assert len(df) == 2
    df = dataframe.row_to_names(
        slice(-2, None), remove_rows=True, remove_rows_above=True
    )
    assert df.empty


@pytest.mark.functions
def test_row_to_names_delete_above_delete_rows(dataframe):
    """
    Test output for remove_rows=True
    and remove_rows_above=True
    """
    df = dataframe.row_to_names(slice(2, 4), remove_rows=True, remove_rows_above=True)
    assert df.iloc[0, 0] == 2
    assert df.iloc[0, 1] == 2.456234
    assert df.iloc[0, 2] == 2
    assert df.iloc[0, 3] == "leopard"
    assert df.iloc[0, 4] == "Shanghai"


@pytest.mark.functions
def test_row_to_names_delete_above_is_a_list(dataframe):
    "Raise if row_numbers is a list"
    with pytest.raises(
        ValueError, match=r"The remove_rows_above argument is applicable.+"
    ):
        dataframe.row_to_names([1, 3], remove_rows_above=True)


@pytest.mark.functions
def test_row_to_names_delete_above_without_resetting_index(dataframe):
    """Test that executes row_to_names while deleting the all rows
    above the given row index while not resetting the index"""
    df = dataframe.row_to_names(2, remove_rows_above=True)
    expected_index = pd.Index([2, 3, 4, 5, 6, 7, 8])
    pd.testing.assert_index_equal(df.index, expected_index)


@pytest.mark.functions
def test_row_to_names_delete_above_with_resetting_index(dataframe):
    """Test that executes row_to_names while deleting the all rows
    above the given row index while resetting the index"""
    df = dataframe.row_to_names(2, remove_rows_above=True, reset_index=True)
    expected_index = pd.RangeIndex(start=0, stop=7, step=1)
    pd.testing.assert_index_equal(df.index, expected_index)


@pytest.mark.functions
def test_row_to_names_delete_the_row_with_resetting_index(dataframe):
    """Test that executes row_to_names while deleting the given row
    index while resetting the index"""
    df = dataframe.row_to_names(2, remove_rows=True, reset_index=True)
    expected_index = pd.RangeIndex(start=0, stop=8, step=1)
    pd.testing.assert_index_equal(df.index, expected_index)


@pytest.mark.functions
@pytest.mark.parametrize(
    "remove_rows, remove_rows_above",
    [(True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("reset_index", [False, True])
def test_row_to_names_negative_integer(
    dataframe, remove_rows, remove_rows_above, reset_index
):
    "Test that a negative row number counts from the end, like a positive one."
    kwargs = {
        "remove_rows": remove_rows,
        "remove_rows_above": remove_rows_above,
        "reset_index": reset_index,
    }
    expected = dataframe.row_to_names(len(dataframe) - 2, **kwargs)
    result = dataframe.row_to_names(-2, **kwargs)
    pd.testing.assert_frame_equal(result, expected)
