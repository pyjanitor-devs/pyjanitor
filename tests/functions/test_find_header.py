import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def messy_spreadsheet():
    """Return a DataFrame mimicking a dirty spreadsheet export."""
    return pd.DataFrame(
        [
            ["Quarterly Sales Report", np.nan, np.nan],
            ["Generated on 2026 01 01", np.nan, np.nan],
            ["Customer ID", "Region", "Revenue"],
            ["C101", "North", 1500],
            ["C102", "South", 2300],
        ]
    )


@pytest.mark.functions
def test_find_header_default(messy_spreadsheet):
    """Detect first row without missing values."""
    row_idx = messy_spreadsheet.find_header()
    assert row_idx == 2


@pytest.mark.functions
def test_find_header_first_row_complete():
    """Detect header at row zero when top row is complete."""
    df = pd.DataFrame(
        {
            "a": [1, 2, 3],
            "b": [4, 5, 6],
        }
    )
    assert df.find_header() == 0


@pytest.mark.functions
def test_find_header_target_first_column(messy_spreadsheet):
    """Search for target label in first column."""
    row_idx = messy_spreadsheet.find_header("Customer ID")
    assert row_idx == 2


@pytest.mark.functions
def test_find_header_target_by_column_index(messy_spreadsheet):
    """Search for target label by column integer position."""
    row_idx = messy_spreadsheet.find_header("Revenue", column=2)
    assert row_idx == 2


@pytest.mark.functions
def test_find_header_target_by_column_name():
    """Search for target label by existing column label."""
    df = pd.DataFrame(
        {
            "col_x": [np.nan, "ID", "1"],
            "col_y": [np.nan, "Amount", "500"],
        }
    )
    row_idx = df.find_header(target="Amount", column="col_y")
    assert row_idx == 1


@pytest.mark.functions
def test_find_header_target_integer_column_with_named_columns():
    """Search for target label by column integer position on named columns."""
    df = pd.DataFrame(
        {
            "alpha": ["Report", "ID", "1"],
            "beta": [np.nan, "Revenue", "200"],
        }
    )
    row_idx = df.find_header("Revenue", column=1)
    assert row_idx == 1


@pytest.mark.functions
def test_find_header_target_integer_column_not_found():
    """Target missing on column integer position raises ValueError."""
    df = pd.DataFrame(
        {
            "alpha": ["Report", "ID", "1"],
            "beta": [np.nan, "Revenue", "200"],
        }
    )
    with pytest.raises(ValueError, match="column position 1"):
        df.find_header("Missing", column=1)


@pytest.mark.functions
def test_find_header_non_dataframe_raises():
    """Non DataFrame input raises TypeError."""
    from janitor.functions.find_header import find_header

    with pytest.raises(TypeError):
        find_header("not a dataframe")


@pytest.mark.functions
def test_find_header_column_label_precedence_over_position():
    """Column label matching takes precedence over integer position."""
    df = pd.DataFrame(
        [
            ["Report", np.nan],
            ["Other", "ID"],
            [1, 2],
        ],
        columns=[1, 0],
    )
    # Column labelled 1 holds ["Report", "Other", 1], not "ID".
    with pytest.raises(ValueError, match="column 1"):
        df.find_header("ID", column=1)
    assert df.find_header("ID", column=0) == 1


@pytest.mark.functions
def test_find_header_bool_column_raises_value_error(messy_spreadsheet):
    """Boolean column argument raises ValueError instead of indexing as int."""
    with pytest.raises(ValueError, match="cannot be a boolean"):
        messy_spreadsheet.find_header("Customer ID", column=True)


@pytest.mark.functions
def test_find_header_unhashable_column_raises_value_error(messy_spreadsheet):
    """Unhashable column argument raises ValueError instead of TypeError."""
    with pytest.raises(ValueError, match="not a valid column label or position"):
        messy_spreadsheet.find_header("Customer ID", column=[0])


@pytest.mark.functions
def test_find_header_duplicate_column_label_raises():
    """Duplicate column label raises ValueError instead of returning a frame."""
    df = pd.DataFrame([["ID", "Other"], [1, 2]], columns=["dup", "dup"])
    with pytest.raises(ValueError, match="matched multiple columns"):
        df.find_header("ID", column="dup")


@pytest.mark.functions
def test_find_header_nullable_string_dtype():
    """Nullable string Series with pd.NA matches cleanly without NA ambiguity."""
    df = pd.DataFrame({"a": pd.Series([pd.NA, "ID", "C1"], dtype="string")})
    assert df.find_header("ID", column="a") == 1


@pytest.mark.functions
def test_find_header_numpy_integer_and_bool_columns(messy_spreadsheet):
    """NumPy integer positions work while NumPy booleans raise ValueError."""
    named = pd.DataFrame({"alpha": [np.nan, "ID"], "beta": [np.nan, "Region"]})
    assert named.find_header("Region", column=np.int64(1)) == 1
    with pytest.raises(ValueError, match="cannot be a boolean"):
        messy_spreadsheet.find_header("Customer ID", column=np.bool_(True))


@pytest.mark.functions
def test_find_header_list_like_target_compares_per_cell():
    """List-like targets compare per cell rather than broadcasting across rows."""
    numeric_df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    for target in ([1, 2], (1, 2), [1]):
        with pytest.raises(ValueError, match="not found"):
            numeric_df.find_header(target)

    tuple_df = pd.DataFrame(
        {
            "a": [("Title",), ("ID", "Name"), ("C1", "Val")],
            "b": [0, 1, 2],
        }
    )
    assert tuple_df.find_header(("ID", "Name")) == 1

    array_df = pd.DataFrame(
        {
            "a": [np.array(["Title"]), np.array(["ID", "Name"])],
            "b": [0, 1],
        }
    )
    assert array_df.find_header(np.array(["ID", "Name"])) == 1


@pytest.mark.functions
def test_find_header_empty_df_raises():
    """Empty dataframe raises ValueError."""
    df = pd.DataFrame()
    with pytest.raises(ValueError, match="empty DataFrame"):
        df.find_header()


@pytest.mark.functions
def test_find_header_no_complete_row_raises():
    """Dataframe with all rows having missing values raises ValueError."""
    df = pd.DataFrame(
        [
            [np.nan, 1],
            [2, np.nan],
        ]
    )
    with pytest.raises(ValueError, match="No complete row found"):
        df.find_header()


@pytest.mark.functions
def test_find_header_target_not_found_raises(messy_spreadsheet):
    """Target missing in target column raises ValueError."""
    with pytest.raises(ValueError, match="not found"):
        messy_spreadsheet.find_header("NonexistentHeader")


@pytest.mark.functions
def test_find_header_invalid_column_raises(messy_spreadsheet):
    """Invalid column position or name raises ValueError."""
    with pytest.raises(ValueError, match="Column .* not found"):
        messy_spreadsheet.find_header("Revenue", column=99)


@pytest.mark.functions
@pytest.mark.parametrize("column", ["nonexistent", 1, 0])
def test_find_header_column_without_target_raises(messy_spreadsheet, column):
    """Passing column when target is None raises ValueError."""
    with pytest.raises(
        ValueError, match="`column` cannot be provided when `target` is None"
    ):
        messy_spreadsheet.find_header(None, column=column)


@pytest.mark.functions
def test_row_to_names_with_find_header(messy_spreadsheet):
    """Verify row to names integration when passing find header string."""
    cleaned = messy_spreadsheet.row_to_names(
        row_numbers="find_header",
        remove_rows=True,
        remove_rows_above=True,
        reset_index=True,
    )
    assert list(cleaned.columns) == ["Customer ID", "Region", "Revenue"]
    assert len(cleaned) == 2
    assert cleaned.iloc[0, 0] == "C101"
    assert cleaned.iloc[1, 2] == 2300


@pytest.mark.functions
def test_row_to_names_invalid_string_raises(messy_spreadsheet):
    """Verify row to names raises ValueError for unsupported string."""
    with pytest.raises(ValueError, match="Unsupported string option"):
        messy_spreadsheet.row_to_names("unsupported_option")


@pytest.mark.functions
def test_row_to_names_invalid_type_raises(messy_spreadsheet):
    """Verify row to names raises TypeError for unsupported type."""
    with pytest.raises(TypeError, match="row_numbers should be either"):
        messy_spreadsheet.row_to_names(3.14)
