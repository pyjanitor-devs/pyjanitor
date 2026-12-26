import pandas as pd
import pytest

from janitor.errors import JanitorError


@pytest.mark.functions
def test_clean_names_method_chain(dataframe):
    """Tests clean_names default args in a method chain."""
    df = dataframe.clean_names()
    expected_columns = [
        "a",
        "bell_chart",
        "decorated_elephant",
        "animals@#$%^",
        "cities",
    ]
    assert set(df.columns) == set(expected_columns)


@pytest.mark.functions
def test_clean_names_special_characters(dataframe):
    """Tests clean_names `remove_special` parameter."""
    df = dataframe.clean_names(remove_special=True)
    expected_columns = [
        "a",
        "bell_chart",
        "decorated_elephant",
        "animals",
        "cities",
    ]
    assert set(df.columns) == set(expected_columns)


@pytest.mark.functions
def test_clean_names_uppercase(dataframe):
    """Tests clean_names `case_type` parameter = upper."""
    df = dataframe.clean_names(case_type="upper", remove_special=True)
    expected_columns = [
        "A",
        "BELL_CHART",
        "DECORATED_ELEPHANT",
        "ANIMALS",
        "CITIES",
    ]
    assert set(df.columns) == set(expected_columns)


@pytest.mark.functions
def test_clean_names_original_columns(dataframe):
    """Tests clean_names `preserve_original_columns` parameter."""
    df = dataframe.clean_names(preserve_original_labels=True)
    expected_columns = [
        "a",
        "Bell__Chart",
        "decorated-elephant",
        "animals@#$%^",
        "cities",
    ]
    assert set(df.original_labels) == set(expected_columns)


@pytest.mark.functions
def test_multiindex_clean_names(multiindex_dataframe):
    """Tests clean_names default args on a multi-index dataframe."""
    df = multiindex_dataframe.clean_names()

    levels = [
        ["a", "bell_chart", "decorated_elephant"],
        ["b", "normal_distribution", "r_i_p_rhino"],
    ]

    codes = [[0, 1, 2], [0, 1, 2]]

    expected_columns = pd.MultiIndex(levels=levels, codes=codes)
    assert set(df.columns) == set(expected_columns)


@pytest.mark.functions
@pytest.mark.parametrize("strip_underscores", ["both", True, "right", "r", "left", "l"])
def test_clean_names_strip_underscores(
    multiindex_dataframe,
    strip_underscores,
):
    """Tests clean_names `strip_underscores` param on a multi-index
    dataframe.
    """
    if strip_underscores in ["right", "r"]:
        df = multiindex_dataframe.rename(columns=lambda x: x + "_")
    elif strip_underscores in ["left", "l"]:
        df = multiindex_dataframe.rename(columns=lambda x: "_" + x)
    elif strip_underscores in ["both", None]:
        df = multiindex_dataframe.rename(columns=lambda x: "_" + x + "_")
    else:
        df = multiindex_dataframe
    df = df.clean_names(strip_underscores=strip_underscores)

    levels = [
        ["a", "bell_chart", "decorated_elephant"],
        ["b", "normal_distribution", "r_i_p_rhino"],
    ]

    codes = [[1, 0, 2], [1, 0, 2]]

    expected_columns = pd.MultiIndex(levels=levels, codes=codes)
    assert set(df.columns) == set(expected_columns)


@pytest.mark.functions
def test_clean_names_strip_accents():
    """Tests clean_names `strip_accents` parameter."""
    df = pd.DataFrame({"João": [1, 2], "Лука́ся": [1, 2], "Käfer": [1, 2]})
    df = df.clean_names(strip_accents=True)
    expected_columns = ["joao", "лукася", "kafer"]
    assert set(df.columns) == set(expected_columns)


@pytest.mark.functions
def test_incorrect_strip_underscores(multiindex_dataframe):
    """Checks error is thrown when `strip_underscores` is given an
    invalid argument.
    """
    with pytest.raises(JanitorError):
        multiindex_dataframe.clean_names(strip_underscores="hello")


@pytest.mark.functions
def test_clean_names_preserve_case_true(multiindex_dataframe):
    """Tests clean_names `case_type` parameter = preserve."""
    df = multiindex_dataframe.clean_names(case_type="preserve")

    levels = [
        ["a", "Bell_Chart", "decorated_elephant"],
        ["b", "Normal_Distribution", "r_i_p_rhino"],
    ]

    codes = [[1, 0, 2], [1, 0, 2]]

    expected_columns = pd.MultiIndex(levels=levels, codes=codes)
    assert set(df.columns) == set(expected_columns)


@pytest.mark.functions
def test_clean_names_camelcase_to_snake(dataframe):
    """Tests clean_names `case_type` parameter = snake."""
    df = (
        dataframe.select_columns("a")
        .rename_column("a", "AColumnName")
        .clean_names(case_type="snake")
    )
    assert list(df.columns) == ["a_column_name"]


@pytest.mark.functions
def test_clean_names_camelcase_to_snake_multi(dataframe):
    """Tests clean_names `case_type` parameter = snake on a multi-index
    dataframe.
    """
    df = (
        dataframe.select_columns("a", "Bell__Chart", "decorated-elephant")
        .rename_column("a", "snakesOnAPlane")
        .rename_column("Bell__Chart", "SnakesOnAPlane2")
        .rename_column("decorated-elephant", "snakes_on_a_plane3")
        .clean_names(case_type="snake", strip_underscores=True, remove_special=True)
    )
    assert list(df.columns) == [
        "snakes_on_a_plane",
        "snakes_on_a_plane2",
        "snakes_on_a_plane3",
    ]


@pytest.mark.functions
def test_clean_names_enforce_string(dataframe):
    """Tests clean_names `enforce_string` parameter."""
    df = dataframe.rename(columns={"a": 1}).clean_names(enforce_string=True)
    for c in df.columns:
        assert isinstance(c, str)


@pytest.mark.functions
def test_clean_names_truncate_limit(dataframe):
    """Tests clean_names `truncate_limit` parameter."""
    df = dataframe.clean_names(truncate_limit=7)
    expected_columns = ["a", "bell_ch", "decorat", "animals", "cities"]
    assert set(df.columns) == set(expected_columns)


@pytest.mark.functions
def test_clean_names_whitespace():
    """Tests clean_names removes leading/trailing whitespace from column names."""
    df = pd.DataFrame(
        {
            "  Hello World  ": [1, 2],
            "\tFoo Bar\t": [3, 4],
            "\nBaz Qux\n": [5, 6],
        }
    )
    result = df.clean_names(strip_underscores=True, case_type="lower")

    assert result.columns.tolist() == [
        "hello_world",
        "foo_bar",
        "baz_qux",
    ]


@pytest.mark.functions
def test_clean_names_does_not_mutate_dataframe(dataframe):
    """Tests clean_names returns a new DataFrame and does not mutate input."""
    original = dataframe.copy()
    result = original.clean_names(remove_special=True)

    assert result is not original
    assert list(original.columns) == [
        "a",
        "Bell__Chart",
        "decorated-elephant",
        "animals@#$%^",
        "cities",
    ]
    assert list(result.columns) == [
        "a",
        "bell_chart",
        "decorated_elephant",
        "animals",
        "cities",
    ]


@pytest.mark.functions
def test_charac():
    """Ensure non standard characters and spaces have been cleaned up."""

    df = pd.DataFrame(
        {
            r"Current accountbalance(in % of GDP)": range(5),
        }
    )
    df = df.clean_names(strip_underscores=True, case_type="lower")

    assert "current_accountbalance_in_%_of_gdp" in df.columns


def test_clean_column_values_error():
    """Raise if both axis and column_names are None"""
    raw = pd.DataFrame({"raw": ["Abçdê fgí j"]})
    with pytest.raises(
        ValueError,
        match="Kindly provide an argument to `column_names`, if axis is None.",
    ):
        raw.clean_names(axis=None, column_names=None)


def test_clean_column_values():
    """Clean column values"""
    raw = pd.DataFrame({"raw": ["Abçdê fgí j"]})
    outcome = raw.clean_names(axis=None, column_names="raw").squeeze()
    assert outcome == "abcde_fgi_j"


def test_clean_names_enforce_str():
    """Test enforce_strings on non string columns"""
    df = pd.DataFrame({1: [3, 4], 11: [5, 6]})
    outcome = df.clean_names().columns.tolist()
    assert outcome == ["1", "11"]


def test_normalize_1():
    """Test _normalize_1 normalization."""
    from janitor.functions.clean_names import _normalize_1

    raw = pd.Series(
        [
            "A b/c:d?e(f)g-h.i",
            "O'Neil’s\xa0Test",
            "foo@bar baz@",
        ]
    )
    expected = pd.Series(
        [
            "A_b_c_d_e_f_g_h_i",
            "ONeils_Test",
            "foo_bar_baz@",
        ]
    )
    result = _normalize_1(raw)
    assert result.equals(expected)


def test_clean_names_normalization_cases():
    """Test clean_names normalization using cases from test_normalize_1."""
    df = pd.DataFrame(
        {
            "A b/c:d?e(f)g-h.i": [1],
            "O'Neil’s\xa0Test": [2],
            "foo@bar baz@": [3],
        }
    )
    expected_columns = [
        "a_b_c_d_e_f_g_h_i",
        "oneils_test",
        "foo_bar_baz@",
    ]
    result = df.clean_names()
    assert result.columns.tolist() == expected_columns


@pytest.mark.functions
def test_clean_names_idempotent_messy_columns():
    """Verify clean_names is idempotent on messy column names."""
    df = pd.DataFrame(
        {
            "  Hello World  ": [1, 2],
            "\tFoo Bar\t": [3, 4],
            "Bell__Chart": [5, 6],
            "decorated-elephant": [7, 8],
            "Animals@#$%^": [9, 10],
            "A b/c:d?e(f)g-h.i": [11, 12],
            "O'Neil’s\xa0Test": [13, 14],
            "Café / Naïve (1)": [15, 16],
            "user@domain.com": [17, 18],
        }
    )

    once = df.clean_names()
    twice = once.copy().clean_names()

    assert once.columns.tolist() != df.columns.tolist()
    pd.testing.assert_frame_equal(twice, once)


@pytest.mark.functions
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"remove_special": True},
        {"strip_underscores": True, "remove_special": True},
    ],
)
def test_clean_names_idempotent_duplicate_columns(kwargs):
    """Verify clean_names is idempotent when cleaning produces duplicate columns."""
    df = pd.DataFrame(
        {
            "My Col": [1, 2],
            "my_col": [3, 4],
            "MY-COL": [5, 6],
            "  my col  ": [7, 8],
            "my_col!": [9, 10],
            "_my_col_": [11, 12],
        }
    )

    once = df.clean_names(**kwargs)
    twice = once.copy().clean_names(**kwargs)

    assert once.columns.duplicated().any()
    pd.testing.assert_frame_equal(twice, once)


@pytest.mark.functions
@pytest.mark.parametrize("case_type", ["lower", "upper", "preserve", "snake"])
@pytest.mark.parametrize(
    "strip_underscores",
    [None, "left", "l", "right", "r", "both", True],
)
@pytest.mark.parametrize("remove_special", [False, True])
def test_clean_names_idempotent_parameter_combinations(
    case_type,
    strip_underscores,
    remove_special,
):
    """Verify clean_names is idempotent across core parameter combinations."""
    df = pd.DataFrame(
        {
            "  Hello World  ": [1, 2],
            "__Bell__Chart__": [3, 4],
            "CamelCaseName": [5, 6],
            "decorated-elephant!": [7, 8],
            "Animals@#$%^": [9, 10],
            "Café (Naïve)": [11, 12],
        }
    )

    kwargs = {
        "case_type": case_type,
        "strip_underscores": strip_underscores,
        "remove_special": remove_special,
    }
    once = df.clean_names(**kwargs)
    twice = once.copy().clean_names(**kwargs)

    pd.testing.assert_frame_equal(twice, once)


@pytest.mark.functions
@pytest.mark.parametrize(
    "kwargs",
    [
        {"strip_whitespace": False},
        {"strip_accents": False},
        {"preserve_original_labels": False},
        {"truncate_limit": 7},
        {
            "case_type": "snake",
            "strip_underscores": True,
            "remove_special": True,
            "strip_accents": True,
        },
        {
            "case_type": "upper",
            "strip_underscores": "both",
            "remove_special": True,
            "strip_whitespace": False,
        },
    ],
)
def test_clean_names_idempotent_additional_options(kwargs):
    """Verify clean_names is idempotent with additional optional arguments."""
    df = pd.DataFrame(
        {
            "  Hello World  ": [1, 2],
            "__Bell__Chart__": [3, 4],
            "CamelCaseName": [5, 6],
            "decorated-elephant": [7, 8],
            "Café / Naïve (1)": [9, 10],
            "Animals@#$%^": [11, 12],
        }
    )

    once = df.clean_names(**kwargs)
    twice = once.copy().clean_names(**kwargs)

    pd.testing.assert_frame_equal(twice, once)


@pytest.mark.functions
def test_clean_names_idempotent_non_string_columns():
    """Verify clean_names is idempotent on non-string column labels."""
    df = pd.DataFrame({1: [1, 2], 11: [3, 4], 2.5: [5, 6]})

    once = df.clean_names(enforce_string=True)
    twice = once.copy().clean_names(enforce_string=True)

    pd.testing.assert_frame_equal(twice, once)


@pytest.mark.functions
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"case_type": "preserve"},
        {"case_type": "upper", "strip_underscores": True, "remove_special": True},
    ],
)
def test_clean_names_idempotent_multiindex_columns(multiindex_dataframe, kwargs):
    """Verify clean_names is idempotent on MultiIndex columns."""
    once = multiindex_dataframe.clean_names(**kwargs)
    twice = once.copy().clean_names(**kwargs)

    pd.testing.assert_frame_equal(twice, once)


@pytest.mark.functions
def test_clean_names_idempotent_index():
    """Verify clean_names is idempotent when cleaning index labels."""
    df = pd.DataFrame(
        {"val": [1, 2, 3]},
        index=pd.Index(["  Row One ", "Row-Two!", "__Row__Three__"], name="MyIdx"),
    )
    kwargs = {"axis": "index", "strip_underscores": True, "remove_special": True}

    once = df.clean_names(**kwargs)
    twice = once.copy().clean_names(**kwargs)

    pd.testing.assert_frame_equal(twice, once)

    mi_df = pd.DataFrame(
        {"val": [1, 2]},
        index=pd.MultiIndex.from_tuples(
            [("  A B ", "C-D!"), ("_E_F_", "G@H")],
            names=["Level 1", "Level 2"],
        ),
    )

    mi_once = mi_df.clean_names(**kwargs)
    mi_twice = mi_once.copy().clean_names(**kwargs)

    pd.testing.assert_frame_equal(mi_twice, mi_once)


@pytest.mark.functions
@pytest.mark.parametrize(
    "kwargs",
    [
        {"axis": None, "column_names": "raw"},
        {
            "axis": None,
            "column_names": "raw",
            "case_type": "snake",
            "strip_underscores": True,
            "remove_special": True,
        },
    ],
)
def test_clean_names_idempotent_column_values(kwargs):
    """Verify clean_names is idempotent when cleaning column values."""
    df = pd.DataFrame(
        {
            "raw": ["  Abçdê fgí j  ", "CamelCase", "__Foo-Bar!__"],
            "other": [1, 2, 3],
        }
    )

    once = df.clean_names(**kwargs)
    twice = once.copy().clean_names(**kwargs)

    pd.testing.assert_frame_equal(twice, once)
