from math import fabs, floor

import numpy as np
import pandas as pd
import pytest

from janitor import clean_names
from janitor.utils import idempotent


@pytest.mark.utils
@pytest.mark.parametrize("func,data", [(fabs, -5), (floor, 10.45)])
def test__idempotence(func, data):
    idempotent(func, data)


@pytest.mark.utils
def test_idempotent_dataframe():
    """An idempotent DataFrame function passes, with missing values."""
    df = pd.DataFrame({"Column One": [1.0, np.nan], "Column Two": ["a", None]})
    idempotent(clean_names, df)


@pytest.mark.utils
def test_idempotent_dataframe_with_arguments():
    """Positional and keyword arguments are passed to both calls."""
    df = pd.DataFrame({"a": [1, 1, 2], "b": [np.nan, np.nan, 3.0]})
    idempotent(pd.DataFrame.drop_duplicates, df, ["a"], keep="last")


@pytest.mark.utils
def test_not_idempotent_dataframe():
    """A function that changes its own output raises ValueError."""
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="not idempotent"):
        idempotent(lambda data: data.assign(a=data["a"] + 1), df)


@pytest.mark.utils
def test_not_idempotent_dataframe_dtype():
    """Equal values with a different dtype on the second call raise."""

    def to_float_then_object(data):
        if data["a"].dtype == "int64":
            return data.astype({"a": "float64"})
        return data.astype({"a": "object"})

    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="not idempotent"):
        idempotent(to_float_then_object, df)


@pytest.mark.utils
def test_not_idempotent_dataframe_small_float_change():
    """A small float change on every call raises: there is no tolerance."""
    df = pd.DataFrame({"a": [1.0, np.nan]})
    with pytest.raises(ValueError, match="not idempotent"):
        idempotent(lambda data: data * 1.000001, df)


@pytest.mark.utils
def test_not_idempotent_dataframe_in_place():
    """A function that modifies its input in place is still checked."""

    def add_one_in_place(data):
        data["a"] += 1
        return data

    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="not idempotent"):
        idempotent(add_one_in_place, df)


@pytest.mark.utils
def test_idempotent_series():
    """An idempotent Series function passes, with missing values."""
    series = pd.Series([" a ", None, "b "])
    idempotent(lambda data: data.str.strip(), series)


@pytest.mark.utils
def test_not_idempotent_series():
    """A Series function that changes its own output raises ValueError."""
    series = pd.Series([1.0, np.nan])
    with pytest.raises(ValueError, match="not idempotent"):
        idempotent(lambda data: data + 1, series)


@pytest.mark.utils
def test_not_idempotent_scalar():
    """The scalar comparison still raises for a non-idempotent function."""
    with pytest.raises(ValueError, match="not idempotent"):
        idempotent(lambda x: x + 1, 1)
