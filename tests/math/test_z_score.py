import numpy as np
import pandas as pd
import pytest


@pytest.mark.functions
def test_z_score():
    s = pd.Series([0, 1, 2, 3, -1])

    m = s.mean()
    st = s.std()

    ans = (s - m) / st

    d = {}

    assert (s.z_score(moments_dict=d) == ans).all()
    assert (s.z_score().index == s.index).all()

    assert d["mean"] == m
    assert d["std"] == st


@pytest.mark.functions
def test_z_score_constant_series():
    """A constant Series gives a Series of zeros, not a scalar."""
    s = pd.Series([5, 5, np.nan, 5], index=list("abcd"), name="x")
    d = {}

    result = s.z_score(moments_dict=d)

    expected = pd.Series([0.0, 0.0, np.nan, 0.0], index=list("abcd"), name="x")
    pd.testing.assert_series_equal(result, expected)
    assert d == {"mean": 5.0, "std": 0.0}
