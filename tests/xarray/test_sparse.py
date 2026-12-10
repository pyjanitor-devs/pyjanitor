"""Tests for the sparse conversion helpers."""

import sys

import numpy as np
import pytest
import scipy.sparse
import xarray as xr

import janitor  # noqa: F401

sparse = pytest.importorskip("sparse")


@pytest.fixture
def small_da():
    """Small 2D DataArray with coordinates, a name and attrs."""
    return xr.DataArray(
        np.array([[0, 1, 0], [2, 0, 3]]),
        dims=["x", "y"],
        coords=dict(x=[10, 20], y=[1.0, 2.0, 3.0]),
        name="counts",
        attrs=dict(units="m"),
    )


@pytest.mark.xarray
def test_tosparse(small_da):
    """tosparse wraps the data in a sparse.COO and keeps the metadata."""
    result = small_da.tosparse()

    assert isinstance(result.data, sparse.COO)
    xr.testing.assert_identical(result.copy(data=result.data.todense()), small_da)


@pytest.mark.xarray
def test_tosparse_already_sparse(small_da):
    """tosparse returns a sparse DataArray unchanged."""
    sparse_da = small_da.tosparse()
    assert sparse_da.tosparse() is sparse_da


@pytest.mark.xarray
def test_todense(small_da):
    """todense turns a sparse DataArray back into a NumPy-backed one."""
    result = small_da.tosparse().todense()

    assert isinstance(result.data, np.ndarray)
    xr.testing.assert_identical(result, small_da)


@pytest.mark.xarray
def test_todense_already_dense(small_da):
    """todense returns a dense DataArray unchanged."""
    assert small_da.todense() is small_da


@pytest.mark.xarray
@pytest.mark.parametrize(
    "method, fmt",
    [("to_scipy_sparse", "coo"), ("tocsc", "csc"), ("tocsr", "csr")],
)
@pytest.mark.parametrize("as_sparse", [False, True])
def test_scipy_conversions(small_da, method, fmt, as_sparse):
    """Dense and sparse DataArrays convert to the matching SciPy format."""
    da = small_da.tosparse() if as_sparse else small_da
    result = getattr(da, method)()

    assert scipy.sparse.issparse(result)
    assert result.format == fmt
    np.testing.assert_array_equal(result.toarray(), small_da.data)


@pytest.mark.xarray
@pytest.mark.parametrize("method", ["to_scipy_sparse", "tocsc", "tocsr"])
def test_scipy_conversions_need_2d(method):
    """SciPy sparse formats are two-dimensional only."""
    da = xr.DataArray(np.zeros((2, 2, 2)), dims=["a", "b", "c"])
    with pytest.raises(ValueError, match="two-dimensional"):
        getattr(da, method)()


@pytest.mark.xarray
def test_sparse_not_installed(small_da, monkeypatch):
    """A missing sparse package raises an ImportError with a hint."""
    monkeypatch.setitem(sys.modules, "sparse", None)
    with pytest.raises(ImportError, match="pip install sparse"):
        small_da.tosparse()
