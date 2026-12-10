"""
Functions to augment XArray DataArrays and Datasets with additional
functionality.
"""

from typing import Union

import numpy as np
import pandas_flavor as pf
import xarray as xr


@pf.register_xarray_dataarray_method
def clone_using(
    da: xr.DataArray,
    np_arr: np.array,
    use_coords: bool = True,
    use_attrs: bool = False,
    new_name: str = None,
) -> xr.DataArray:
    """
    Given a NumPy array, return an XArray `DataArray` which contains the same
    dimension names and (optionally) coordinates and other properties as the
    supplied `DataArray`.

    This is similar to `xr.DataArray.copy()` with more specificity for
    the type of cloning you would like to perform - the different properties
    that you desire to mirror in the new `DataArray`.

    If the coordinates from the source `DataArray` are not desired, the shape
    of the source and new NumPy arrays don't need to match.
    The number of dimensions do, however.

    Examples:
        Making a new `DataArray` from a previous one, keeping the
        dimension names but dropping the coordinates (the input NumPy array
        is of a different size):

        >>> import xarray as xr
        >>> import janitor.xarray
        >>> da = xr.DataArray(
        ...     np.zeros((512, 1024)),
        ...     dims=["ax_1", "ax_2"],
        ...     coords=dict(ax_1=np.linspace(0, 1, 512), ax_2=np.logspace(-2, 2, 1024)),
        ...     name="original",
        ... )
        >>> new_da = da.clone_using(
        ...     np.ones((4, 6)),
        ...     new_name="new_and_improved",
        ...     use_coords=False,
        ... )
        >>> new_da
        <xarray.DataArray 'new_and_improved' (ax_1: 4, ax_2: 6)> Size: 192B
        array([[1., 1., 1., 1., 1., 1.],
               [1., 1., 1., 1., 1., 1.],
               [1., 1., 1., 1., 1., 1.],
               [1., 1., 1., 1., 1., 1.]])
        Dimensions without coordinates: ax_1, ax_2

    Args:
        da: The `DataArray` supplied by the method itself.
        np_arr: The NumPy array which will be wrapped in a new `DataArray`
            given the properties copied over from the source `DataArray`.
        use_coords: If `True`, use the coordinates of the source
            `DataArray` for the coordinates of the newly-generated array.
            Shapes must match in this case. If `False`, only the number of
            dimensions must match.
        use_attrs: If `True`, copy over the `attrs` from the source
            `DataArray`.
            The data inside `attrs` itself is not copied, only the mapping.
            Otherwise, use the supplied attrs.
        new_name: If set, use as the new name of the returned `DataArray`.
            Otherwise, use the name of `da`.

    Raises:
        ValueError: If number of dimensions in `NumPy` array and
            `DataArray` do not match.
        ValueError: If shape of `NumPy` array and `DataArray`
            do not match.

    Returns:
        A `DataArray` styled like the input `DataArray` containing the
            NumPy array data.
    """

    if np_arr.ndim != da.ndim:
        raise ValueError(
            "Number of dims in the NumPy array and the DataArray must match."
        )

    if use_coords and not all(
        np_ax_len == da_ax_len for np_ax_len, da_ax_len in zip(np_arr.shape, da.shape)
    ):
        raise ValueError(
            "Input NumPy array and DataArray must have the same "
            "shape if copying over coordinates."
        )

    return xr.DataArray(
        np_arr,
        dims=da.dims,
        coords=da.coords if use_coords else None,
        attrs=da.attrs.copy() if use_attrs else None,
        name=new_name if new_name is not None else da.name,
    )


@pf.register_xarray_dataset_method
@pf.register_xarray_dataarray_method
def convert_datetime_to_number(
    da_or_ds: Union[xr.DataArray, xr.Dataset],
    time_units: str,
    dim: str = "time",
) -> Union[xr.DataArray, xr.Dataset]:
    """Convert the coordinates of a datetime axis to a human-readable float
    representation.

    Examples:
        Convert a `DataArray`'s time dimension coordinates from
        minutes to seconds:

        >>> import numpy as np
        >>> import xarray as xr
        >>> import janitor.xarray
        >>> timepoints = 5
        >>> da = xr.DataArray(
        ...     np.array([2, 8, 0, 1, 7, 7]),
        ...     dims="time",
        ...     coords=dict(time=np.arange(6) * np.timedelta64(1, "m")),
        ... )
        >>> da_minutes = da.convert_datetime_to_number("s", dim="time")
        >>> da_minutes
        <xarray.DataArray (time: 6)> Size: 48B
        array([2, 8, 0, 1, 7, 7])
        Coordinates:
          * time     (time) float64 48B 0.0 60.0 120.0 180.0 240.0 300.0

    Args:
        da_or_ds: XArray object.
        time_units: Numpy timedelta string specification for the unit you
            would like to convert the coordinates to.
        dim: The time dimension whose coordinates are datetime objects.

    Returns:
        The original XArray object with the time dimension reassigned.
    """

    times = da_or_ds.coords[dim].data / np.timedelta64(1, time_units)

    return da_or_ds.assign_coords({dim: times})


def _import_sparse():
    """Import the optional `sparse` package.

    Raises:
        ImportError: If `sparse` is not installed.

    Returns:
        The `sparse` module.
    """
    try:
        import sparse
    except ImportError as e:
        raise ImportError(
            "This function requires the `sparse` package. Install it with "
            "`pip install sparse` or `conda install -c conda-forge sparse`."
        ) from e
    return sparse


def _to_scipy_sparse(da: xr.DataArray, method: str):
    """Convert a two-dimensional `DataArray` to a SciPy sparse array.

    Args:
        da: An XArray `DataArray`, backed by a dense or a `sparse.COO` array.
        method: The `sparse.COO` method that does the conversion.

    Raises:
        ValueError: If `da` is not two-dimensional.

    Returns:
        The SciPy sparse array returned by `method`.
    """
    if da.ndim != 2:
        raise ValueError(
            f"`{method}` needs a two-dimensional DataArray, got {da.ndim} dimension(s)."
        )
    sparse = _import_sparse()
    coo = da.data if isinstance(da.data, sparse.COO) else sparse.COO(da.data)
    return getattr(coo, method)()


@pf.register_xarray_dataarray_method
def tosparse(da: xr.DataArray) -> xr.DataArray:
    """Convert the data of a `DataArray` to a `sparse.COO` array.

    Dimensions, coordinates, name and attributes are kept.
    A `DataArray` that already holds a `sparse.COO` array is returned
    unchanged.

    Requires the [`sparse`](https://sparse.pydata.org) package.

    Examples:
        >>> import numpy as np
        >>> import xarray as xr
        >>> import janitor.xarray
        >>> da = xr.DataArray(np.array([[0, 1], [2, 0]]), dims=["x", "y"])
        >>> da.tosparse()
        <xarray.DataArray (x: 2, y: 2)> Size: 48B
        <COO: shape=(2, 2), dtype=int64, nnz=2, fill_value=0>
        Dimensions without coordinates: x, y

    Args:
        da: The `DataArray` supplied by the method itself.

    Returns:
        A `DataArray` backed by a `sparse.COO` array.
    """
    sparse = _import_sparse()
    if isinstance(da.data, sparse.COO):
        return da
    return xr.apply_ufunc(sparse.COO, da)


@pf.register_xarray_dataarray_method
def todense(da: xr.DataArray) -> xr.DataArray:
    """Convert the data of a sparse `DataArray` to a NumPy array.

    Dimensions, coordinates, name and attributes are kept.
    A `DataArray` that does not hold a `sparse.COO` array is returned
    unchanged.

    Requires the [`sparse`](https://sparse.pydata.org) package.

    Examples:
        >>> import numpy as np
        >>> import xarray as xr
        >>> import janitor.xarray
        >>> da = xr.DataArray(np.array([[0, 1], [2, 0]]), dims=["x", "y"])
        >>> da.tosparse().todense()
        <xarray.DataArray (x: 2, y: 2)> Size: 32B
        array([[0, 1],
               [2, 0]])
        Dimensions without coordinates: x, y

    Args:
        da: The `DataArray` supplied by the method itself.

    Returns:
        A `DataArray` backed by a NumPy array.
    """
    sparse = _import_sparse()
    if isinstance(da.data, sparse.COO):
        return xr.apply_ufunc(sparse.COO.todense, da)
    return da


@pf.register_xarray_dataarray_method
def to_scipy_sparse(da: xr.DataArray):
    """Convert a two-dimensional `DataArray` to a SciPy sparse COO array.

    SciPy sparse arrays cannot back a `DataArray`, so the SciPy array is
    returned on its own, without dimensions or coordinates.
    Both dense and sparse `DataArray`s can be converted.

    Requires the [`sparse`](https://sparse.pydata.org) package.

    Examples:
        >>> import numpy as np
        >>> import xarray as xr
        >>> import janitor.xarray
        >>> da = xr.DataArray(np.array([[0, 1], [2, 0]]), dims=["x", "y"])
        >>> da.to_scipy_sparse().format
        'coo'

    Args:
        da: The `DataArray` supplied by the method itself.

    Raises:
        ValueError: If `da` is not two-dimensional.

    Returns:
        A SciPy sparse array in COO format.
    """
    return _to_scipy_sparse(da, "to_scipy_sparse")


@pf.register_xarray_dataarray_method
def tocsc(da: xr.DataArray):
    """Convert a two-dimensional `DataArray` to a SciPy sparse CSC array.

    SciPy sparse arrays cannot back a `DataArray`, so the SciPy array is
    returned on its own, without dimensions or coordinates.
    Both dense and sparse `DataArray`s can be converted.

    Requires the [`sparse`](https://sparse.pydata.org) package.

    Examples:
        >>> import numpy as np
        >>> import xarray as xr
        >>> import janitor.xarray
        >>> da = xr.DataArray(np.array([[0, 1], [2, 0]]), dims=["x", "y"])
        >>> da.tocsc().format
        'csc'

    Args:
        da: The `DataArray` supplied by the method itself.

    Raises:
        ValueError: If `da` is not two-dimensional.

    Returns:
        A SciPy sparse array in CSC format.
    """
    return _to_scipy_sparse(da, "tocsc")


@pf.register_xarray_dataarray_method
def tocsr(da: xr.DataArray):
    """Convert a two-dimensional `DataArray` to a SciPy sparse CSR array.

    SciPy sparse arrays cannot back a `DataArray`, so the SciPy array is
    returned on its own, without dimensions or coordinates.
    Both dense and sparse `DataArray`s can be converted.

    Requires the [`sparse`](https://sparse.pydata.org) package.

    Examples:
        >>> import numpy as np
        >>> import xarray as xr
        >>> import janitor.xarray
        >>> da = xr.DataArray(np.array([[0, 1], [2, 0]]), dims=["x", "y"])
        >>> da.tocsr().format
        'csr'

    Args:
        da: The `DataArray` supplied by the method itself.

    Raises:
        ValueError: If `da` is not two-dimensional.

    Returns:
        A SciPy sparse array in CSR format.
    """
    return _to_scipy_sparse(da, "tocsr")
