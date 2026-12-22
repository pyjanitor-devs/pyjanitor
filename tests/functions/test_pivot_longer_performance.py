"""Regression cases for the homogeneous NumPy .value fast paths (#1821)."""

import importlib

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from janitor import pivot_longer, pivot_longer_spec

pivot_module = importlib.import_module("janitor.functions.pivot")


@pytest.mark.parametrize("with_other", [False, True])
@pytest.mark.parametrize("arrangement", ["contiguous", "interleaved", "uneven"])
@pytest.mark.parametrize("sort_by_appearance", [False, True])
@pytest.mark.parametrize("dropna", [False, True])
@pytest.mark.parametrize("ignore_index", [False, True])
@pytest.mark.parametrize(
    "dtype", ["float64", "float32", "int64", "uint64", "bool", "object", "Int64"]
)
def test_fast_value_groups_equal_previous(
    monkeypatch,
    with_other,
    arrangement,
    sort_by_appearance,
    dropna,
    ignore_index,
    dtype,
):
    """Fast positional extraction must preserve the old output exactly."""
    groups = ["a", "a", "b", "b", "c", "c"]
    parts = [0, 1, 0, 1, 0, 1]
    if arrangement == "interleaved":
        order = [0, 2, 4, 1, 3, 5]
    elif arrangement == "uneven":
        order = [0, 1, 2, 3, 4]
    else:
        order = list(range(6))
    names = [f"col_{j}" for j in order]
    values = {}
    for j, name in zip(order, names):
        data = [j + 1, j + 2, None if j % 3 == 0 else j + 3]
        if dtype in {"int64", "uint64", "bool"}:
            data[-1] = j + 3
        if dtype == "bool":
            data = [bool(value % 2) for value in data]
        if dtype == "object":
            values[name] = pd.Series(data, dtype="object")
        elif dtype == "Int64":
            values[name] = pd.array(data, dtype="Int64")
        else:
            values[name] = pd.Series(data, dtype=dtype)
    frame = pd.DataFrame(values)
    spec = pd.DataFrame({".name": names, ".value": [groups[j] for j in order]})
    if with_other:
        spec["part"] = [parts[j] for j in order]
    base = frame.copy(deep=True)
    options = {
        "sort_by_appearance": sort_by_appearance,
        "dropna": dropna,
        "ignore_index": ignore_index,
    }
    expected_factory = pivot_module._fast_numpy_value_matrix
    with monkeypatch.context() as patched:
        patched.setattr(pivot_module, "_fast_numpy_value_matrix", lambda df: None)
        expected = pivot_longer_spec(frame.copy(deep=True), spec.copy(), **options)
    assert pivot_module._fast_numpy_value_matrix is expected_factory
    fast_path_calls = []
    eligible_matrices = []
    real_fast_ravel = pivot_module._fast_ravel_group

    def record_fast_matrix(dataframe):
        matrix = expected_factory(dataframe)
        eligible_matrices.append(matrix is not None)
        return matrix

    def record_fast_ravel(*args, **kwargs):
        fast_path_calls.append(1)
        return real_fast_ravel(*args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(pivot_module, "_fast_numpy_value_matrix", record_fast_matrix)
        patched.setattr(pivot_module, "_fast_ravel_group", record_fast_ravel)
        actual = pivot_longer_spec(frame, spec.copy(), **options)

    assert bool(fast_path_calls) == any(eligible_matrices)
    if dtype == "Int64":
        assert not fast_path_calls, "Extension dtypes must use the legacy path."
    assert_frame_equal(actual, expected)
    # Mutate the *actual returned frame*: copy(deep=False) would activate
    # pandas Copy-on-Write and could hide a raw-buffer aliasing regression.
    writes_checked = 0
    for col in actual.columns:
        if col in (".name", ".value", "part") or actual.empty:
            continue
        column_index = actual.columns.get_loc(col)
        returned = pivot_longer_spec(frame, spec.copy(), **options)
        # Assign a value compatible with each dtype. Incompatible assignments
        # are skipped, but the float/int/bool paths must remain exercised.
        old_value = returned.iloc[0, column_index]
        value = (not bool(old_value)) if dtype == "bool" else 999
        try:
            returned.iloc[0, column_index] = value
        except (TypeError, ValueError):
            continue
        assert_frame_equal(frame, base)
        writes_checked += 1
    assert writes_checked > 0, "No output mutation was verified."


@pytest.mark.parametrize("with_other", [False, True])
@pytest.mark.parametrize("sort_by_appearance", [False, True])
def test_homogeneous_buffer_does_not_alias_source(with_other, sort_by_appearance):
    """Mutation of fast-path float results must not change source values."""
    cols = ["a_1", "a_2", "b_1", "b_2"]
    frame = pd.DataFrame(np.arange(16, dtype="float64").reshape((4, 4)), columns=cols)
    spec = pd.DataFrame({".name": cols, ".value": ["a", "a", "b", "b"]})
    if with_other:
        spec["part"] = [1, 2, 1, 2]
    before = frame.copy(deep=True)
    result = pivot_longer_spec(frame, spec, sort_by_appearance=sort_by_appearance)
    for col in ["a", "b"]:
        result.loc[result.index[0], col] = -500.0
    assert_frame_equal(frame, before)


@pytest.mark.parametrize("sort_by_appearance", [False, True])
def test_names_transform_preserves_output_and_input(monkeypatch, sort_by_appearance):
    """The public API names_transform path must match the pre-fast-path result."""
    names = [f"v{group}_{part}" for group in range(3) for part in range(2)]
    source = pd.DataFrame(np.arange(24, dtype="float64").reshape(4, 6), columns=names)
    original = source.copy(deep=True)
    options = {
        "names_to": (".value", "part"),
        "names_pattern": r"(v[0-9]+)_([0-9]+)",
        "names_transform": {"part": "int64"},
        "sort_by_appearance": sort_by_appearance,
    }
    with monkeypatch.context() as patch:
        patch.setattr(pivot_module, "_fast_numpy_value_matrix", lambda df: None)
        expected = pivot_longer(source.copy(deep=True), **options)
    result = pivot_longer(source, **options)
    assert_frame_equal(result, expected)
    assert result["part"].dtype == np.dtype("int64")
    result.loc[result.index[0], "v0"] = -500.0
    assert_frame_equal(source, original)


@pytest.mark.parametrize("with_other", [False, True])
@pytest.mark.parametrize("sort_by_appearance", [False, True])
def test_mixed_numpy_dtypes_use_legacy_path(
    monkeypatch, with_other, sort_by_appearance
):
    """Different NumPy dtypes must never enter the homogeneous fast path."""
    source = pd.DataFrame(
        {
            "a_1": pd.Series([1, 2, 3], dtype="int64"),
            "a_2": pd.Series([1.5, 2.5, 3.5], dtype="float64"),
            "b_1": pd.Series([4, 5, 6], dtype="int64"),
            "b_2": pd.Series([4.5, 5.5, 6.5], dtype="float64"),
        }
    )
    spec = pd.DataFrame({".name": list(source), ".value": ["a", "a", "b", "b"]})
    if with_other:
        spec["part"] = [1, 2, 1, 2]
    original = source.copy(deep=True)

    def refuse_fast_group(*args, **kwargs):
        raise AssertionError("Mixed NumPy dtypes entered the homogeneous fast path")

    with monkeypatch.context() as patched:
        patched.setattr(pivot_module, "_fast_ravel_group", refuse_fast_group)
        result = pivot_longer_spec(source, spec, sort_by_appearance=sort_by_appearance)
    assert result.shape[0] > 0
    result.iloc[0, result.columns.get_loc("a")] = -999
    assert_frame_equal(source, original)


@pytest.mark.parametrize(
    ("kind", "scalars"),
    [
        ("strings", ["alpha", "beta", "gamma"]),
        ("pandas_na", ["alpha", pd.NA, "gamma"]),
        (
            "datetime_nat",
            [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.NaT],
        ),
        ("mixed", [pd.NA, "value", 5.5]),
        ("boolean_none", [True, False, None]),
        ("bytes_none", [b"aa", b"bb", None]),
    ],
)
@pytest.mark.parametrize("with_other", [False, True])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dropna", [False, True])
def test_object_value_groups_preserve_heterogeneous_scalars(
    monkeypatch, kind, scalars, with_other, interleaved, dropna
):
    """Object fast path must preserve NA/NaT, Python scalars and source buffers."""
    groups = ["a", "a", "b", "b", "c", "c"]
    order = [0, 2, 4, 1, 3, 5] if interleaved else list(range(6))
    names = [f"col_{idx}" for idx in order]
    source = pd.DataFrame(
        {
            name: pd.Series(
                [scalars[(idx + row) % len(scalars)] for row in range(3)],
                dtype="object",
            )
            for idx, name in zip(order, names)
        }
    )
    original = source.copy(deep=True)
    spec = pd.DataFrame({".name": names, ".value": [groups[idx] for idx in order]})
    if with_other:
        spec["part"] = [idx % 2 for idx in order]

    options = {"dropna": dropna}
    with monkeypatch.context() as patched:
        patched.setattr(pivot_module, "_fast_numpy_value_matrix", lambda df: None)
        expected = pivot_longer_spec(source.copy(deep=True), spec.copy(), **options)

    actual = pivot_longer_spec(source, spec.copy(), **options)
    assert_frame_equal(actual, expected)
    # Copy-on-Write does not detect raw NumPy buffer aliases; exercise a
    # write to the returned value buffer and verify the source is unchanged.
    replacement = (
        pd.Timestamp("2030-01-01") if kind == "datetime_nat" else "__output_only__"
    )
    actual.iloc[0, actual.columns.get_loc("a")] = replacement
    assert_frame_equal(source, original)


@pytest.mark.parametrize(
    ("dtype", "values", "replacement"),
    [
        (
            "datetime64[ns]",
            [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.NaT],
            pd.Timestamp("2030-01-01"),
        ),
        (
            "timedelta64[ns]",
            [pd.Timedelta(days=1), pd.Timedelta(days=2), pd.NaT],
            pd.Timedelta(days=30),
        ),
        ("complex128", [1 + 2j, 3 - 4j, np.nan], 99 + 2j),
        ("float16", [1.5, 2.5, np.nan], 99.0),
    ],
)
@pytest.mark.parametrize("with_other", [False, True])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dropna", [False, True])
def test_numpy_temporal_complex_padding_matches_legacy(
    monkeypatch, dtype, values, replacement, with_other, interleaved, dropna
):
    """Temporal extension fallback and NumPy dtypes retain padding and isolation."""
    groups = ["a", "a", "b", "b", "c"]
    order = [0, 2, 4, 1, 3] if interleaved else list(range(5))
    names = [f"col_{idx}" for idx in order]
    source = pd.DataFrame(
        {
            name: pd.Series(
                [values[(idx + row) % len(values)] for row in range(3)],
                dtype=dtype,
            )
            for idx, name in zip(order, names)
        }
    )
    original = source.copy(deep=True)
    spec = pd.DataFrame({".name": names, ".value": [groups[idx] for idx in order]})
    if with_other:
        spec["part"] = [idx % 2 for idx in order]
    options = {"dropna": dropna}

    with monkeypatch.context() as patched:
        patched.setattr(pivot_module, "_fast_numpy_value_matrix", lambda df: None)
        expected = pivot_longer_spec(source.copy(deep=True), spec.copy(), **options)

    actual = pivot_longer_spec(source, spec.copy(), **options)
    assert_frame_equal(actual, expected)
    actual.iloc[0, actual.columns.get_loc("a")] = replacement
    assert_frame_equal(source, original)


@pytest.mark.parametrize("with_other", [False, True])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("uneven", [False, True])
@pytest.mark.parametrize("sort_by_appearance", [False, True])
def test_fragmented_numpy_value_groups_match_legacy_without_aliasing(
    monkeypatch, with_other, interleaved, uneven, sort_by_appearance
):
    """Multi-block source must not incur unnecessary second copies or alias input."""
    groups = ["a", "a", "b", "b", "c"]
    order = [0, 2, 4, 1, 3] if interleaved else list(range(5))
    if not uneven:
        order = [index for index in order if index != 4]
    source = pd.DataFrame(index=range(4))
    for index in order:
        # Assign separately: this creates one pandas block per source column.
        source[f"signal_{index}"] = np.arange(4, dtype=float) + index
    assert source._mgr.nblocks > 1
    source_before = source.copy(deep=True)
    matrix = pivot_module._fast_numpy_value_matrix(source)
    assert matrix is not None
    assert not pivot_module._values_alias_input(matrix, source)
    spec = pd.DataFrame(
        {
            ".name": list(source.columns),
            ".value": [groups[index] for index in order],
        }
    )
    if with_other:
        spec["part"] = [index % 2 for index in order]
    options = {"sort_by_appearance": sort_by_appearance}
    with monkeypatch.context() as patched:
        patched.setattr(pivot_module, "_fast_numpy_value_matrix", lambda _: None)
        expected = pivot_longer_spec(source.copy(deep=True), spec.copy(), **options)
    actual = pivot_longer_spec(source, spec.copy(), **options)
    assert_frame_equal(actual, expected)
    for column in ("a", "b"):
        actual.loc[actual.index[0], column] = -999.0
    assert_frame_equal(source, source_before)


def test_single_block_value_matrix_guard_detects_source_alias():
    """Pandas single-block views must still trigger defensive source copying."""
    frame = pd.DataFrame(
        np.arange(16, dtype="float64").reshape(4, 4),
        columns=["a_1", "a_2", "b_1", "b_2"],
    )
    assert frame._mgr.nblocks == 1
    matrix = pivot_module._fast_numpy_value_matrix(frame)
    assert matrix is not None
    assert pivot_module._values_alias_input(matrix, frame)
    assert not pivot_module._values_alias_input(None, frame)


requires_pyarrow = pytest.mark.skipif(
    importlib.util.find_spec("pyarrow") is None, reason="pyarrow is not installed"
)


def _raw_buffers(obj) -> list[np.ndarray]:
    """Extract underlying NumPy buffers from an array or ExtensionArray."""
    bufs = []
    if isinstance(obj, np.ndarray):
        bufs.append(obj)
    for attr in ("_ndarray", "_data", "_codes"):
        raw = getattr(obj, attr, None)
        if isinstance(raw, np.ndarray):
            bufs.append(raw)
    return bufs


def _assert_no_shared_buffers(source: pd.DataFrame, result: pd.DataFrame) -> None:
    """Verify no column in result shares raw backing memory with source."""
    source_bufs = [
        buf for blk in source._mgr.blocks for buf in _raw_buffers(blk.values)
    ]
    for col in result.columns:
        for out_buf in _raw_buffers(result[col]._values):
            for src_buf in source_bufs:
                if out_buf.size and src_buf.size:
                    assert not np.may_share_memory(out_buf, src_buf), (
                        f"Output column {col!r} aliases source memory."
                    )


@pytest.mark.parametrize(
    "kind",
    [
        "Int64",
        "Float32",
        "boolean",
        "str",
        "category",
        "datetime64[ns]",
        "datetime64[ns, UTC]",
        "timedelta64[ns]",
        "period[M]",
        pytest.param("int64[pyarrow]", marks=requires_pyarrow),
        pytest.param("string[pyarrow]", marks=requires_pyarrow),
    ],
)
@pytest.mark.parametrize("with_other", [False, True])
@pytest.mark.parametrize(
    "arrangement", ["contiguous", "interleaved", "uneven", "single_rep"]
)
@pytest.mark.parametrize("sort_by_appearance", [False, True])
def test_block_gather_extension_and_temporal_dtypes(
    kind, with_other, arrangement, sort_by_appearance
):
    """Block-aware positional gather preserves values, dtypes, and isolation (#1825).

    Each arrangement lays out the `.value` groups `a` and `b` differently:

    - contiguous: `a, a, b, b`, so each group is a slice of its block.
    - interleaved: `a, b, a, b`, so each group needs a positional gather. With
      `part`, the slots are also out of order.
    - uneven: `a, a, b`, so `b` has a missing slot that is padded with NaN.
    - single_rep: `a, b`, one column per group, so no concatenation is needed.
    """
    if arrangement == "contiguous":
        groups, parts = ["a", "a", "b", "b"], [0, 1, 0, 1]
    elif arrangement == "interleaved":
        groups, parts = ["a", "b", "a", "b"], [1, 0, 0, 1]
    elif arrangement == "uneven":
        groups, parts = ["a", "a", "b"], [0, 1, 1]
    else:
        groups, parts = ["a", "b"], [0, 0]

    names = [f"c_{i}" for i in range(len(groups))]
    data = {}
    for i, name in enumerate(names):
        if kind == "Int64":
            data[name] = pd.array([i + 1, pd.NA, i + 3], dtype="Int64")
        elif kind == "int64[pyarrow]":
            data[name] = pd.array([i + 1, None, i + 3], dtype="int64[pyarrow]")
        elif kind == "string[pyarrow]":
            data[name] = pd.array([f"x{i}", None, f"z{i}"], dtype="string[pyarrow]")
        elif kind == "Float32":
            data[name] = pd.array([i + 0.5, pd.NA, i + 2.5], dtype="Float32")
        elif kind == "boolean":
            data[name] = pd.array([bool(i % 2), pd.NA, True], dtype="boolean")
        elif kind == "str":
            data[name] = pd.Series([f"x{i}", None, f"z{i}"], dtype="str")
        elif kind == "category":
            data[name] = pd.Categorical(["p", "q", None], categories=["p", "q"])
        elif kind == "datetime64[ns]":
            base = pd.date_range("2024-01-01", periods=3, unit="ns")
            data[name] = pd.Series(base + pd.Timedelta(days=i))
        elif kind == "datetime64[ns, UTC]":
            base = pd.date_range("2024-01-01", periods=3, tz="UTC")
            data[name] = pd.Series(base + pd.Timedelta(days=i))
        elif kind == "timedelta64[ns]":
            base = pd.timedelta_range("1D", periods=3, unit="ns")
            data[name] = pd.Series(base + pd.Timedelta(hours=i))
        else:
            data[name] = pd.Series(pd.period_range("2024-01", periods=3, freq="M") + i)

    frame = pd.DataFrame(data)
    original = frame.copy(deep=True)
    spec = pd.DataFrame({".name": names, ".value": groups})
    if with_other:
        spec["part"] = parts

    result = pivot_longer_spec(frame, spec, sort_by_appearance=sort_by_appearance)
    assert_frame_equal(frame, original)
    _assert_no_shared_buffers(frame, result)

    # Verify expected length and exact row ordering against column-wise reference.
    reps = len(set(parts)) if with_other else max(groups.count("a"), groups.count("b"))
    assert len(result) == len(frame) * reps
    if arrangement == "contiguous" and not sort_by_appearance:
        pd.testing.assert_series_equal(
            result["a"].iloc[:3].reset_index(drop=True),
            original["c_0"],
            check_names=False,
        )
        pd.testing.assert_series_equal(
            result["a"].iloc[3:].reset_index(drop=True),
            original["c_1"],
            check_names=False,
        )
    elif arrangement == "contiguous" and sort_by_appearance:
        pd.testing.assert_series_equal(
            result["a"].iloc[::2].reset_index(drop=True),
            original["c_0"],
            check_names=False,
        )
        pd.testing.assert_series_equal(
            result["a"].iloc[1::2].reset_index(drop=True),
            original["c_1"],
            check_names=False,
        )


@pytest.mark.parametrize("with_other", [False, True])
@pytest.mark.parametrize("sort_by_appearance", [False, True])
def test_block_gather_mixed_dtypes_and_empty_complex(with_other, sort_by_appearance):
    """Mixed NumPy/extension frames and empty complex+float uneven frames match."""
    frame = pd.DataFrame(
        {
            "a_0": pd.Series([1.5, 2.5, 3.5], dtype="float64"),
            "a_1": pd.Series([10, 20, 30], dtype="int64"),
            "b_0": pd.Series([1.0, 2.0, 3.0], dtype="float64"),
            "b_1": pd.array([4, pd.NA, 6], dtype="Int64"),
            "c_0": pd.Series([True, False, True], dtype="bool"),
            "c_1": pd.Series([7, 8, 9], dtype="int64"),
        }
    )
    original = frame.copy(deep=True)
    names = list(frame.columns)
    spec = pd.DataFrame({".name": names, ".value": ["a", "a", "b", "b", "c", "c"]})
    if with_other:
        spec["part"] = [0, 1, 0, 1, 0, 1]

    result = pivot_longer_spec(frame, spec, sort_by_appearance=sort_by_appearance)
    assert result["a"].dtype == np.dtype("float64")
    assert result["b"].dtype == pd.Float64Dtype()
    assert result["c"].dtype == np.dtype("object")
    assert_frame_equal(frame, original)
    _assert_no_shared_buffers(frame, result)

    # Empty (0-row) uneven complex64 + float32 frame with missing .value + other slot.
    empty = pd.DataFrame(
        {
            "a_0": pd.Series([], dtype="complex64"),
            "a_1": pd.Series([], dtype="float32"),
            "b_0": pd.Series([], dtype="complex64"),
        }
    )
    empty_spec = pd.DataFrame(
        {".name": ["a_0", "a_1", "b_0"], ".value": ["a", "a", "b"], "part": [0, 1, 0]}
    )
    empty_out = pivot_longer_spec(
        empty, empty_spec, sort_by_appearance=sort_by_appearance
    )
    assert empty_out["a"].dtype == np.dtype("complex64")
    assert empty_out["b"].dtype == np.dtype("complex128")


def test_identity_column_selection_preserves_caller_columns():
    """Skipping redundant iloc copy must never mutate caller DataFrame.columns."""
    plain = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    plain_cols = plain.columns.copy()
    _ = pivot_longer(plain, names_to="var")
    pd.testing.assert_index_equal(plain.columns, plain_cols)

    mi_cols = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])
    multi = pd.DataFrame([[1, 2], [3, 4]], columns=mi_cols)
    multi_cols = multi.columns.copy()
    _ = pivot_longer(multi, names_to=("letter", "num"))
    pd.testing.assert_index_equal(multi.columns, multi_cols)
    _ = pivot_longer(multi, names_to=("v",))
    pd.testing.assert_index_equal(multi.columns, multi_cols)


@pytest.mark.parametrize(
    "columns_kind, kwargs",
    [
        ("flat", {"names_to": ".value", "names_pattern": "(.)_"}),
        ("flat", {"names_to": (".value", "num"), "names_sep": "_"}),
        ("named", {"names_to": ".value", "names_pattern": "(.)_"}),
        ("named", {"names_to": (".value", "num"), "names_sep": "_"}),
        ("named_multiindex", {"names_to": (".value", "num")}),
        ("unnamed_multiindex", {"names_to": (".value", "num")}),
    ],
)
@pytest.mark.parametrize("sort_by_appearance", [False, True])
def test_pivot_longer_identity_columns_leave_input_unchanged(
    columns_kind, kwargs, sort_by_appearance
):
    """Pivoting every column in order must not rename or alias the input.

    With identity columns `pivot_longer` skips its `df.iloc` copy, so the
    block gather reads the caller's frame directly, and an unnamed MultiIndex
    is renamed from `names_to` only on a shallow copy.
    """
    labels = ["a_1", "a_2", "b_1", "b_2"]
    frame = pd.DataFrame(
        {
            "a_1": pd.array([1, None, 3], dtype="Int64"),
            "a_2": pd.Series([1.5, 2.5, 3.5]),
            "b_1": pd.Series(pd.date_range("2024-01-01", periods=3)),
            "b_2": pd.Series(pd.date_range("2024-02-01", periods=3)),
        }
    )
    if columns_kind == "named":
        frame.columns = pd.Index(labels, name="label")
    elif columns_kind.endswith("multiindex"):
        frame.columns = pd.MultiIndex.from_tuples(
            [tuple(label.split("_")) for label in labels],
            names=["value", "num"] if columns_kind == "named_multiindex" else None,
        )
    original = frame.copy(deep=True)
    original_columns = frame.columns.copy()

    result = pivot_longer(frame, sort_by_appearance=sort_by_appearance, **kwargs)

    pd.testing.assert_index_equal(frame.columns, original_columns)
    assert list(frame.columns.names) == list(original_columns.names)
    assert_frame_equal(frame, original)
    _assert_no_shared_buffers(frame, result)


@pytest.mark.parametrize("with_other", [False, True])
def test_block_gather_handles_nan_group_labels(with_other):
    """Grouping via integer codes handles NaN labels in .value and others."""
    frame = pd.DataFrame(
        {
            "c0": pd.array([1, 2], dtype="Int64"),
            "c1": pd.Series([3.0, 4.0], dtype="float64"),
            "c2": pd.array([5, 6], dtype="Int64"),
        }
    )
    spec = pd.DataFrame({".name": ["c0", "c1", "c2"], ".value": ["a", np.nan, "a"]})
    if with_other:
        spec["part"] = [0, np.nan, 1]
    result = pivot_longer_spec(frame, spec)
    assert "a" in result.columns
    assert any(pd.isna(col) for col in result.columns)
    assert len(result) == (6 if with_other else 4)
