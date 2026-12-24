# Functions

## Flag values outside a fixed range

For known lower and upper limits, use pandas'
[`Series.between`][between] and `DataFrame.assign` directly in a
method chain. A separate pyjanitor function is not needed.

For example, add a boolean flag for each of two numeric columns.
Here `True` means the value is outside the inclusive range 5 to 15.
Missing values are not flagged as out of range, even for nullable
pandas dtypes; use `flag_nulls` if you want to flag missing values
separately.

```python
import pandas as pd

df = pd.DataFrame(
    {
        "a": pd.array([4, 5, 15, 16, None], dtype="Int64"),
        "b": [5.0, 16.0, 10.0, 15.0, float("nan")],
    }
)
columns = ["a", "b"]

flagged = df.assign(
    **{
        f"{column}_out_of_range": df[column].notna()
        & ~df[column].between(5, 15, inclusive="both").fillna(False)
        for column in columns
    }
)

print(flagged[[f"{column}_out_of_range" for column in columns]])
```

```text
   a_out_of_range  b_out_of_range
0            True           False
1           False            True
2           False           False
3            True           False
4           False           False
```

To exclude one or both boundary values, choose the
`inclusive` argument (`"left"`, `"right"`, or `"neither"`).
To flag just one column, put only that column in `columns`.

[between]: https://pandas.pydata.org/docs/reference/api/pandas.Series.between.html

::: janitor.functions
    options:
      filters:
      - "!^_"
      members:
        - add_columns
        - alias
        - also
        - bin_numeric
        - case_when
        - change_index_dtype
        - change_type
        - clean_names
        - coalesce
        - collapse_levels
        - compare_df_cols
        - complete
        - concatenate_columns
        - conditional_join
        - convert_date
        - count_cumulative_unique
        - currency_column_to_numeric
        - deconcatenate_column
        - drop_constant_columns
        - drop_duplicate_columns
        - dropnotnull
        - encode_categorical
        - expand_column
        - expand_grid
        - explode_index
        - factorize_columns
        - fill
        - filter
        - find_header
        - find_replace
        - flag_nulls
        - flag_outliers
        - get_dupes
        - groupby_agg
        - groupby_topk
        - impute
        - jitter
        - join_apply
        - label_encode
        - limit_column_characters
        - min_max_scale
        - move
        - mutate
        - pivot
        - process_text
        - remove_columns
        - remove_empty
        - rename_columns
        - reorder_columns
        - rle_id
        - round_to_fraction
        - row_to_names
        - scale_mad
        - select
        - shuffle
        - sort_column_value_order
        - sort_naturally
        - summarise
        - take_first
        - then
        - to_datetime
        - toset
        - transform_columns
        - truncate_datetime
        - update_where
        - utils
