"""Validation: the contract clean sales must meet before anything downstream reads them.

Where it sits: after cleaning, before clean sales are saved. In: a sales DataFrame.
Out: the rules it breaks, as {rule name: what is wrong}. An empty dict means it passed.

Why a registry of named rules: two callers need them. The pipeline runs every rule and
stops on any failure. The Dagster stage turns each rule into its own asset check, so its
UI shows which rule failed. Both read `RULES`, so there is one rulebook, not two copies
that drift apart.
"""

from collections.abc import Callable

import pandas as pd
from pandas.api.types import is_string_dtype

# Clean sales use Nixtla's long format, which statsforecast expects: one row per series
# per day, with the series id, the date and the value. The static columns ride along
# so later stages can group by item, store, category and state without a join.
# Ids are plain strings, not categoricals. A categorical carries its full label list,
# and two frames with different label lists merge into surprises. At 150 series the
# memory a categorical saves does not matter.
SALES_SCHEMA: dict[str, str] = {
    "unique_id": "str",
    "ds": "datetime64[ns]",
    # Sales are counts, but forecasting libraries take and return floats.
    "y": "float64",
    "item_id": "str",
    "store_id": "str",
    "cat_id": "str",
    "state_id": "str",
}

Rule = Callable[[pd.DataFrame], str | None]


class DataValidationError(Exception):
    """Clean sales broke at least one rule. `failures` maps rule name to message."""

    def __init__(self, failures: dict[str, str]) -> None:
        self.failures = failures
        super().__init__("; ".join(f"{name}: {message}" for name, message in failures.items()))


def _has_dtype(column: pd.Series, expected: str) -> bool:
    if expected == "str":
        # is_string_dtype also accepts a categorical of strings, which we rule out.
        return is_string_dtype(column) and not isinstance(column.dtype, pd.CategoricalDtype)
    return column.dtype == expected


def _name_series(ids: pd.Series) -> str:
    unique = ids.drop_duplicates().tolist()
    shown = ", ".join(map(str, unique[:3])) + (", ..." if len(unique) > 3 else "")
    return f"{len(unique)} series ({shown})"


def _expected_columns(df: pd.DataFrame) -> str | None:
    problems = [f"missing {col}" for col in SALES_SCHEMA if col not in df.columns]
    problems += [f"unexpected {col}" for col in df.columns if col not in SALES_SCHEMA]
    problems += [
        f"{col} is {df[col].dtype}, expected {expected}"
        for col, expected in SALES_SCHEMA.items()
        if col in df.columns and not _has_dtype(df[col], expected)
    ]
    return "; ".join(problems) or None


def _no_nulls(df: pd.DataFrame) -> str | None:
    nulls = df.isna().sum()
    nulls = nulls[nulls > 0]
    if nulls.empty:
        return None
    return "nulls in " + ", ".join(f"{col} ({count} rows)" for col, count in nulls.items())


def _no_negative_sales(df: pd.DataFrame) -> str | None:
    negative = df.loc[df["y"] < 0, "unique_id"]
    if negative.empty:
        return None
    return f"{len(negative)} rows with negative sales in {_name_series(negative)}"


def _no_duplicate_days(df: pd.DataFrame) -> str | None:
    repeated = df.duplicated(["unique_id", "ds"], keep=False)
    if not repeated.any():
        return None
    return f"the same day appears twice in {_name_series(df.loc[repeated, 'unique_id'])}"


def _no_missing_dates(df: pd.DataFrame) -> str | None:
    # A contiguous daily series has exactly one distinct date per day from its first
    # date to its last. Counting distinct dates keeps a duplicate from hiding a gap.
    span = df.groupby("unique_id")["ds"].agg(["min", "max", "nunique"])
    expected_days = (span["max"] - span["min"]).dt.days + 1
    gappy = span.index[span["nunique"] < expected_days]
    if gappy.empty:
        return None
    return f"missing days inside {_name_series(gappy.to_series())}"


def _common_end_date(df: pd.DataFrame) -> str | None:
    # The forecast covers the 28 days after the last observed day. If series ended on
    # different days, their forecasts would cover different calendar days and could not
    # be added up per store or fed to one optimization.
    ends = df.groupby("unique_id")["ds"].max()
    last = ends.max()
    early = ends.index[ends < last]
    if early.empty:
        return None
    return f"{_name_series(early.to_series())} end before {last.date()}"


RULES: dict[str, Rule] = {
    "expected_columns": _expected_columns,
    "no_nulls": _no_nulls,
    "no_negative_sales": _no_negative_sales,
    "no_duplicate_days": _no_duplicate_days,
    "no_missing_dates": _no_missing_dates,
    "common_end_date": _common_end_date,
}


def validate_sales(df: pd.DataFrame) -> dict[str, str]:
    # Every other rule reads these columns and assumes their types. With the schema
    # wrong, their answers mean nothing or they crash, so report the schema alone.
    if (problem := _expected_columns(df)) is not None:
        return {"expected_columns": problem}
    return {name: message for name, rule in RULES.items() if (message := rule(df)) is not None}
