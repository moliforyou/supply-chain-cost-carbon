import numpy as np
import pandas as pd
import pytest

from costcarbon.data.validate import RULES, validate_sales


def good_sales() -> pd.DataFrame:
    """Two series, four days each, in the clean schema."""
    days = pd.date_range("2016-01-01", periods=4, freq="D")
    frames = [
        pd.DataFrame(
            {
                "unique_id": f"FOODS_1_001_{store_id}",
                "ds": days,
                "y": [0.0, 1.0, 2.0, 3.0],
                "item_id": "FOODS_1_001",
                "store_id": store_id,
                "cat_id": "FOODS",
                "state_id": store_id.split("_")[0],
            }
        )
        for store_id in ("CA_1", "TX_1")
    ]
    return pd.concat(frames, ignore_index=True)


def drop_row(position: int):
    return lambda df: df.drop(index=position)


BROKEN = [
    ("expected_columns", lambda df: df.drop(columns="state_id")),
    ("expected_columns", lambda df: df.assign(extra=1)),
    ("expected_columns", lambda df: df.astype({"unique_id": "category"})),
    ("expected_columns", lambda df: df.astype({"y": "float32"})),
    ("expected_columns", lambda df: df.assign(ds=df["ds"].dt.strftime("%Y-%m-%d"))),
    ("no_nulls", lambda df: df.assign(y=df["y"].replace(2.0, np.nan))),
    ("no_negative_sales", lambda df: df.assign(y=df["y"].replace(3.0, -1.0))),
    ("no_duplicate_days", lambda df: pd.concat([df, df.iloc[[0]]], ignore_index=True)),
    ("no_missing_dates", drop_row(1)),  # a day inside the CA_1 series
    ("common_end_date", drop_row(7)),  # the last day of the TX_1 series
]


def test_clean_sales_pass_every_rule():
    assert validate_sales(good_sales()) == {}


@pytest.mark.parametrize(("rule", "breaks"), BROKEN, ids=[rule for rule, _ in BROKEN])
def test_each_rule_fails_on_data_that_breaks_it_and_only_that_rule_fails(rule, breaks):
    failures = validate_sales(breaks(good_sales()))
    assert set(failures) == {rule}
    assert failures[rule]


def test_every_rule_has_a_case_that_breaks_it():
    assert {rule for rule, _ in BROKEN} == set(RULES)
