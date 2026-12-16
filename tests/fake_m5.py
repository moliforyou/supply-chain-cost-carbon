"""Tiny stand-ins for what datasetsforecast's M5.load returns, built in code.

They copy the shape that matters: categorical ids like FOODS_1_001_CA_1, float32 sales,
each series starting at its first sale (leading zeros trimmed), and days missing inside
a series where a week had no price row.
"""

import pandas as pd

DAYS = pd.date_range("2016-01-01", periods=20, freq="D")
STORES = ["CA_1", "TX_1", "WI_1"]
CATEGORIES = ["FOODS", "HOBBIES", "HOUSEHOLD"]
STEADY = [1.0] * len(DAYS)


def everywhere(item_id: str, sales: list[float] = STEADY) -> dict[tuple[str, str], list[float]]:
    return {(item_id, store_id): sales for store_id in STORES}


def m5_load(
    sales: dict[tuple[str, str], list[float]],
    gaps: dict[tuple[str, str], list[int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Y_df, S_df) for daily sales over DAYS, keyed by (item_id, store_id).

    `gaps` lists day positions per series to drop, as the price join would.
    """
    gaps = gaps or {}
    y_parts, s_rows = [], []
    for (item_id, store_id), values in sales.items():
        y = pd.Series(values, index=DAYS, dtype="float32")
        y = y[y.gt(0).cummax() & ~y.index.isin(DAYS[gaps.get((item_id, store_id), [])])]
        if y.empty:
            continue
        unique_id = f"{item_id}_{store_id}"
        y_parts.append(pd.DataFrame({"unique_id": unique_id, "ds": y.index, "y": y.values}))
        s_rows.append(
            {
                "unique_id": unique_id,
                "item_id": item_id,
                "dept_id": item_id.rsplit("_", 1)[0],
                "cat_id": item_id.split("_")[0],
                "store_id": store_id,
                "state_id": store_id.split("_")[0],
            }
        )
    Y_df = pd.concat(y_parts, ignore_index=True).astype({"unique_id": "category"})
    S_df = pd.DataFrame(s_rows).astype("category")
    return Y_df, S_df


def raw_subset(
    sales: dict[tuple[str, str], list[float]],
    gaps: dict[tuple[str, str], list[int]] | None = None,
) -> pd.DataFrame:
    """M5.load rows with the static columns joined on, before any cleaning."""
    Y_df, S_df = m5_load(sales, gaps)
    return Y_df.merge(S_df.drop(columns="dept_id"), on="unique_id")
