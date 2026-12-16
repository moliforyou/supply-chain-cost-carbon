"""Clean sales built in code, in the schema data prep writes, for the forecasting tests."""

import pandas as pd

from costcarbon.data.validate import SALES_SCHEMA

START = pd.Timestamp("2016-01-01")


def clean_sales(series: dict[tuple[str, str], list[float]]) -> pd.DataFrame:
    """Daily sales from START, keyed by (item_id, store_id), with the static columns on."""
    frames = [
        pd.DataFrame(
            {
                "unique_id": f"{item_id}_{store_id}",
                "ds": pd.date_range(START, periods=len(values), freq="D"),
                "y": values,
                "item_id": item_id,
                "store_id": store_id,
                "cat_id": item_id.split("_")[0],
                "state_id": store_id.split("_")[0],
            }
        )
        for (item_id, store_id), values in series.items()
    ]
    return pd.concat(frames, ignore_index=True).astype(SALES_SCHEMA)
