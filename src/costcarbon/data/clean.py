"""Cleaning: the raw M5 subset in, a gap-free daily calendar per series out.

Where it sits: between loading (`m5.py`) and validation (`validate.py`). In: the raw
subset rows, which can be missing days. Out: one row per series for every day of the
window, in the `SALES_SCHEMA` types, sorted by series and then day.

Why it exists: a forecasting model reads rows in order and assumes one row per day. Given
a gap, it would treat the day after the gap as the next day and learn a calendar that
never happened. M5.load inner-joins weekly sell prices, so a week with no price row for
an item in a store would lose all its days. The M5 release it ships happens to have a
price row for every week after each item's first sale, so today no day is lost (measured:
the join keeps all 47,649,940 rows). Nothing in the loader promises that, though. This
step makes "one row per day" a guarantee instead of a property of one data release, and
validation checks it.
"""

import pandas as pd

from costcarbon.data.validate import SALES_SCHEMA


def clean_sales(raw: pd.DataFrame) -> pd.DataFrame:
    sales = raw.astype(SALES_SCHEMA)
    # The window is the span the subset covers. The sampler keeps only series on sale by
    # the day it opens, so a day missing inside it is a gap, never a pre-launch day.
    days = pd.date_range(sales["ds"].min(), sales["ds"].max(), freq="D")
    static = sales.drop(columns=["ds", "y"]).drop_duplicates("unique_id")
    every_day = pd.MultiIndex.from_product([static["unique_id"], days], names=["unique_id", "ds"])

    # A missing day becomes a day with zero sales. That treats "not on the shelf" the
    # same as "nobody wanted it", so true demand on those days is unknown (censored), not
    # zero. We accept that for two reasons. M5's own zeros already mix the two cases: a
    # day an item sat out of stock is recorded as 0 too, and 59% of days in our sample
    # are zeros. And the alternative, imputing demand, would invent sales nobody
    # observed. The cost is a forecast that runs low for items that often sell out.
    y = sales.set_index(["unique_id", "ds"])["y"].reindex(every_day, fill_value=0.0)

    return (
        y.reset_index()
        .merge(static, on="unique_id")[list(SALES_SCHEMA)]
        .sort_values(["unique_id", "ds"], ignore_index=True)
    )
