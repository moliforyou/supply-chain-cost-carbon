"""Loading: the M5 Walmart dataset in, a small seeded sample of store-item series out.

Where it sits: the first step of the pipeline. In: M5, downloaded and cached by Nixtla's
datasetsforecast under `settings.paths.raw`. Out: the raw rows of the sampled series for
the last `history_days` days, in Nixtla's long format (unique_id, ds, y) with item_id,
store_id, cat_id and state_id joined on. `clean.py` turns them into a gap-free calendar.

Why a subset: M5 has 30,490 store-item series. Later stages fit a model per series and
solve an optimization over the whole network, and all of it has to run on a laptop in
minutes. A seeded sample keeps the data small and every run identical, and it keeps the
shape of the real problem: all three categories, sold in every store.

Two things M5.load does shape what follows:
- It trims each series' leading zeros, so a series starts on its first sale. A product
  launched mid-history has a short series that opens with a launch ramp. 2,192 of the
  30,490 series start inside the default 730-day window. The sampler takes only products
  already on sale when the window opens.
- It inner-joins weekly sell prices. A week without a price row for an item in a store
  would lose its days and leave a gap inside a series. M5 has no such week today, but
  `clean.py` fills any gap rather than rely on that.
"""

import numpy as np
import pandas as pd
from datasetsforecast.m5 import M5

from costcarbon.config import Settings

STATIC_COLUMNS = ["unique_id", "item_id", "store_id", "cat_id", "state_id"]


def sample_series(
    Y_df: pd.DataFrame,
    S_df: pd.DataFrame,
    *,
    items_per_category: int,
    history_days: int,
    seed: int,
) -> pd.DataFrame:
    end = Y_df["ds"].max()
    start = end - pd.Timedelta(history_days - 1, unit="D")
    in_window = Y_df[Y_df["ds"] >= start]

    first_day = Y_df.groupby("unique_id", observed=True)["ds"].min().rename("first_day")
    window_sales = in_window.groupby("unique_id", observed=True)["y"].sum().rename("window_sales")
    series = S_df.join(first_day, on="unique_id").join(window_sales, on="unique_id")

    # An item qualifies only if it qualifies in every store. Each store series must be on
    # sale by the day the window opens (an established product, not a launch) and sell at
    # least once inside it (not dead stock). One series per item per store, so "every
    # store" means the count of qualifying series equals the number of stores.
    series["qualifies"] = (series["first_day"] <= start) & (series["window_sales"] > 0)
    stores_ok = series.groupby(["cat_id", "item_id"], observed=True)["qualifies"].sum()
    eligible = stores_ok[stores_ok == S_df["store_id"].nunique()].reset_index()

    # Stratify by category so every category is represented. Sorting the candidates
    # first makes the draw depend only on the seed, not on the order rows arrived in.
    rng = np.random.default_rng(seed)
    picked: list[str] = []
    for cat_id in sorted(S_df["cat_id"].unique()):
        candidates = sorted(eligible.loc[eligible["cat_id"] == cat_id, "item_id"])
        if len(candidates) < items_per_category:
            raise ValueError(
                f"{cat_id} has {len(candidates)} eligible items, but items_per_category is "
                f"{items_per_category}. Lower it, or shorten history_days."
            )
        picked += rng.choice(candidates, size=items_per_category, replace=False).tolist()

    # Each picked item is kept in all stores, so every store in the network built later
    # has demand in every category.
    static = S_df.loc[S_df["item_id"].isin(picked), STATIC_COLUMNS]
    rows = in_window.merge(static, on="unique_id")
    # Plain strings from here on. M5.load's categoricals still list all 30,490 series as
    # labels, and those would follow the subset into every file and merge.
    return rows.astype(dict.fromkeys(STATIC_COLUMNS, "str")).sort_values(
        ["unique_id", "ds"], ignore_index=True
    )


def load_raw_sales(settings: Settings) -> pd.DataFrame:
    # Y_df holds sales, S_df the static columns per series. X_df (prices and calendar
    # events per day) is not used by this pipeline.
    Y_df, _, S_df = M5.load(directory=str(settings.paths.raw))
    return sample_series(
        Y_df,
        S_df,
        items_per_category=settings.items_per_category,
        history_days=settings.history_days,
        seed=settings.seed,
    )
