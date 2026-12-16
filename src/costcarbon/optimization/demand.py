"""Demand for the plan: the item-level forecast in, units per store and category out.

Where it sits: the first thing step 3 does with step 2's output. In: the demand forecast
(one row per store-item series per day, with `y_hat`, `store_id` and `cat_id`). Out: one
row per store and category with the `units` the plan must deliver over the horizon.

Why per store and category, not per item: the network moves freight, and freight is
priced by weight. Items in one category share a weight per unit, so the plan has
nothing to decide per item. Summing first keeps the model at 30 demand rows, not 150.

Why scale up: the forecast covers a sample of 15 items out of the 3,049 M5 sells in each
store. A month of the sample is about 5,300 units across all ten stores, under 4 t,
a fraction of one truckload. At that volume no warehouse is worth its rent, and no
number in the plan would be believable. So each category is scaled to the whole M5
range: its forecast times (items M5 has in the category / items sampled in it). That is
a rough expansion. The sampler takes only established products that sell in every
store, so a sampled item likely sells more than the average M5 item, and the expanded
volume is likely on the high side. It is the right size for the network, not a
forecast of the full range.
"""

import pandas as pd

# Items per category in M5. Its 30,490 store-item series are 3,049 items, each sold in
# all ten stores.
M5_ITEMS_PER_CATEGORY: dict[str, int] = {"FOODS": 1437, "HOUSEHOLD": 1047, "HOBBIES": 565}


def store_demand(forecast: pd.DataFrame) -> pd.DataFrame:
    """Units per (store_id, cat_id) over the forecast horizon, expanded to all M5 items."""
    units = forecast.groupby(["store_id", "cat_id"], as_index=False)["y_hat"].sum()
    # Counted from the forecast itself, so the factor stays right if the sample size
    # in Settings changes.
    sampled = forecast.groupby("cat_id")["item_id"].nunique()
    expansion = pd.Series(M5_ITEMS_PER_CATEGORY) / sampled
    # Whole units: a plan ships whole units, and CBC reports each flow to 8 significant
    # digits only, so 159,148.644 units would come back as 159,148.64 and the plan
    # would miss demand by a fraction of a unit. With whole-unit demand every plan on
    # this network has come back in whole units, which 8 digits hold exactly.
    units["units"] = (units["y_hat"] * units["cat_id"].map(expansion)).round()
    return units[["store_id", "cat_id", "units"]]
