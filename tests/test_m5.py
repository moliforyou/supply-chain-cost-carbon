import pandas as pd
import pytest

from costcarbon.data.m5 import sample_series
from fake_m5 import CATEGORIES, DAYS, STEADY, STORES, everywhere, m5_load

HISTORY = 10
WINDOW = DAYS[-HISTORY:]
BEFORE_WINDOW = len(DAYS) - HISTORY


def items(cat_id: str, count: int) -> dict[tuple[str, str], list[float]]:
    sales = {}
    for n in range(1, count + 1):
        sales |= everywhere(f"{cat_id}_1_{n:03d}")
    return sales


def catalog(per_category: int) -> dict[tuple[str, str], list[float]]:
    sales = {}
    for cat_id in CATEGORIES:
        sales |= items(cat_id, per_category)
    return sales


def sample(sales, *, k: int, seed: int = 0, gaps=None) -> pd.DataFrame:
    Y_df, S_df = m5_load(sales, gaps)
    return sample_series(Y_df, S_df, items_per_category=k, history_days=HISTORY, seed=seed)


def two_good_foods() -> dict[tuple[str, str], list[float]]:
    """FOODS has two eligible items, the other categories three, so a draw of three
    can only fail because of FOODS."""
    return items("FOODS", 2) | items("HOBBIES", 3) | items("HOUSEHOLD", 3)


def foods_items(result: pd.DataFrame) -> set[str]:
    return set(result.loc[result["cat_id"] == "FOODS", "item_id"])


def test_same_seed_draws_the_same_sample_whatever_the_row_order():
    sales = catalog(per_category=4)
    first = sample(sales, k=2, seed=7)
    pd.testing.assert_frame_equal(first, sample(sales, k=2, seed=7))
    reordered = dict(reversed(list(sales.items())))
    pd.testing.assert_frame_equal(first, sample(reordered, k=2, seed=7))


def test_draws_items_per_category_and_keeps_each_item_in_every_store():
    result = sample(catalog(per_category=4), k=2)

    assert result.groupby("cat_id")["item_id"].nunique().to_dict() == dict.fromkeys(CATEGORIES, 2)
    assert (result.groupby("item_id")["store_id"].nunique() == len(STORES)).all()
    assert result["unique_id"].nunique() == 2 * len(CATEGORIES) * len(STORES)


def test_returns_raw_rows_for_the_last_history_days_only():
    sales = catalog(per_category=1)
    gaps = {("FOODS_1_001", "CA_1"): [len(DAYS) - 3]}
    result = sample(sales, k=1, gaps=gaps)

    days = result.groupby("unique_id")["ds"].agg(list)
    gappy = "FOODS_1_001_CA_1"
    assert days.drop(gappy).map(lambda d: d == list(WINDOW)).all()
    # The sampler does not clean: the price-join gap is still there for clean.py to fill.
    assert days[gappy] == [d for d in WINDOW if d != DAYS[-3]]


def test_an_item_first_sold_on_the_day_the_window_opens_is_eligible():
    first_sale_at_open = [0.0] * BEFORE_WINDOW + [1.0] * HISTORY
    sales = two_good_foods() | everywhere("FOODS_2_001", first_sale_at_open)

    assert foods_items(sample(sales, k=3)) == {"FOODS_1_001", "FOODS_1_002", "FOODS_2_001"}


LAUNCHED_IN_WINDOW = [0.0] * (BEFORE_WINDOW + 2) + [1.0] * (HISTORY - 2)
NO_SALES_IN_WINDOW = [1.0] * BEFORE_WINDOW + [0.0] * HISTORY


@pytest.mark.parametrize(
    "bad_item",
    [
        pytest.param(
            everywhere("FOODS_2_001") | {("FOODS_2_001", "TX_1"): LAUNCHED_IN_WINDOW},
            id="launched-inside-the-window-in-one-store",
        ),
        pytest.param(
            {("FOODS_2_001", store_id): STEADY for store_id in STORES[:-1]},
            id="missing-from-one-store",
        ),
        pytest.param(
            everywhere("FOODS_2_001") | {("FOODS_2_001", "WI_1"): NO_SALES_IN_WINDOW},
            id="no-sales-in-the-window-in-one-store",
        ),
    ],
)
def test_an_ineligible_item_is_never_drawn(bad_item):
    sales = two_good_foods() | bad_item

    assert foods_items(sample(sales, k=2)) == {"FOODS_1_001", "FOODS_1_002"}
    # Only FOODS is short of three, and only if the bad item is left out.
    with pytest.raises(ValueError):
        sample(sales, k=3)


def test_errors_when_a_category_has_too_few_eligible_items():
    sales = items("FOODS", 3) | items("HOBBIES", 3) | items("HOUSEHOLD", 1)
    with pytest.raises(ValueError):
        sample(sales, k=2)
