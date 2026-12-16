from costcarbon.data.clean import clean_sales
from costcarbon.data.validate import validate_sales
from fake_m5 import DAYS, everywhere, raw_subset


def series(clean, unique_id):
    return clean.loc[clean["unique_id"] == unique_id].set_index("ds")["y"]


def test_gap_days_become_zero_sales_and_the_result_passes_validation():
    rising = [float(day + 1) for day in range(len(DAYS))]
    sales = {("FOODS_1_001", "CA_1"): rising, ("FOODS_1_001", "TX_1"): rising}
    gap = [5, 6, 7]

    clean = clean_sales(raw_subset(sales, gaps={("FOODS_1_001", "CA_1"): gap}))

    ca = series(clean, "FOODS_1_001_CA_1")
    assert list(ca.index) == list(DAYS)
    assert ca.tolist() == [0.0 if day in gap else rising[day] for day in range(len(DAYS))]
    assert series(clean, "FOODS_1_001_TX_1").tolist() == rising
    assert clean[["unique_id", "ds"]].equals(
        clean[["unique_id", "ds"]].sort_values(["unique_id", "ds"], ignore_index=True)
    )
    assert validate_sales(clean) == {}


def test_a_series_cut_short_at_the_end_is_padded_to_the_common_last_day():
    clean = clean_sales(
        raw_subset(everywhere("FOODS_1_001"), gaps={("FOODS_1_001", "TX_1"): [18, 19]})
    )

    assert (clean.groupby("unique_id")["ds"].max() == DAYS[-1]).all()
    assert series(clean, "FOODS_1_001_TX_1").loc[DAYS[-2:]].tolist() == [0.0, 0.0]
    assert validate_sales(clean) == {}
