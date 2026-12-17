import math

import pytest

from costcarbon.emissions.coefficients import emission_coefficients
from costcarbon.tradeoff.chart import tradeoff_chart
from costcarbon.tradeoff.sweep import tradeoff_table
from fake_factors import FakeFactors
from fake_network import demand, network

# Per unit (one tonne) in fake_network and FakeFactors: truck costs 0.1 USD a km and
# emits 0.1 kg a km. Rail costs 30 USD + 0.04 USD a km and emits 0.02 kg a km.
#
# Two factories, each able to make 10 units, so the 20 units of demand need both. Per
# unit, F_NEAR's 300 km lane costs 30 USD and emits 30 kg by truck, 42 USD and 6 kg by
# rail: rail saves 24 kg for 12 USD, worth it past 0.5 USD a kg (500 USD a tonne).
# F_FAR's 400 km lane costs 40 USD and 40 kg by truck, 46 USD and 8 kg by rail: 32 kg
# for 6 USD, worth it past 0.1875 USD a kg (187.5 USD a tonne). The outbound lane is
# 0 km. Every unit costs 2 USD at the factory and emits 1.25 kg making it, whatever the
# plan.
NETWORK = network(
    factories={"F_NEAR": 10, "F_FAR": 10},
    dcs={"DC": (100, 0)},
    inbound={
        ("F_NEAR", "DC", "truck"): 300,
        ("F_NEAR", "DC", "rail"): 300,
        ("F_FAR", "DC", "truck"): 400,
        ("F_FAR", "DC", "rail"): 400,
    },
    outbound={("DC", "S"): 0},
    price=2.0,
)
DEMAND = demand({("S", "FOODS"): 20})


def sweep(prices):
    coefficients = emission_coefficients(NETWORK, FakeFactors())
    # A zero gap: these tests need proven optima, not plans within 0.01% of them.
    return tradeoff_table(NETWORK, DEMAND, coefficients, prices, time_limit_seconds=10, mip_gap=0.0)


def test_each_price_gets_its_plan_and_its_saving_against_the_no_price_plan():
    table = sweep([0, 100, 300, 600])

    # 0 and 100: both by truck. 300: F_FAR switches to rail. 600: both by rail.
    assert table["carbon_price_usd_per_t"].tolist() == [0, 100, 300, 600]
    assert table["rail_share_of_inbound_units"].tolist() == pytest.approx([0, 0, 0.5, 1])
    # Cash: 20 x 2 for the goods, then 10 x 30 + 10 x 40 = 700 by truck, 760 with
    # F_FAR by rail, 880 with both.
    assert table["cash_usd"].tolist() == pytest.approx([740, 740, 800, 920])
    # Freight: 700 kg, 700, 300 + 80 = 380, 60 + 80 = 140. Goods: 20 x 1.25 = 25 kg.
    assert table["transport_t_co2e"].tolist() == pytest.approx([0.7, 0.7, 0.38, 0.14])
    assert table["purchased_goods_t_co2e"].tolist() == pytest.approx([0.025] * 4)
    assert table["total_t_co2e"].tolist() == pytest.approx([0.725, 0.725, 0.405, 0.165])
    # The carbon charge is the price on the plan's own tonnes: 300 x 0.405.
    assert table["carbon_usd"][2] == pytest.approx(121.5)
    assert table["extra_cash_usd"].tolist() == pytest.approx([0, 0, 60, 180])
    assert table["t_co2e_avoided"].tolist() == pytest.approx([0, 0, 0.32, 0.56])
    # 60 / 0.32 = 187.5 and 180 / 0.56 = 321.4 USD a tonne: below the price each time.
    per_tonne = table["usd_per_t_avoided"].tolist()
    assert math.isnan(per_tonne[0]) and math.isnan(per_tonne[1])
    assert per_tonne[2:] == pytest.approx([187.5, 180 / 0.56])
    assert table["open_dcs"].tolist() == ["DC"] * 4


def test_a_higher_price_never_buys_more_emissions_or_a_cheaper_plan():
    table = sweep(list(range(0, 1001, 50)))

    assert table["total_t_co2e"].is_monotonic_decreasing
    assert table["cash_usd"].is_monotonic_increasing
    # Every plan that avoids anything pays less per tonne than its price.
    saved = table[table["t_co2e_avoided"] > 0]
    assert (saved["usd_per_t_avoided"] <= saved["carbon_price_usd_per_t"]).all()


@pytest.mark.parametrize("prices", [[], [100, 0], [50, 100]])
def test_the_first_price_must_be_zero(prices):
    with pytest.raises(ValueError):
        sweep(prices)


def test_the_chart_is_a_png():
    chart = tradeoff_chart(sweep([0, 100, 300, 600]), note="Hand-built test network.")

    assert chart.startswith(b"\x89PNG\r\n\x1a\n")
