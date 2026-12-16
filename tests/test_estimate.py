import pandas as pd
import pytest

from costcarbon.emissions.coefficients import emission_coefficients
from costcarbon.emissions.estimate import EmissionsEstimate, estimate_emissions
from costcarbon.optimization.model import plan_network
from fake_factors import FakeFactors
from fake_network import demand, network

# The network and factors of test_coefficients: per unit, the 100 km truck lane emits
# 10 kg, the 1,000 km rail lane 20 kg, the 10 km outbound lane 1 kg. A unit costs
# 2.00 USD of 2016, which is 2.50 USD of 2022: 1.25 kg for FOODS, 0.5 kg for HOBBIES.


def small_network():
    return network(
        factories={"F": 100},
        dcs={"DC": (100, 0)},
        inbound={("F", "DC", "truck"): 100, ("F", "DC", "rail"): 1000},
        outbound={("DC", "S"): 10},
        categories=("FOODS", "HOBBIES"),
        price=2.0,
    )


def flows(*rows):
    columns = ["origin", "destination", "mode", "cat_id", "units", "distance_km"]
    return pd.DataFrame(rows, columns=columns)


# 10 FOODS units in by truck, 5 HOBBIES units in by rail, all 15 out to the store.
PLAN = flows(
    ("F", "DC", "truck", "FOODS", 10, 100),
    ("F", "DC", "rail", "HOBBIES", 5, 1000),
    ("DC", "S", "truck", "FOODS", 10, 10),
    ("DC", "S", "truck", "HOBBIES", 5, 10),
)


def estimate(plan=PLAN, net=None) -> EmissionsEstimate:
    net = net or small_network()
    return estimate_emissions(plan, net, emission_coefficients(net, FakeFactors()))


def test_transport_by_mode_and_leg():
    result = estimate()

    # Truck: 10 x 100 + 15 x 10 = 1,150 tonne-km, x 0.1 = 115 kg. Rail: 5 x 1,000 =
    # 5,000 tonne-km, x 0.02 = 100 kg.
    assert result.transport_by_mode["truck"].tonne_km == pytest.approx(1150)
    assert result.transport_by_mode["truck"].t_co2e == pytest.approx(0.115)
    assert result.transport_by_mode["rail"].tonne_km == pytest.approx(5000)
    assert result.transport_by_mode["rail"].t_co2e == pytest.approx(0.1)
    # Inbound: 10 x 10 + 5 x 20 = 200 kg. Outbound: 15 x 1 = 15 kg.
    assert result.transport_by_leg == pytest.approx({"inbound": 0.2, "outbound": 0.015})
    assert result.transport_t_co2e == pytest.approx(0.215)


def test_purchased_goods_by_category_in_both_dollar_years():
    result = estimate()

    foods, hobbies = (result.purchased_goods_by_category[k] for k in ("FOODS", "HOBBIES"))
    # Only inbound units are bought: the outbound rows move the same units on.
    assert foods.units == 10
    assert foods.spend_usd == pytest.approx(20)
    assert foods.spend_usd_factor_year == pytest.approx(25)
    assert foods.t_co2e == pytest.approx(10 * 1.25 / 1000)
    assert hobbies.spend_usd == pytest.approx(10)
    assert hobbies.t_co2e == pytest.approx(5 * 0.5 / 1000)
    assert result.purchased_goods_t_co2e == pytest.approx(0.015)
    assert result.price_year == 2016


def test_total_is_the_sum_of_its_parts():
    result = estimate()

    by_mode = sum(totals.t_co2e for totals in result.transport_by_mode.values())
    by_category = sum(totals.t_co2e for totals in result.purchased_goods_by_category.values())
    assert by_mode == pytest.approx(result.transport_t_co2e)
    assert sum(result.transport_by_leg.values()) == pytest.approx(result.transport_t_co2e)
    assert by_category == pytest.approx(result.purchased_goods_t_co2e)
    assert result.total_t_co2e == pytest.approx(0.215 + 0.015)


def test_the_estimate_names_every_factor_it_used():
    result = estimate()

    assert result.factors.source == "fake factors"
    assert set(result.factors.spend) == {"FOODS", "HOBBIES"}
    assert set(result.factors.transport) == {"truck", "rail"}
    assert set(result.factors.price_index) == {2016, 2022}
    assert EmissionsEstimate.model_validate_json(result.model_dump_json()) == result


def test_spend_matches_the_purchase_cost_of_a_solved_plan():
    net = small_network()
    plan = plan_network(net, demand({("S", "FOODS"): 7}), time_limit_seconds=10, mip_gap=0.0)

    result = estimate(plan.flows, net)

    spend = sum(totals.spend_usd for totals in result.purchased_goods_by_category.values())
    assert spend == pytest.approx(plan.summary.costs.purchase_usd)


def test_a_flow_on_a_lane_the_network_lacks_raises():
    stray = flows(("F", "S", "truck", "FOODS", 1, 50))

    with pytest.raises(ValueError):
        estimate(stray)
