import pytest

from costcarbon.emissions.coefficients import emission_coefficients
from costcarbon.emissions.estimate import estimate_emissions
from costcarbon.optimization.model import CarbonPrice, Plan, plan_network
from fake_factors import FakeFactors
from fake_network import demand, network

# Per unit (one tonne) in fake_network and FakeFactors: truck costs 0.1 USD a km and
# emits 0.1 kg a km. Rail costs 30 USD + 0.04 USD a km and emits 0.02 kg a km.


def solve(net, units, usd_per_tonne: float | None) -> Plan:
    carbon = None
    if usd_per_tonne is not None:
        carbon = CarbonPrice(usd_per_tonne, emission_coefficients(net, FakeFactors()))
    # A zero gap: these tests need the proven optimum, not one within 0.01% of it.
    return plan_network(net, demand(units), time_limit_seconds=10, mip_gap=0.0, carbon=carbon)


def truck_or_rail():
    # One 300 km inbound lane by either mode. Per unit, truck costs 30 USD and emits
    # 30 kg. Rail costs 30 + 12 = 42 USD and emits 6 kg. Rail saves 24 kg for 12 USD
    # more, so it wins once the carbon price passes 12 / 24 = 0.5 USD a kg: 500 USD a
    # tonne.
    return network(
        factories={"F": 100},
        dcs={"DC": (100, 0)},
        inbound={("F", "DC", "truck"): 300, ("F", "DC", "rail"): 300},
        outbound={("DC", "S"): 0},
    )


def inbound_mode(plan: Plan) -> list[str]:
    return plan.flows.loc[plan.flows["origin"] == "F", "mode"].tolist()


@pytest.mark.parametrize(("usd_per_tonne", "mode"), [(400, "truck"), (600, "rail")])
def test_a_carbon_price_past_break_even_moves_freight_to_the_cleaner_mode(usd_per_tonne, mode):
    plan = solve(truck_or_rail(), {("S", "FOODS"): 10}, usd_per_tonne)

    assert inbound_mode(plan) == [mode]


def test_the_cash_cost_rises_by_what_the_cleaner_mode_costs():
    # Rail at 600 USD a tonne: 10 units x 42 USD = 420 USD cash, and 10 x 6 kg = 60 kg
    # x 0.6 USD a kg = 36 USD of carbon charge.
    plan = solve(truck_or_rail(), {("S", "FOODS"): 10}, 600)

    assert plan.summary.costs.cash_usd == pytest.approx(420)
    assert plan.summary.costs.carbon_usd == pytest.approx(36)
    assert plan.summary.objective_usd == pytest.approx(456)
    assert plan.summary.carbon_price_usd_per_t == 600


def two_dcs():
    # For the 10 units of DEMAND, DC_B by truck is the cheapest plan: 50 fixed + 10 x
    # (10 in + 20 out) = 350 USD, and 10 x (10 + 20) = 300 kg of freight. DC_A by rail
    # is the cleanest: 100 fixed + 10 x (42 in + 1 out) = 530 USD, and 10 x (6 + 1) =
    # 70 kg. It wins once the price passes 180 USD / 230 kg = 0.78 USD a kg. Purchases
    # cost 20 USD and emit the same in both: there is one factory.
    return network(
        factories={"F": 100},
        dcs={"DC_A": (100, 100), "DC_B": (100, 50)},
        inbound={
            ("F", "DC_A", "truck"): 300,
            ("F", "DC_A", "rail"): 300,
            ("F", "DC_B", "truck"): 100,
        },
        outbound={("DC_A", "S"): 10, ("DC_B", "S"): 200},
        categories=("FOODS", "HOBBIES"),
        price=2.0,
    )


DEMAND = {("S", "FOODS"): 7, ("S", "HOBBIES"): 3}


def test_a_zero_carbon_price_plans_exactly_as_no_carbon_price():
    priced = solve(two_dcs(), DEMAND, 0)
    unpriced = solve(two_dcs(), DEMAND, None)

    assert priced.flows.equals(unpriced.flows)
    assert priced.summary.open_dcs == unpriced.summary.open_dcs
    assert priced.summary.costs.cash_usd == pytest.approx(unpriced.summary.costs.cash_usd)
    assert priced.summary.costs.carbon_usd == 0
    assert unpriced.summary.costs.carbon_usd == 0


# 0 and 100 USD a tonne plan DC_B by truck, 5,000 plans DC_A by rail.
@pytest.mark.parametrize("usd_per_tonne", [0, 100, 5000])
def test_the_carbon_charge_is_the_price_times_the_reported_emissions(usd_per_tonne):
    net = two_dcs()
    plan = solve(net, DEMAND, usd_per_tonne)

    report = estimate_emissions(plan.flows, net, emission_coefficients(net, FakeFactors()))

    costs = plan.summary.costs
    assert costs.carbon_usd == pytest.approx(usd_per_tonne * report.total_t_co2e)
    assert plan.summary.objective_usd == pytest.approx(costs.cash_usd + costs.carbon_usd)


@pytest.mark.parametrize("usd_per_tonne", [-1, float("nan")])
def test_a_negative_or_missing_carbon_price_raises(usd_per_tonne):
    coefficients = emission_coefficients(truck_or_rail(), FakeFactors())

    with pytest.raises(ValueError):
        CarbonPrice(usd_per_tonne, coefficients)
