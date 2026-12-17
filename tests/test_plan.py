import pytest

from costcarbon.optimization.model import Plan, plan_network
from costcarbon.optimization.solver import InfeasiblePlanError
from fake_network import demand, network

# The tests below work out each optimum by hand from the per-unit costs in
# fake_network: truck 0.1 USD a km, rail 30 USD + 0.04 USD a km.


def solve(net, units) -> Plan:
    # A zero gap: these tests need the proven optimum, not one within 0.01% of it.
    return plan_network(net, demand(units), time_limit_seconds=10, mip_gap=0.0)


def units_on(plan: Plan, origin: str, destination: str) -> float:
    flows = plan.flows
    return flows.loc[
        (flows["origin"] == origin) & (flows["destination"] == destination), "units"
    ].sum()


def two_dcs(*, capacity: float = 100, price: float = 0.0):
    # DC_A costs more to run but sits 10 km from the store. DC_B is cheaper but 200 km
    # away. Per unit, through DC_A: 100 km in + 10 km out = 11 USD. Through DC_B:
    # 100 km in + 200 km out = 30 USD.
    return network(
        factories={"F": 100},
        dcs={"DC_A": (capacity, 100), "DC_B": (capacity, 50)},
        inbound={("F", "DC_A", "truck"): 100, ("F", "DC_B", "truck"): 100},
        outbound={("DC_A", "S"): 10, ("DC_B", "S"): 200},
        price=price,
    )


def test_opens_the_dc_with_the_lower_fixed_plus_shipping_cost():
    # DC_A alone: 100 + 10 x 11 = 210. DC_B alone: 50 + 10 x 30 = 350. Both: 150 + 110.
    plan = solve(two_dcs(), {("S", "FOODS"): 10})

    assert plan.summary.open_dcs == ["DC_A"]
    assert plan.summary.objective_usd == pytest.approx(210)


def test_capacity_forces_a_second_dc():
    # Neither DC can ship 10 units, so both open. The cheaper route fills up first:
    # 100 + 50 fixed, 6 units at 11 and 4 at 30 = 336.
    plan = solve(two_dcs(capacity=6), {("S", "FOODS"): 10})

    assert plan.summary.open_dcs == ["DC_A", "DC_B"]
    assert units_on(plan, "DC_A", "S") == pytest.approx(6)
    assert units_on(plan, "DC_B", "S") == pytest.approx(4)
    assert plan.summary.objective_usd == pytest.approx(336)


def test_cost_breakdown_adds_up_to_the_objective():
    # 10 units at 2 USD each, 100 km in by truck and 10 km out, through DC_A.
    plan = solve(two_dcs(price=2.0), {("S", "FOODS"): 10})

    costs = plan.summary.costs
    assert costs.fixed_usd == pytest.approx(100)
    assert costs.purchase_usd == pytest.approx(20)
    assert costs.inbound_shipping_usd == pytest.approx(100)
    assert costs.outbound_shipping_usd == pytest.approx(10)
    # No carbon price: no carbon charge, and the plan's cash cost is the whole objective.
    assert costs.carbon_usd == 0
    assert plan.summary.carbon_price_usd_per_t == 0
    assert costs.cash_usd == pytest.approx(230)
    assert plan.summary.objective_usd == pytest.approx(230)


def mirrored(fixed_a: float, fixed_b: float):
    # Each DC is 10 km from one store and 100 km from the other, so a unit costs 1 USD
    # from the near DC and 10 USD from the far one. Inbound is free.
    return network(
        factories={"F": 100},
        dcs={"DC_A": (100, fixed_a), "DC_B": (100, fixed_b)},
        inbound={("F", "DC_A", "truck"): 0, ("F", "DC_B", "truck"): 0},
        outbound={("DC_A", "S1"): 10, ("DC_A", "S2"): 100, ("DC_B", "S1"): 100, ("DC_B", "S2"): 10},
        categories=("FOODS", "HOBBIES"),
    )


MIRRORED_DEMAND = {
    ("S1", "FOODS"): 7,
    ("S1", "HOBBIES"): 3,
    ("S2", "FOODS"): 5,
    ("S2", "HOBBIES"): 5,
}


def test_high_fixed_cost_consolidates_into_one_dc():
    # One DC: 1,000 + 10 units near x 1 + 10 units far x 10 = 1,110. Two DCs:
    # 2,100 + 20 x 1 = 2,120. DC_A is the cheaper of the two to run.
    plan = solve(mirrored(1000, 1100), MIRRORED_DEMAND)

    assert plan.summary.open_dcs == ["DC_A"]
    assert units_on(plan, "DC_A", "S2") == pytest.approx(10)
    assert plan.summary.objective_usd == pytest.approx(1110)


def test_low_fixed_cost_opens_the_nearest_dc_for_each_store():
    # Two DCs: 21 + 20 x 1 = 41. One DC: 10 + 10 x 1 + 10 x 10 = 120.
    plan = solve(mirrored(10, 11), MIRRORED_DEMAND)

    assert plan.summary.open_dcs == ["DC_A", "DC_B"]
    assert units_on(plan, "DC_A", "S1") == pytest.approx(10)
    assert units_on(plan, "DC_B", "S2") == pytest.approx(10)
    assert units_on(plan, "DC_A", "S2") == 0
    assert units_on(plan, "DC_B", "S1") == 0
    assert plan.summary.objective_usd == pytest.approx(41)


def test_demand_is_met_exactly_and_closed_dcs_carry_no_flow():
    plan = solve(mirrored(1000, 1100), MIRRORED_DEMAND)

    flows = plan.flows
    delivered = flows[flows["origin"].str.startswith("DC_")]
    by_store = delivered.groupby(["destination", "cat_id"])["units"].sum().to_dict()
    assert by_store == pytest.approx(MIRRORED_DEMAND)
    # DC_B is closed: nothing goes in, nothing comes out.
    assert not ((flows["origin"] == "DC_B") | (flows["destination"] == "DC_B")).any()
    assert (flows["units"] > 0).all()


@pytest.mark.parametrize(
    ("km", "mode", "usd_per_unit"),
    [
        # Rail: 30 + 0.04 x 1,000 = 70. Truck would be 0.1 x 1,000 = 100.
        (1000, "rail", 70),
        # Truck: 0.1 x 200 = 20. Rail would be 30 + 0.04 x 200 = 38.
        (200, "truck", 20),
    ],
)
def test_a_long_inbound_lane_goes_by_rail_and_a_short_one_by_truck(km, mode, usd_per_unit):
    net = network(
        factories={"F": 100},
        dcs={"DC_A": (100, 0)},
        inbound={("F", "DC_A", "truck"): km, ("F", "DC_A", "rail"): km},
        outbound={("DC_A", "S"): 0},
    )

    plan = solve(net, {("S", "FOODS"): 10})

    inbound = plan.flows[plan.flows["origin"] == "F"]
    assert inbound["mode"].tolist() == [mode]
    assert inbound["distance_km"].tolist() == [km]
    assert plan.summary.costs.inbound_shipping_usd == pytest.approx(10 * usd_per_unit)


@pytest.mark.parametrize(
    ("factory_capacity", "dc_capacity"),
    [(5, 100), (100, 5)],
    ids=["factory", "dc"],
)
def test_demand_above_capacity_raises(factory_capacity, dc_capacity):
    net = network(
        factories={"F": factory_capacity},
        dcs={"DC_A": (dc_capacity, 0)},
        inbound={("F", "DC_A", "truck"): 100},
        outbound={("DC_A", "S"): 10},
    )

    with pytest.raises(InfeasiblePlanError):
        solve(net, {("S", "FOODS"): 10})


def test_demand_for_a_store_the_network_lacks_raises():
    with pytest.raises(ValueError):
        solve(two_dcs(), {("S", "FOODS"): 10, ("NOWHERE", "FOODS"): 1})


def test_flows_list_each_lane_and_category_once_in_the_documented_columns():
    plan = solve(mirrored(10, 11), MIRRORED_DEMAND)

    assert list(plan.flows.columns) == [
        "origin",
        "destination",
        "mode",
        "cat_id",
        "units",
        "distance_km",
    ]
    assert not plan.flows.duplicated(["origin", "destination", "mode", "cat_id"]).any()
