import math

import pytest
from pydantic import ValidationError

from costcarbon.optimization.network import Network, Store, generate_network, haversine_km

M5_STORES = {"CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"}


def test_same_seed_same_network_and_another_seed_moves_the_sites():
    assert generate_network(42) == generate_network(42)
    assert generate_network(42).stores != generate_network(43).stores


def test_network_is_marked_synthetic_and_round_trips_through_json():
    network = generate_network(42)

    assert network.synthetic is True
    assert "Synthetic" in network.note
    assert Network.model_validate_json(network.model_dump_json()) == network


def test_every_store_is_an_m5_store_and_reachable_from_a_factory():
    network = generate_network(42)

    assert {store.id for store in network.stores} == M5_STORES
    supplied_dcs = {lane.destination for lane in network.inbound_lanes}
    reachable = {lane.destination for lane in network.outbound_lanes if lane.origin in supplied_dcs}
    assert reachable == M5_STORES


def test_lanes_follow_the_mode_rules():
    network = generate_network(42)
    rail_served = {
        site.id: site.rail_served for site in (*network.factories, *network.distribution_centers)
    }
    inbound = {(lane.origin, lane.destination, lane.mode) for lane in network.inbound_lanes}

    for factory in network.factories:
        for dc in network.distribution_centers:
            assert (factory.id, dc.id, "truck") in inbound
            has_rail = (factory.id, dc.id, "rail") in inbound
            assert has_rail == (rail_served[factory.id] and rail_served[dc.id])
    assert {lane.mode for lane in network.outbound_lanes} == {"truck"}
    assert len(network.outbound_lanes) == len(network.distribution_centers) * len(M5_STORES)


def test_lane_distance_is_great_circle_times_the_modes_circuity():
    network = generate_network(42)
    sites = {s.id: s for s in (*network.factories, *network.distribution_centers, *network.stores)}
    circuity = {mode.id: mode.circuity for mode in network.modes}

    for lane in network.lanes:
        straight = haversine_km(sites[lane.origin], sites[lane.destination])
        assert lane.distance_km == pytest.approx(straight * circuity[lane.mode], abs=0.05)


def test_haversine_matches_a_known_distance():
    # Los Angeles to New York is about 3,940 km along the great circle.
    los_angeles = Store(id="LA", lat=34.0522, lon=-118.2437)
    new_york = Store(id="NY", lat=40.7128, lon=-74.0060)
    assert haversine_km(los_angeles, new_york) == pytest.approx(3936, rel=0.005)
    assert haversine_km(los_angeles, los_angeles) == 0
    assert math.isclose(haversine_km(los_angeles, new_york), haversine_km(new_york, los_angeles))


@pytest.mark.parametrize(
    "break_it",
    [
        lambda data: data["lanes"][-1].update(destination="NOWHERE"),
        lambda data: data["purchase_prices"].pop(),
        lambda data: data["lanes"].append(dict(data["lanes"][-1])),
        lambda data: data["purchase_prices"].append(dict(data["purchase_prices"][-1])),
    ],
    ids=["lane to an unknown store", "missing price", "duplicate lane", "two prices"],
)
def test_loading_rejects_a_network_whose_references_do_not_resolve(break_it):
    # The JSON form, as a network arrives at the API.
    data = generate_network(42).model_dump(mode="json")
    break_it(data)

    with pytest.raises(ValidationError):
        Network.model_validate(data)
