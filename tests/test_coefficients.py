import pytest

from costcarbon.emissions.coefficients import emission_coefficients
from costcarbon.emissions.factors import LocalFactors, MissingFactorError
from costcarbon.optimization.model import build_model
from costcarbon.optimization.network import generate_network
from fake_factors import FakeFactors
from fake_network import demand, network

# Every unit in fake_network weighs one tonne, so a unit moved 1 km is 1 tonne-km.
# FakeFactors: truck 0.1 and rail 0.02 kg CO2e per tonne-km; FOODS 0.5 and HOBBIES
# 0.2 kg CO2e per 2022 USD; prices rose 25% from 2016 (the network's price year) to 2022.


def small_network():
    return network(
        factories={"F": 100},
        dcs={"DC": (100, 0)},
        inbound={("F", "DC", "truck"): 100, ("F", "DC", "rail"): 1000},
        outbound={("DC", "S"): 10},
        categories=("FOODS", "HOBBIES"),
        price=2.0,
    )


def lane(net, origin, mode):
    return next(lane for lane in net.lanes if lane.origin == origin and lane.mode == mode)


def test_transport_coefficient_is_tonne_km_times_the_mode_factor():
    net = small_network()
    coefficients = emission_coefficients(net, FakeFactors())

    truck, rail, out = lane(net, "F", "truck"), lane(net, "F", "rail"), lane(net, "DC", "truck")
    # 1 t x 100 km = 100 tonne-km, x 0.1 = 10 kg.
    assert coefficients.tonne_km[truck, "FOODS"] == pytest.approx(100)
    assert coefficients.transport_kg[truck, "FOODS"] == pytest.approx(10)
    # 1 t x 1,000 km x 0.02 = 20 kg. Rail goes ten times as far for twice the emissions.
    assert coefficients.transport_kg[rail, "FOODS"] == pytest.approx(20)
    # 1 t x 10 km x 0.1 = 1 kg, the same for every category: they weigh the same.
    assert coefficients.transport_kg[out, "FOODS"] == pytest.approx(1)
    assert coefficients.transport_kg[out, "HOBBIES"] == pytest.approx(1)


def test_purchase_coefficient_moves_the_price_into_the_factors_dollar_year():
    coefficients = emission_coefficients(small_network(), FakeFactors())

    # 2.00 USD of 2016 = 2.50 USD of 2022. FOODS: 2.50 x 0.5 = 1.25 kg. HOBBIES: x 0.2.
    assert coefficients.usd_to_factor_year == pytest.approx({"FOODS": 1.25, "HOBBIES": 1.25})
    assert coefficients.purchase_kg["F", "FOODS"] == pytest.approx(1.25)
    assert coefficients.purchase_kg["F", "HOBBIES"] == pytest.approx(0.5)


def test_coefficients_cover_every_flow_the_optimizer_can_choose():
    net = small_network()
    _, variables = build_model(net, demand({("S", "FOODS"): 1}))

    coefficients = emission_coefficients(net, FakeFactors())

    assert set(coefficients.transport_kg) == set(variables.inbound) | set(variables.outbound)
    assert set(coefficients.purchase_kg) == {(lane.origin, k) for lane, k in variables.inbound}


def test_the_committed_factor_file_covers_the_generated_network():
    net = generate_network(42)

    coefficients = emission_coefficients(net, LocalFactors())

    assert set(coefficients.factors.spend) == {category.id for category in net.categories}
    assert set(coefficients.factors.transport) == {mode.id for mode in net.modes}
    assert net.purchase_price_year in coefficients.factors.price_index


def test_a_price_year_the_factor_file_lacks_raises():
    net = generate_network(42).model_copy(update={"purchase_price_year": 1999})

    with pytest.raises(MissingFactorError):
        emission_coefficients(net, LocalFactors())
