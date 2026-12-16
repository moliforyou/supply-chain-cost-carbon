"""Networks small enough to solve on paper, built in code, for the optimization tests."""

import pandas as pd

from costcarbon.optimization.network import (
    Category,
    DistributionCenter,
    Factory,
    Lane,
    Mode,
    Network,
    PurchasePrice,
    Store,
)

# Every unit weighs one tonne, so moving a unit down a lane costs the mode's handling
# charge plus its rate times the km: truck 0.1 USD a km, rail 30 USD + 0.04 USD a km.
# Rail is cheaper past 30 / (0.1 - 0.04) = 500 km.
MODES = (
    Mode(id="truck", usd_per_tonne_km=0.1, usd_per_tonne_handling=0.0, circuity=1.0),
    Mode(id="rail", usd_per_tonne_km=0.04, usd_per_tonne_handling=30.0, circuity=1.0),
)


def network(
    *,
    factories: dict[str, float],
    dcs: dict[str, tuple[float, float]],
    inbound: dict[tuple[str, str, str], float],
    outbound: dict[tuple[str, str], float],
    categories: tuple[str, ...] = ("FOODS",),
    price: float = 0.0,
) -> Network:
    """factories: id -> capacity. dcs: id -> (capacity, fixed cost).

    inbound: (factory, DC, mode) -> km. outbound: (DC, store) -> km. Stores are the
    destinations of the outbound lanes. Every factory charges `price` for everything.
    """
    stores = sorted({store for _, store in outbound})
    return Network(
        note="hand-built test network",
        factories=tuple(
            Factory(id=f, lat=0, lon=0, capacity_units=cap, rail_served=True)
            for f, cap in factories.items()
        ),
        distribution_centers=tuple(
            DistributionCenter(
                id=d, lat=0, lon=0, capacity_units=cap, fixed_cost_usd=fixed, rail_served=True
            )
            for d, (cap, fixed) in dcs.items()
        ),
        stores=tuple(Store(id=s, lat=0, lon=0) for s in stores),
        categories=tuple(Category(id=k, kg_per_unit=1000) for k in categories),
        modes=MODES,
        purchase_prices=tuple(
            PurchasePrice(factory_id=f, cat_id=k, usd_per_unit=price)
            for f in factories
            for k in categories
        ),
        purchase_price_year=2016,
        lanes=(
            *(
                Lane(origin=f, destination=d, mode=mode, distance_km=km)
                for (f, d, mode), km in inbound.items()
            ),
            *(
                Lane(origin=d, destination=s, mode="truck", distance_km=km)
                for (d, s), km in outbound.items()
            ),
        ),
    )


def demand(units: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Demand in the shape store_demand returns, from {(store_id, cat_id): units}."""
    return pd.DataFrame([{"store_id": s, "cat_id": k, "units": u} for (s, k), u in units.items()])
