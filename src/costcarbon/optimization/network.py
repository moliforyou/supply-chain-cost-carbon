"""The distribution network: a synthetic, seeded one, and the typed models that hold it.

Where it sits: the second input of step 3, next to demand. In: a seed. Out: a `Network`
of factories, candidate distribution centers (DCs), stores, product categories, freight
modes, purchase prices and lanes. `model.py` builds the optimization from it, and the
API (a later stage) will accept one as JSON.

THE NETWORK IS SYNTHETIC. M5 says which state each store is in and nothing else: no
city, no supplier, no warehouse, no freight cost. Every location, capacity, cost and
price below is an assumption, chosen to be plausible and stated with its reason. The
plan this network produces shows how the method works. It is not advice about Walmart's
real network.

Why pydantic models: the network is a handful of small tables that reference each other
by id. Typed models catch a wrong field or a lane to an unknown store when a network is
loaded from JSON, at the boundary, so the optimizer never sees a broken one. They also
serialize to JSON for free. Demand and flows are long tables of numbers, so they stay
DataFrames.

Distances are great-circle (haversine) km times the mode's circuity: roads and rails
never run straight, so a lane is longer than the line between its ends. Emission
factors live in the emissions package, never here.
"""

import math
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat, model_validator

ModeId = Literal["truck", "rail"]

Latitude = Field(ge=-90, le=90)
Longitude = Field(ge=-180, le=180)


class _Model(BaseModel):
    # frozen: a network is a value, so no code can change it under the optimizer.
    # extra="forbid": a misspelled field in a JSON network is an error, not ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")


class Factory(_Model):
    id: str
    lat: float = Latitude
    lon: float = Longitude
    # Units of any category the factory can ship per planning period (the forecast
    # horizon, 28 days). Counting units, not tonnes or pallets, is a simplification.
    capacity_units: PositiveFloat
    # True when an intermodal rail ramp is within drayage distance. A rail lane exists
    # only between two rail-served sites.
    rail_served: bool


class DistributionCenter(_Model):
    id: str
    lat: float = Latitude
    lon: float = Longitude
    # Units the DC can ship out per planning period.
    capacity_units: PositiveFloat
    # Paid per planning period if the DC is open, however much it ships: rent, staff,
    # equipment. This is what makes "which DCs to open" a decision.
    fixed_cost_usd: NonNegativeFloat
    rail_served: bool


class Store(_Model):
    id: str  # M5 store_id, such as CA_1
    lat: float = Latitude
    lon: float = Longitude


class Category(_Model):
    id: str  # M5 cat_id, such as FOODS
    kg_per_unit: PositiveFloat


class Mode(_Model):
    id: ModeId
    usd_per_tonne_km: NonNegativeFloat
    # Paid once per tonne however far it goes: loading, transfers between vehicles.
    usd_per_tonne_handling: NonNegativeFloat
    # Lane km / great-circle km.
    circuity: float = Field(ge=1)


class PurchasePrice(_Model):
    factory_id: str
    cat_id: str
    usd_per_unit: NonNegativeFloat


class Lane(_Model):
    """One way to move goods from `origin` to `destination`.

    Inbound lanes run factory -> DC and outbound lanes DC -> store. A factory-DC pair
    can have a truck lane and a rail lane. A DC-store pair has one lane.
    """

    origin: str
    destination: str
    mode: ModeId
    distance_km: NonNegativeFloat


class Network(_Model):
    synthetic: Literal[True] = True
    note: str
    factories: tuple[Factory, ...]
    distribution_centers: tuple[DistributionCenter, ...]
    stores: tuple[Store, ...]
    categories: tuple[Category, ...]
    modes: tuple[Mode, ...]
    purchase_prices: tuple[PurchasePrice, ...]
    # The year whose dollars `purchase_prices` are in. Spend-based emission factors are
    # kg CO2e per dollar of one particular year, so the emissions stage needs this to
    # correct for inflation between the two.
    purchase_price_year: int
    lanes: tuple[Lane, ...]

    @property
    def inbound_lanes(self) -> tuple[Lane, ...]:
        factories = {factory.id for factory in self.factories}
        return tuple(lane for lane in self.lanes if lane.origin in factories)

    @property
    def outbound_lanes(self) -> tuple[Lane, ...]:
        dcs = {dc.id for dc in self.distribution_centers}
        return tuple(lane for lane in self.lanes if lane.origin in dcs)

    @model_validator(mode="after")
    def _references_resolve(self) -> Self:
        factories = {f.id for f in self.factories}
        dcs = {d.id for d in self.distribution_centers}
        stores = {s.id for s in self.stores}
        categories = {c.id for c in self.categories}
        modes = {m.id for m in self.modes}
        problems = []

        sites = [site.id for site in (*self.factories, *self.distribution_centers, *self.stores)]
        # Lanes name sites by id alone, so ids must be unique across all three kinds.
        for kind, ids in (
            ("site", sites),
            ("category", [c.id for c in self.categories]),
            ("mode", [m.id for m in self.modes]),
        ):
            if len(set(ids)) != len(ids):
                problems.append(f"two {kind}s share an id")
        for lane in self.lanes:
            name = f"lane {lane.origin} -> {lane.destination} ({lane.mode})"
            if lane.mode not in modes:
                problems.append(f"{name}: unknown mode")
            inbound = lane.origin in factories and lane.destination in dcs
            outbound = lane.origin in dcs and lane.destination in stores
            if not (inbound or outbound):
                problems.append(f"{name}: must run factory -> DC or DC -> store")
        keys = [(lane.origin, lane.destination, lane.mode) for lane in self.lanes]
        if len(set(keys)) != len(keys):
            problems.append("two lanes share an origin, destination and mode")
        # The model has one outbound variable per (DC, store, category), so a DC-store
        # pair can have only one lane.
        pairs = [(lane.origin, lane.destination) for lane in self.lanes if lane.origin in dcs]
        if len(set(pairs)) != len(pairs):
            problems.append("a DC -> store pair has more than one lane")
        priced = sorted((p.factory_id, p.cat_id) for p in self.purchase_prices)
        if priced != sorted((f, c) for f in factories for c in categories):
            problems.append("purchase_prices needs exactly one price per factory and category")
        if problems:
            raise ValueError("; ".join(problems))
        return self


Site = Factory | DistributionCenter | Store

_EARTH_RADIUS_KM = 6371.0


def haversine_km(a: Site, b: Site) -> float:
    """Great-circle distance: the shortest path between two points on the Earth's surface."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * _EARTH_RADIUS_KM * math.asin(math.sqrt(h))


# Everything from here down is a synthetic assumption.

MODES = (
    # A dry-van truckload carries about 20 t and costs about 2.5 USD a mile: 1.55 USD a
    # km, or 0.078 USD per tonne-km. No handling charge: a truck loads at one dock and
    # drives to the next, and loading is in the rate. US roads run about 20% longer
    # than the straight line between two cities.
    Mode(id="truck", usd_per_tonne_km=0.08, usd_per_tonne_handling=0.0, circuity=1.2),
    # Intermodal rail: a container rides a train between two ramps. The line haul costs
    # well under half of truck per tonne-km. But each end needs a truck (drayage) and a
    # crane lift, about 1,000 USD per container of about 20 t: 50 USD per tonne. Rail
    # lines wind more than highways. Rail therefore wins long lanes and loses short
    # ones. Per straight-line km, truck costs 0.08 x 1.2 = 0.096 USD per tonne and rail
    # 0.03 x 1.25 = 0.0375, so rail's 50 USD head start is paid back after
    # 50 / (0.096 - 0.0375) = 855 km, about 1,030 road km. A common rule of thumb
    # puts the break-even at 500 to 700 miles.
    Mode(id="rail", usd_per_tonne_km=0.03, usd_per_tonne_handling=50.0, circuity=1.25),
)

CATEGORIES = (
    # Average shipped weight per unit, packaging included. Freight is priced by weight
    # here. Light, bulky goods often fill a trailer by volume first; we ignore that.
    Category(id="FOODS", kg_per_unit=0.5),  # cans, boxes, jars
    Category(id="HOUSEHOLD", kg_per_unit=1.2),  # detergent, cleaners: liquids, heavy
    Category(id="HOBBIES", kg_per_unit=0.4),  # craft supplies, toys
)

# Median M5 sell price per unit over the last year of data, in USD.
_M5_MEDIAN_SELL_PRICE = {"FOODS": 2.68, "HOUSEHOLD": 4.94, "HOBBIES": 3.97}
# That year runs from mid-2015 to mid-2016. We call the prices 2016 dollars. Half a
# year of inflation is small next to the six years between them and the 2022-dollar
# emission factors, which the emissions stage corrects for.
_PURCHASE_PRICE_YEAR = 2016
# The retailer pays the factory 75% of the shelf price: a retail gross margin of about
# 25%, typical for a mass merchant.
_PURCHASE_SHARE_OF_SELL_PRICE = 0.75
# Each factory quotes each category up to 3% above or below that. Small differences,
# but about as large as the cost of shipping a unit across the country, so price and
# freight together decide which factory supplies which DC.
_PRICE_SPREAD = 0.03

# Every site sits up to this many degrees (about 15 km) from its anchor city, drawn from
# the seed. The anchors are real cities, so the distances are realistic. The jitter
# keeps any site from reading as a real address.
_JITTER_DEGREES = 0.15

# Capacities and fixed costs are per planning period: the 28-day forecast horizon. The
# 10 stores need about 1.35 million units (900 t) a period, 700,000 of them in
# California. Factory capacities add up to 1.6 million, so there is slack, but no
# factory can supply everything alone, and the one in California cannot supply
# California alone.
_FACTORIES = (
    # Mid-South manufacturing, a major rail hub.
    Factory(id="FAC_MEMPHIS", lat=35.15, lon=-90.05, capacity_units=600_000, rail_served=True),
    # Ohio manufacturing belt, with an intermodal ramp at Rickenbacker.
    Factory(id="FAC_COLUMBUS", lat=39.96, lon=-83.00, capacity_units=600_000, rail_served=True),
    # A Central Valley plant close to the California stores, off the intermodal network.
    Factory(id="FAC_FRESNO", lat=36.74, lon=-119.79, capacity_units=400_000, rail_served=False),
)

# Fixed costs are sized for this network, not a real one. 900 t a period is about one
# truckload per store per week, which a small cross-dock handles. A real regional DC
# serves 50 to 150 stores and costs many times more. What decides the plan is a DC's
# fixed cost next to the truck miles it saves. Here a DC beside a store cluster saves
# 9,000 to 13,000 USD a period over serving the cluster from the next DC out
# (measured on seed 42), so fixed costs of that size make each DC a real trade-off.
# The Kansas City DC is the alternative to the regional ones: central, large and cheap,
# but far from every store.
_DISTRIBUTION_CENTERS = (
    # Inland Empire, the warehouse hub for Southern California, with rail ramps. Large
    # enough for all four California stores. California land and labor cost the most.
    DistributionCenter(
        id="DC_RIVERSIDE",
        lat=33.95,
        lon=-117.40,
        capacity_units=800_000,
        fixed_cost_usd=25_000,
        rail_served=True,
    ),
    # Reno serves Northern California from Nevada: cheaper, a few hours' drive to San
    # Jose and Sacramento. No intermodal ramp assumed.
    DistributionCenter(
        id="DC_RENO",
        lat=39.53,
        lon=-119.81,
        capacity_units=400_000,
        fixed_cost_usd=12_000,
        rail_served=False,
    ),
    DistributionCenter(
        id="DC_DALLAS",
        lat=32.90,
        lon=-97.04,
        capacity_units=400_000,
        fixed_cost_usd=16_000,
        rail_served=True,
    ),
    # Chicago's southwest suburbs, the largest US rail interchange.
    DistributionCenter(
        id="DC_JOLIET",
        lat=41.53,
        lon=-88.08,
        capacity_units=500_000,
        fixed_cost_usd=18_000,
        rail_served=True,
    ),
    # Large enough for every store outside California.
    DistributionCenter(
        id="DC_KANSAS_CITY",
        lat=39.10,
        lon=-94.58,
        capacity_units=900_000,
        fixed_cost_usd=18_000,
        rail_served=True,
    ),
)

# M5 gives each store's state only. The city in each state is our assumption.
_STORES = (
    Store(id="CA_1", lat=34.05, lon=-118.24),  # Los Angeles
    Store(id="CA_2", lat=32.72, lon=-117.16),  # San Diego
    Store(id="CA_3", lat=37.34, lon=-121.89),  # San Jose
    Store(id="CA_4", lat=38.58, lon=-121.49),  # Sacramento
    Store(id="TX_1", lat=29.76, lon=-95.37),  # Houston
    Store(id="TX_2", lat=32.78, lon=-96.80),  # Dallas
    Store(id="TX_3", lat=29.42, lon=-98.49),  # San Antonio
    Store(id="WI_1", lat=43.04, lon=-87.91),  # Milwaukee
    Store(id="WI_2", lat=43.07, lon=-89.40),  # Madison
    Store(id="WI_3", lat=44.51, lon=-88.01),  # Green Bay
)


def generate_network(seed: int) -> Network:
    """The synthetic network. The same seed always gives the same network."""
    rng = np.random.default_rng(seed)

    def jitter(site):
        lat, lon = rng.uniform(-_JITTER_DEGREES, _JITTER_DEGREES, size=2)
        # float(): NumPy floats would otherwise ride into the model, which model_copy
        # does not validate.
        return site.model_copy(
            update={"lat": round(float(site.lat + lat), 4), "lon": round(float(site.lon + lon), 4)}
        )

    factories = tuple(jitter(site) for site in _FACTORIES)
    dcs = tuple(jitter(site) for site in _DISTRIBUTION_CENTERS)
    stores = tuple(jitter(site) for site in _STORES)

    prices = tuple(
        PurchasePrice(
            factory_id=factory.id,
            cat_id=category.id,
            usd_per_unit=round(
                _M5_MEDIAN_SELL_PRICE[category.id]
                * _PURCHASE_SHARE_OF_SELL_PRICE
                * rng.uniform(1 - _PRICE_SPREAD, 1 + _PRICE_SPREAD),
                2,
            ),
        )
        for factory in factories
        for category in CATEGORIES
    )

    modes = {mode.id: mode for mode in MODES}

    def lane(origin: Site, destination: Site, mode: ModeId) -> Lane:
        km = haversine_km(origin, destination) * modes[mode].circuity
        return Lane(
            origin=origin.id, destination=destination.id, mode=mode, distance_km=round(km, 1)
        )

    inbound = [
        lane(factory, dc, mode)
        for factory in factories
        for dc in dcs
        for mode in ("truck", "rail")
        if mode == "truck" or (factory.rail_served and dc.rail_served)
    ]
    # Store deliveries are truck only: rail needs a ramp at both ends, and a store is
    # never on one.
    outbound = [lane(dc, store, "truck") for dc in dcs for store in stores]

    return Network(
        note=(
            f"Synthetic network from generate_network(seed={seed}). Locations, "
            "capacities, costs and prices are assumptions, not real data."
        ),
        factories=factories,
        distribution_centers=dcs,
        stores=stores,
        categories=CATEGORIES,
        modes=MODES,
        purchase_prices=prices,
        purchase_price_year=_PURCHASE_PRICE_YEAR,
        lanes=(*inbound, *outbound),
    )
