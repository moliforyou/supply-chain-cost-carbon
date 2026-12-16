"""The emissions estimate: a plan's flows in, t CO2e by source out.

Where it sits: the end of step 4. In: the plan's flows (step 3), the network it was
planned on, and the `Coefficients` for that network. Out: an `EmissionsEstimate`, saved
as JSON and served by the API.

It adds no emission math of its own. Each flow's units times the coefficient for its
lane and category is the flow's emissions, so the estimate is what a carbon-priced
optimizer would have seen for the same plan.

The report follows the GHG Protocol's Scope 3 categories, the emissions in a company's
value chain rather than from what it owns or the energy it buys:

- Category 1, purchased goods and services: emitted making what the retailer buys.
  Every unit enters the network once, on an inbound lane, and that is where it is
  bought. Estimated spend-based.
- Category 4, upstream transportation and distribution: freight the retailer pays
  carriers for, inbound (factory -> DC) and outbound (DC -> store). We assume
  third-party carriers run every lane. A fleet the retailer owned would put its fuel in
  Scope 1 instead. Estimated activity-based.
"""

from collections import defaultdict

import pandas as pd
from pydantic import BaseModel

from costcarbon.emissions.coefficients import Coefficients, FactorsUsed
from costcarbon.optimization.network import Network


class ModeTotals(BaseModel):
    tonne_km: float
    t_co2e: float


class CategoryTotals(BaseModel):
    units: float
    # What the plan pays, in the network's price year, and the same amount in the dollars
    # of the category's spend factor.
    spend_usd: float
    spend_usd_factor_year: float
    t_co2e: float


class EmissionsEstimate(BaseModel):
    total_t_co2e: float
    # Scope 3 category 4.
    transport_t_co2e: float
    # Scope 3 category 1.
    purchased_goods_t_co2e: float
    transport_by_mode: dict[str, ModeTotals]
    # "inbound" (factory -> DC) and "outbound" (DC -> store), t CO2e.
    transport_by_leg: dict[str, float]
    purchased_goods_by_category: dict[str, CategoryTotals]
    price_year: int
    factors: FactorsUsed


def estimate_emissions(
    flows: pd.DataFrame, network: Network, coefficients: Coefficients
) -> EmissionsEstimate:
    """Flows in the shape `optimization.model.Plan.flows` documents."""
    lanes = {(lane.origin, lane.destination, lane.mode): lane for lane in network.lanes}
    factories = {factory.id for factory in network.factories}
    price = {(p.factory_id, p.cat_id): p.usd_per_unit for p in network.purchase_prices}

    tonne_km, transport_kg, leg_kg = defaultdict(float), defaultdict(float), defaultdict(float)
    units, spend, purchase_kg = defaultdict(float), defaultdict(float), defaultdict(float)
    for flow in flows.itertuples(index=False):
        lane = lanes.get((flow.origin, flow.destination, flow.mode))
        if lane is None:
            # Flows and network are saved side by side. A flow on a lane the network
            # lacks means the two files come from different runs.
            raise ValueError(
                f"flow on a lane the network lacks: {flow.origin} -> {flow.destination} "
                f"({flow.mode})"
            )
        k = flow.cat_id
        tonne_km[lane.mode] += flow.units * coefficients.tonne_km[lane, k]
        kg = flow.units * coefficients.transport_kg[lane, k]
        transport_kg[lane.mode] += kg
        if lane.origin in factories:
            leg_kg["inbound"] += kg
            units[k] += flow.units
            spend[k] += flow.units * price[lane.origin, k]
            purchase_kg[k] += flow.units * coefficients.purchase_kg[lane.origin, k]
        else:
            leg_kg["outbound"] += kg

    transport_t = sum(transport_kg.values()) / 1000
    purchased_t = sum(purchase_kg.values()) / 1000
    return EmissionsEstimate(
        total_t_co2e=transport_t + purchased_t,
        transport_t_co2e=transport_t,
        purchased_goods_t_co2e=purchased_t,
        transport_by_mode={
            mode.id: ModeTotals(tonne_km=tonne_km[mode.id], t_co2e=transport_kg[mode.id] / 1000)
            for mode in network.modes
        },
        transport_by_leg={leg: leg_kg[leg] / 1000 for leg in ("inbound", "outbound")},
        purchased_goods_by_category={
            k: CategoryTotals(
                units=units[k],
                spend_usd=spend[k],
                spend_usd_factor_year=spend[k] * coefficients.usd_to_factor_year[k],
                t_co2e=purchase_kg[k] / 1000,
            )
            for k in [category.id for category in network.categories]
        },
        price_year=network.purchase_price_year,
        factors=coefficients.factors,
    )
