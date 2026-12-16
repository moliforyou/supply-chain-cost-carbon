"""Emission coefficients: kg CO2e per unit moved down each lane and per unit bought.

Where it sits: the middle of step 4, and the one place emission math lives (see "Emission
math" in docs/DESIGN.md). In: a `Network` and a `FactorSource`. Out: `Coefficients`,
kg CO2e per unit for every (lane, category) and every (factory, category).

Why per unit: the optimizer's decisions are units on lanes, so a per-unit coefficient
is what a carbon price multiplies. The transport coefficients are keyed by (Lane,
cat_id), exactly like `optimization.model.Variables`, and purchases by (factory_id,
cat_id), like the purchase price. A carbon-priced objective adds carbon price x
coefficient x flow, and the emissions report multiplies the same coefficients by the
plan's flows, so the two cannot disagree.

Transport, per unit moved down a lane:

    tonne-km   = kg_per_unit / 1000 x distance_km
    kg CO2e    = tonne-km x factor[mode]             (kg CO2e per tonne-km)

Handling (loading, crane lifts) and the short truck legs to and from a rail ramp carry
no emissions here. Only the line haul does.

Purchased goods, per unit bought from a factory:

    kg CO2e    = price x CPI(factor's year) / CPI(price year) x factor[category]

Why the CPI ratio: a spend factor is kg CO2e per dollar of one year, 2022 for the EPA
factors. Our prices are 2016 dollars. Prices rose between the two years, so one 2016
dollar bought as much as 292.655 / 240.007 = 1.219 dollars of 2022 (CPI-U annual
averages, from the factor file). Multiplying 2016 dollars by a per-2022-dollar factor
without the ratio would undercount purchased goods by 18%. EPA recommends a price index
for the specific commodity, but those are not published at this detail after 2022, so
we use CPI-U, the index for all consumer prices. That is a simplification: food and
detergent prices did not rise exactly as fast as everything else.

The spend-based blind spot: the coefficient follows the price, not the goods. Two
factories that make the same detergent the same way get different coefficients if one
charges 3% less, so the cheaper one looks 3% greener. A price rise, with nothing made
differently, looks like more emissions. Spend factors measure an industry's average
emissions per dollar. They cannot see one supplier's efficiency. A carbon price on
these coefficients would favor cheap suppliers, not clean ones, until supplier-specific
factors replace the industry averages.
"""

from dataclasses import dataclass

from pydantic import BaseModel

from costcarbon.emissions.factors import FactorSource, PriceIndex, SpendFactor, TransportFactor
from costcarbon.optimization.network import Lane, Network


class FactorsUsed(BaseModel):
    """Every factor behind a set of coefficients, with its source. Saved with the report."""

    source: str
    spend: dict[str, SpendFactor]  # by cat_id
    transport: dict[str, TransportFactor]  # by mode
    price_index: dict[int, PriceIndex]  # by year: the price year and each factor year


@dataclass(frozen=True)
class Coefficients:
    # Tonne-km per unit moved on (lane, cat_id).
    tonne_km: dict[tuple[Lane, str], float]
    # kg CO2e per unit moved on (lane, cat_id).
    transport_kg: dict[tuple[Lane, str], float]
    # kg CO2e per unit bought from (factory_id, cat_id).
    purchase_kg: dict[tuple[str, str], float]
    # By cat_id: CPI(factor's dollar year) / CPI(network's price year). Turns spend in
    # the network's dollars into the factor's dollars.
    usd_to_factor_year: dict[str, float]
    factors: FactorsUsed


def emission_coefficients(network: Network, source: FactorSource) -> Coefficients:
    # One request per category and mode, not per lane: a remote source answers each
    # question once.
    spend = {category.id: source.spend_factor(category.id) for category in network.categories}
    transport = {mode.id: source.transport_factor(mode.id) for mode in network.modes}
    price_year = network.purchase_price_year
    years = sorted({price_year, *(factor.dollar_year for factor in spend.values())})
    cpi = {year: source.price_index(year) for year in years}

    usd_to_factor_year = {
        cat_id: cpi[factor.dollar_year].value / cpi[price_year].value
        for cat_id, factor in spend.items()
    }
    kg_per_unit = {category.id: category.kg_per_unit for category in network.categories}
    tonne_km = {
        (lane, k): kg / 1000 * lane.distance_km
        for lane in network.lanes
        for k, kg in kg_per_unit.items()
    }
    return Coefficients(
        tonne_km=tonne_km,
        transport_kg={
            (lane, k): tkm * transport[lane.mode].kg_co2e_per_tonne_km
            for (lane, k), tkm in tonne_km.items()
        },
        purchase_kg={
            (price.factory_id, price.cat_id): price.usd_per_unit
            * usd_to_factor_year[price.cat_id]
            * spend[price.cat_id].kg_co2e_per_usd
            for price in network.purchase_prices
        },
        usd_to_factor_year=usd_to_factor_year,
        factors=FactorsUsed(source=source.name, spend=spend, transport=transport, price_index=cpi),
    )
