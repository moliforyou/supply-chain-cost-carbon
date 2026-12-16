"""Emission factors: the numbers that turn activity into kg CO2e, and where they come from.

Where it sits: the first module of step 4. In: the committed factor file
(`config.EMISSION_FACTORS_CSV`), or the Climatiq API when CLIMATIQ_API_KEY is set. Out:
a `FactorSource` that answers three questions: kg CO2e per dollar spent on a category,
kg CO2e per tonne-km on a mode, and a year's price index. Only `coefficients.py` asks.

There are two ways to estimate emissions, and the plan uses both.

- Activity-based: measure the physical activity, then multiply by a factor per unit of
  it. Freight is tonne-km x kg CO2e per tonne-km. It fits when the activity is known,
  and we know every lane's length and every shipment's weight.
- Spend-based: multiply the dollars spent by a factor per dollar. The factor comes from
  an input-output model of the economy: which industries buy from which, and what each
  emits. It fits when all you know is what you paid. That is the usual case for
  purchased goods. We know what each factory charges, not how it makes the goods.

What each factor counts:

- Spend factors (EPA Supply Chain GHG Emission Factors v1.3.0) are kg CO2e per dollar
  of purchaser price, in 2022 dollars. A purchaser price includes the margins between
  producer and buyer: transport, wholesale and retail. EPA gives each factor with and
  without the emissions of those margins. We use it without. This plan buys at the
  factory gate and counts its own transport, so the with-margins factor would count
  transport twice. One mismatch remains. Our spend is a factory-gate price, which is
  lower than the purchaser price of the same goods, while the factor is per
  purchaser-price dollar. So purchased goods come out low by about the margins' share
  of the purchaser price.
- Transport factors (EPA GHG Emission Factors Hub 2025, Table 8) are per ton-mile, not
  per vehicle-mile. A vehicle-mile factor fits a truck dedicated to one shipper. A
  ton-mile factor shares a vehicle's emissions across all the freight it carries,
  which fits goods that ride with other shippers' freight. EPA builds it from all US
  truck (or rail) freight emissions over all ton-miles, so empty return trips and part
  loads are already averaged in.
- Transport factors are tank-to-wheel: fuel burned in the vehicle. Well-to-wheel would
  add producing and delivering that fuel, so they understate freight's full footprint.
- CO2e: each greenhouse gas warms differently. A global warming potential (GWP)
  converts a gas into the CO2 that would warm as much over 100 years. Both EPA sources
  use the IPCC's Fifth Assessment Report (AR5) GWPs, so both halves of the estimate are
  on one basis.

Why a Protocol: the emissions math should not care where a factor came from. The local
file is the default and works offline. Climatiq is a commercial database that serves
many publishers' factors through one API. Either one plugs into the same three
questions. The price index always comes from the local file.
"""

import csv
from pathlib import Path
from typing import Literal, Protocol, Self

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    PositiveFloat,
    SecretStr,
    field_validator,
    model_validator,
)

from costcarbon.config import EMISSION_FACTORS_CSV, Settings
from costcarbon.optimization.network import ModeId


class MissingFactorError(LookupError):
    """The source has no factor for this category, mode or year."""


class ClimatiqError(RuntimeError):
    """The Climatiq API refused a request."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SpendFactor(_Frozen):
    kg_co2e_per_usd: PositiveFloat
    # The year whose dollars the factor is per. A 2022 dollar buys less than a 2016 one.
    dollar_year: int
    # Dataset, version and row: enough to find the number in its source.
    source: str


class TransportFactor(_Frozen):
    kg_co2e_per_tonne_km: PositiveFloat
    source: str


class PriceIndex(_Frozen):
    year: int
    value: PositiveFloat
    source: str


class FactorSource(Protocol):
    # Where the factors come from, for the report.
    name: str

    def spend_factor(self, cat_id: str) -> SpendFactor: ...

    def transport_factor(self, mode: ModeId) -> TransportFactor: ...

    def price_index(self, year: int) -> PriceIndex: ...


# What each kind of row in the factor file must be measured in. A transport factor
# per short ton-mile would load fine as a number and be 46% too high, so the unit is
# checked, not assumed.
_UNITS = {
    "spend": "kg CO2e/USD, purchaser price",
    "transport": "kg CO2e/tonne-km",
    "price_index": "index, 1982-84=100",
}


class _Row(_Frozen):
    """One row of the factor file, as scripts/build_emission_factors.py writes it."""

    kind: Literal["spend", "transport", "price_index"]
    key: str
    value: PositiveFloat
    unit: str
    dollar_year: int | None
    source: str
    version: str
    url: str
    source_row: str
    note: str

    @field_validator("dollar_year", mode="before")
    @classmethod
    def _blank_means_none(cls, value: object) -> object:
        return None if value == "" else value

    @model_validator(mode="after")
    def _unit_matches_kind(self) -> Self:
        if self.unit != _UNITS[self.kind]:
            raise ValueError(
                f"{self.kind} {self.key}: unit {self.unit!r}, need {_UNITS[self.kind]!r}"
            )
        if (self.kind == "spend") != (self.dollar_year is not None):
            raise ValueError(f"{self.kind} {self.key}: only spend factors have a dollar year")
        return self

    @property
    def citation(self) -> str:
        return f"{self.source} {self.version}: {self.source_row}"


class LocalFactors:
    """Factors from the committed file. Offline, and the default."""

    def __init__(self, path: Path = EMISSION_FACTORS_CSV) -> None:
        self.name = f"local file {path.name}"
        with path.open(newline="", encoding="utf-8") as file:
            rows = [_Row.model_validate(row) for row in csv.DictReader(file)]
        keys = [(row.kind, row.key) for row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{path}: two rows share a kind and key")

        self._spend = {
            row.key: SpendFactor(
                kg_co2e_per_usd=row.value, dollar_year=row.dollar_year, source=row.citation
            )
            for row in rows
            if row.kind == "spend"
        }
        self._transport = {
            row.key: TransportFactor(kg_co2e_per_tonne_km=row.value, source=row.citation)
            for row in rows
            if row.kind == "transport"
        }
        self._price_index = {
            int(row.key): PriceIndex(year=int(row.key), value=row.value, source=row.citation)
            for row in rows
            if row.kind == "price_index"
        }

    def spend_factor(self, cat_id: str) -> SpendFactor:
        return _lookup(self._spend, cat_id, f"spend factor in {self.name}")

    def transport_factor(self, mode: ModeId) -> TransportFactor:
        return _lookup(self._transport, mode, f"transport factor in {self.name}")

    def price_index(self, year: int) -> PriceIndex:
        return _lookup(self._price_index, year, f"price index in {self.name}")


def _lookup[K, V](table: dict[K, V], key: K, what: str) -> V:
    try:
        return table[key]
    except KeyError:
        raise MissingFactorError(f"no {what} for {key!r}") from None


CLIMATIQ_ESTIMATE_URL = "https://api.climatiq.io/data/v1/estimate"
# Climatiq versions its whole database. A fixed version, here release 40 (the latest on
# 2026-12-16), locks every request to that release, so results repeat. A dynamic one
# ("^40") would also take later updates Climatiq judges non-breaking.
CLIMATIQ_DATA_VERSION = "40"

# Our category or mode -> Climatiq activity ID. Each ID is listed in Climatiq's public
# Data Explorer (release 40, checked 2026-12-16), with the EPA dataset named in its
# selector below: https://www.climatiq.io/data/activity/<activity ID>.
_SPEND_ACTIVITIES = {
    "FOODS": "consumer_goods-type_all_other_miscellaneous_food",
    "HOUSEHOLD": "consumer_goods-type_soap_cleaning_compounds",
    "HOBBIES": "consumer_goods-type_dolls_toys_games",
}
_TRANSPORT_ACTIVITIES = {
    "truck": (
        "freight_vehicle-vehicle_type_truck_medium_or_heavy-fuel_source_na"
        "-vehicle_weight_na-percentage_load_na"
    ),
    "rail": "freight_train-route_type_na-fuel_type_na",
}

# One activity ID holds factors from many datasets and years. When several match,
# Climatiq takes the most recent year, then the highest factor. Left unpinned, FOODS
# would get Cornerstone's 2024 continuation of the EPA set and trucks Cornerstone's
# "2026 Hub". So each selector names the same EPA dataset the local file uses.
#
# One difference cannot be pinned away. Climatiq carries EPA v1.3 only with margins
# (its "cradle_to_shelf" factors), and the local file uses the factors without them.
# With a Climatiq key, purchased goods also count the margins' transport, wholesale and
# retail, and come out higher than from the local file.
_SPEND_SELECTOR = {
    "source": "EPA",
    "source_dataset": "Supply Chain Greenhouse Gas Emission Factors v1.3",
    "region": "US",
}
_TRANSPORT_SELECTOR = {
    "source": "EPA",
    "source_dataset": "2025 GHG Emission Factors Hub",
    "region": "US",
    # The Hub gives CO2, CH4 and N2O separately and Climatiq adds them up. Its default
    # is the newer AR6 GWPs. AR5 matches the local file.
    "calculation_method": "ar5",
}


class _ClimatiqFactor(BaseModel):
    activity_id: str
    id: str
    source: str
    source_dataset: str
    year: int
    source_lca_activity: str


class _ClimatiqEstimate(BaseModel):
    co2e: PositiveFloat
    co2e_unit: Literal["kg"]
    emission_factor: _ClimatiqFactor

    @property
    def citation(self) -> str:
        factor = self.emission_factor
        return (
            f"Climatiq {CLIMATIQ_DATA_VERSION}: {factor.source} {factor.source_dataset}, "
            f"{factor.activity_id} ({factor.source_lca_activity}), factor {factor.id}"
        )


class ClimatiqFactors:
    """Factors from the Climatiq API, with the price index from the local file.

    Climatiq's estimate endpoint returns kg CO2e for an amount of activity, converting
    units on its side. Asking for one unit (1 USD, or 1 tonne over 1 km) makes the
    answer the factor itself.
    """

    def __init__(
        self,
        api_key: SecretStr,
        local: LocalFactors,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = f"Climatiq API, data version {CLIMATIQ_DATA_VERSION}"
        self._api_key = api_key
        self._local = local
        # Tests pass an httpx.MockTransport, so they never reach the real API.
        self._transport = transport

    def spend_factor(self, cat_id: str) -> SpendFactor:
        activity = _lookup(_SPEND_ACTIVITIES, cat_id, "Climatiq activity mapped to category")
        estimate = self._estimate(
            {"activity_id": activity, **_SPEND_SELECTOR}, {"money": 1, "money_unit": "usd"}
        )
        return SpendFactor(
            kg_co2e_per_usd=estimate.co2e,
            # A money factor's year is the year of the dollars it is per.
            dollar_year=estimate.emission_factor.year,
            source=estimate.citation,
        )

    def transport_factor(self, mode: ModeId) -> TransportFactor:
        activity = _lookup(_TRANSPORT_ACTIVITIES, mode, "Climatiq activity mapped to mode")
        estimate = self._estimate(
            {"activity_id": activity, **_TRANSPORT_SELECTOR},
            {"weight": 1, "weight_unit": "t", "distance": 1, "distance_unit": "km"},
        )
        return TransportFactor(kg_co2e_per_tonne_km=estimate.co2e, source=estimate.citation)

    def price_index(self, year: int) -> PriceIndex:
        return self._local.price_index(year)

    def _estimate(self, selector: dict[str, str], parameters: dict) -> _ClimatiqEstimate:
        with httpx.Client(transport=self._transport, timeout=30) as client:
            response = client.post(
                CLIMATIQ_ESTIMATE_URL,
                headers={"Authorization": f"Bearer {self._api_key.get_secret_value()}"},
                json={
                    "emission_factor": {**selector, "data_version": CLIMATIQ_DATA_VERSION},
                    "parameters": parameters,
                },
            )
        if response.is_error:
            raise ClimatiqError(
                f"Climatiq answered {response.status_code} for {selector['activity_id']}: "
                f"{response.text[:500]}"
            )
        return _ClimatiqEstimate.model_validate_json(response.content)


def factor_source(settings: Settings) -> FactorSource:
    """Climatiq when a key is set (a blank key counts as unset), the local file otherwise."""
    local = LocalFactors()
    if settings.climatiq_api_key is None:
        return local
    return ClimatiqFactors(settings.climatiq_api_key, local)
