"""A factor source with round numbers, so every coefficient in the tests works out by hand."""

from costcarbon.emissions.factors import PriceIndex, SpendFactor, TransportFactor

# kg CO2e per 2022 USD, kg CO2e per tonne-km, and a price index that rose 25% from
# 2016 to 2022. Made up: real factors live only in the committed factor file.
SPEND = {"FOODS": 0.5, "HOBBIES": 0.2}
TRANSPORT = {"truck": 0.1, "rail": 0.02}
CPI = {2016: 100.0, 2022: 125.0}


class FakeFactors:
    name = "fake factors"

    def spend_factor(self, cat_id: str) -> SpendFactor:
        return SpendFactor(kg_co2e_per_usd=SPEND[cat_id], dollar_year=2022, source="fake")

    def transport_factor(self, mode: str) -> TransportFactor:
        return TransportFactor(kg_co2e_per_tonne_km=TRANSPORT[mode], source="fake")

    def price_index(self, year: int) -> PriceIndex:
        return PriceIndex(year=year, value=CPI[year], source="fake")
