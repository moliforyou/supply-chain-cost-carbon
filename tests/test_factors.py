import csv
import hashlib
import json

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from costcarbon.config import EMISSION_FACTORS_CSV, EPA_SUPPLY_CHAIN_CSV, Settings
from costcarbon.emissions.factors import (
    ClimatiqError,
    ClimatiqFactors,
    LocalFactors,
    MissingFactorError,
    factor_source,
)


def committed(kind: str) -> list[dict[str, str]]:
    with EMISSION_FACTORS_CSV.open(newline="", encoding="utf-8") as file:
        return [row for row in csv.DictReader(file) if row["kind"] == kind]


def test_local_factors_are_the_values_in_the_committed_file():
    local = LocalFactors()

    spend = committed("spend")
    assert {row["key"] for row in spend} == {"FOODS", "HOUSEHOLD", "HOBBIES"}
    for row in spend:
        factor = local.spend_factor(row["key"])
        assert factor.kg_co2e_per_usd == float(row["value"])
        assert factor.dollar_year == int(row["dollar_year"])
    transport = committed("transport")
    assert {row["key"] for row in transport} == {"truck", "rail"}
    for row in transport:
        assert local.transport_factor(row["key"]).kg_co2e_per_tonne_km == float(row["value"])
    for row in committed("price_index"):
        assert local.price_index(int(row["key"])).value == float(row["value"])


# The category mapping docs/DESIGN.md documents, and the sha256 of the file as EPA
# publishes it at the URL in docs/DESIGN.md.
NAICS = {"FOODS": "311999", "HOUSEHOLD": "325611", "HOBBIES": "339930"}
EPA_SHA256 = "6025a14c4fe16675735efba1683030e4d36011e3973f3c4261f8231aa69c002f"


def test_spend_factors_are_epas_without_margins_column_for_the_mapped_industries():
    raw = EPA_SUPPLY_CHAIN_CSV.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EPA_SHA256
    epa = {row["2017 NAICS Code"]: row for row in csv.DictReader(raw.decode().splitlines())}
    local = LocalFactors()

    for cat_id, code in NAICS.items():
        factor = local.spend_factor(cat_id)
        row = epa[code]
        assert factor.kg_co2e_per_usd == float(row["Supply Chain Emission Factors without Margins"])
        assert row["Unit"] == f"kg CO2e/{factor.dollar_year} USD, purchaser price"
        assert code in factor.source


def test_a_factor_the_file_lacks_raises_missing_factor():
    local = LocalFactors()

    with pytest.raises(MissingFactorError):
        local.spend_factor("TOYS")
    with pytest.raises(MissingFactorError):
        local.transport_factor("barge")
    with pytest.raises(MissingFactorError):
        local.price_index(1999)


TRUCK_ROW = {
    "kind": "transport",
    "key": "truck",
    "value": "0.1",
    "unit": "kg CO2e/tonne-km",
    "dollar_year": "",
    "source": "s",
    "version": "v",
    "url": "u",
    "source_row": "r",
    "note": "n",
}


def factor_file(tmp_path, *rows):
    path = tmp_path / "factors.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(TRUCK_ROW))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_a_well_formed_file_loads(tmp_path):
    local = LocalFactors(factor_file(tmp_path, TRUCK_ROW))
    assert local.transport_factor("truck").kg_co2e_per_tonne_km == 0.1


@pytest.mark.parametrize(
    "change",
    [
        {"unit": "kg CO2e/short ton-mile"},
        {"value": "-0.1"},
        {"kind": "freight"},
        {"dollar_year": "2022"},
        {"kind": "spend", "unit": "kg CO2e/USD, purchaser price"},
    ],
    ids=["wrong unit", "negative", "unknown kind", "dollar year on transport", "spend, no year"],
)
def test_a_malformed_row_is_rejected(tmp_path, change):
    with pytest.raises(ValidationError):
        LocalFactors(factor_file(tmp_path, TRUCK_ROW | change))


def test_two_rows_for_one_factor_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        LocalFactors(factor_file(tmp_path, TRUCK_ROW, TRUCK_ROW | {"value": "0.2"}))


@pytest.mark.parametrize(
    ("key", "expected"),
    [(None, LocalFactors), ("", LocalFactors), ("   ", LocalFactors), ("sk-test", ClimatiqFactors)],
    ids=["unset", "blank", "spaces", "set"],
)
def test_factor_source_is_climatiq_only_with_a_key(monkeypatch, key, expected):
    monkeypatch.delenv("CLIMATIQ_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("CLIMATIQ_API_KEY", key)

    assert isinstance(factor_source(Settings(_env_file=None)), expected)


API_KEY = "sk-test-123"


def climatiq(handler) -> ClimatiqFactors:
    return ClimatiqFactors(SecretStr(API_KEY), LocalFactors(), httpx.MockTransport(handler))


def answer(co2e: float, *, dataset: str, year: int) -> httpx.Response:
    # The fields Climatiq's estimate endpoint returns that we read, plus some we ignore.
    return httpx.Response(
        200,
        json={
            "co2e": co2e,
            "co2e_unit": "kg",
            "co2e_calculation_method": "ar5",
            "emission_factor": {
                "name": "a factor",
                "activity_id": "an-activity",
                "id": "f-123",
                "source": "EPA",
                "source_dataset": dataset,
                "year": year,
                "region": "US",
                "source_lca_activity": "cradle_to_shelf",
            },
            "notices": [],
        },
    )


def test_climatiq_spend_factor_asks_for_one_dollar_of_the_pinned_epa_dataset():
    sent = []

    def handler(request):
        sent.append(request)
        return answer(0.5, dataset="Supply Chain Greenhouse Gas Emission Factors v1.3", year=2022)

    factor = climatiq(handler).spend_factor("FOODS")

    (request,) = sent
    assert request.method == "POST"
    assert request.url == "https://api.climatiq.io/data/v1/estimate"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    body = json.loads(request.content)
    assert body["parameters"] == {"money": 1, "money_unit": "usd"}
    assert body["emission_factor"] == {
        "activity_id": "consumer_goods-type_all_other_miscellaneous_food",
        "source": "EPA",
        "source_dataset": "Supply Chain Greenhouse Gas Emission Factors v1.3",
        "region": "US",
        "data_version": "40",
    }
    assert factor.kg_co2e_per_usd == 0.5
    assert factor.dollar_year == 2022
    assert "Supply Chain Greenhouse Gas Emission Factors v1.3" in factor.source


def test_climatiq_transport_factor_asks_for_one_tonne_km_with_ar5_gwps():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return answer(0.25, dataset="2025 GHG Emission Factors Hub", year=2025)

    factor = climatiq(handler).transport_factor("rail")

    (body,) = sent
    assert body["parameters"] == {
        "weight": 1,
        "weight_unit": "t",
        "distance": 1,
        "distance_unit": "km",
    }
    assert body["emission_factor"]["activity_id"] == "freight_train-route_type_na-fuel_type_na"
    assert body["emission_factor"]["source_dataset"] == "2025 GHG Emission Factors Hub"
    assert body["emission_factor"]["calculation_method"] == "ar5"
    assert factor.kg_co2e_per_tonne_km == 0.25


def test_climatiq_error_raises_without_leaking_the_key():
    def handler(request):
        return httpx.Response(401, json={"error": "invalid_api_key", "message": "Bad key"})

    with pytest.raises(ClimatiqError) as error:
        climatiq(handler).transport_factor("truck")

    assert "401" in str(error.value)
    assert API_KEY not in str(error.value)


def test_climatiq_raises_for_an_unmapped_category_without_calling_the_api():
    def handler(request):
        raise AssertionError("no request expected")

    with pytest.raises(MissingFactorError):
        climatiq(handler).spend_factor("TOYS")


def test_climatiq_takes_the_price_index_from_the_local_file():
    def handler(request):
        raise AssertionError("no request expected")

    assert climatiq(handler).price_index(2016) == LocalFactors().price_index(2016)
