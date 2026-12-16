"""Build the emission factor file from its published sources.

Where it sits: before the pipeline. Run it by hand when a source publishes a new
edition. In: three downloads. Out: `config.EMISSION_FACTORS_CSV`, the one file the
emissions stage reads factors from, and `config.EPA_SUPPLY_CHAIN_CSV`, the EPA supply
chain file exactly as published.

Why a script: no emission factor, global warming potential or price index in this repo
is typed by hand. The code below reads each one from its source file and writes down
where it came from. Rerunning it rebuilds the factor file byte for byte, so a reviewer
can check every number without trusting anyone's copy-paste.

The sources:
1. EPA Supply Chain GHG Emission Factors v1.3.0: kg CO2e per dollar spent on a
   commodity. Gives the spend factor for each product category.
2. EPA GHG Emission Factors Hub, 2025 edition, Table 8: CO2, CH4 and N2O per short
   ton-mile of freight, and Table 11: the global warming potentials (GWPs) that turn
   CH4 and N2O into CO2e. Gives the transport factor for each mode.
3. CPI-U from the US Bureau of Labor Statistics, via FRED: the price index that moves
   dollars between years.

The two EPA files must match the sha256 they had when this project adopted them. A
changed file stops the build instead of quietly changing a factor. FRED's CPI file gains
a row every month, so it has no fixed hash. The rows we keep do not change: BLS does
not revise the unadjusted CPI-U once published.

Run: uv run python scripts/build_emission_factors.py
"""

import csv
import hashlib
import io
import re
import tempfile
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import httpx
import openpyxl

from costcarbon.config import EMISSION_FACTORS_CSV, EPA_SUPPLY_CHAIN_CSV
from costcarbon.storage import write_bytes


@dataclass(frozen=True)
class Source:
    name: str
    version: str
    url: str
    sha256: str | None


SUPPLY_CHAIN = Source(
    name="US EPA Supply Chain GHG Emission Factors",
    version="v1.3.0, NAICS-6, CO2e",
    url=(
        "https://pasteur.epa.gov/uploads/10.23719/1531143/"
        "SupplyChainGHGEmissionFactors_v1.3.0_NAICS_CO2e_USD2022.csv"
    ),
    sha256="6025a14c4fe16675735efba1683030e4d36011e3973f3c4261f8231aa69c002f",
)
HUB = Source(
    name="US EPA GHG Emission Factors Hub",
    version="2025 edition (last modified 2025-01-15)",
    url="https://www.epa.gov/system/files/other-files/2025-01/ghg-emission-factors-hub-2025.xlsx",
    sha256="43afb91d79b2ae765b3a447549d9e1021a144a407cec5eb804be9fcf69a668a7",
)
CPI = Source(
    name="US BLS CPI-U, all items, US city average, not seasonally adjusted (via FRED)",
    version="FRED series CPIAUCNS, annual average of the monthly values",
    url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS",
    sha256=None,
)

# Which industry's factor stands for each M5 category. A modeling assumption: M5 says
# only FOODS, HOUSEHOLD or HOBBIES, and a spend factor needs one NAICS industry. We pick
# the industry that makes the typical item in each category.
CATEGORY_NAICS = {
    # Groceries span dozens of food industries. "All other miscellaneous food" is the
    # catch-all for packaged foods with no industry of their own.
    "FOODS": "311999",
    # HOUSEHOLD in M5 is mostly cleaning products: detergents, cleaners, paper goods.
    "HOUSEHOLD": "325611",
    # HOBBIES is toys, games and craft supplies.
    "HOBBIES": "339930",
}

# Table 8 rows we use. Both are per short ton-mile: the Hub's notes say ton-mile factors
# fit freight that shares a vehicle with other shippers' goods, which a plan that ships
# by the unit does. Vehicle-mile factors fit a truck dedicated to one shipper.
HUB_MODE_ROWS = {"truck": "Medium- and Heavy-Duty Truck", "rail": "Rail"}
HUB_UNIT = "short ton-mile"

# Exact unit definitions, not measurements.
TONNES_PER_SHORT_TON = Decimal("0.90718474")
KM_PER_MILE = Decimal("1.609344")

# CPI-U years written to the file: from the first year in M5 (2011) through 2024. 2025
# is left out because the series has no October 2025 value (FRED's file leaves it
# blank), so it has no full-year average. A fixed range, so the file does not change
# when FRED adds next month.
CPI_YEARS = range(2011, 2025)

COLUMNS = (
    "kind",
    "key",
    "value",
    "unit",
    "dollar_year",
    "source",
    "version",
    "url",
    "source_row",
    "note",
)


def main() -> None:
    # Downloads are untrusted data: they go in a fresh directory of their own, and are
    # only ever read as data by this script, which lives elsewhere.
    with tempfile.TemporaryDirectory(prefix="emission-factor-sources-") as scratch:
        scratch = Path(scratch)
        supply_chain = download(SUPPLY_CHAIN, scratch / "supply_chain.csv")
        hub = download(HUB, scratch / "hub.xlsx")
        cpi = download(CPI, scratch / "cpi.csv")

        rows = [
            *spend_rows(supply_chain.read_text(encoding="utf-8")),
            *transport_rows(hub),
            *price_index_rows(cpi.read_text(encoding="utf-8")),
        ]
        write_bytes(supply_chain.read_bytes(), EPA_SUPPLY_CHAIN_CSV)

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows([row[column] for column in COLUMNS] for row in rows)
    write_bytes(out.getvalue().encode("utf-8"), EMISSION_FACTORS_CSV)

    for row in rows:
        print(f"{row['kind']:12}{row['key']:10}{row['value']:>12}  {row['unit']}")
    print(f"wrote {EMISSION_FACTORS_CSV}\nwrote {EPA_SUPPLY_CHAIN_CSV}")


def download(source: Source, path: Path) -> Path:
    response = httpx.get(source.url, follow_redirects=True, timeout=60)
    response.raise_for_status()
    path.write_bytes(response.content)
    if source.sha256 is not None:
        digest = hashlib.sha256(response.content).hexdigest()
        if digest != source.sha256:
            raise SystemExit(
                f"{source.url} changed: sha256 {digest}, expected {source.sha256}. "
                "Read what changed before adopting it."
            )
    return path


SUPPLY_CHAIN_COLUMNS = [
    "2017 NAICS Code",
    "2017 NAICS Title",
    "GHG",
    "Unit",
    "Supply Chain Emission Factors without Margins",
    "Margins of Supply Chain Emission Factors",
    "Supply Chain Emission Factors with Margins",
    "Reference USEEIO Code",
]


def spend_rows(text: str) -> Iterable[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != SUPPLY_CHAIN_COLUMNS:
        raise SystemExit(f"unexpected supply chain columns: {reader.fieldnames}")
    by_code = {row["2017 NAICS Code"]: row for row in reader}

    for cat_id, code in CATEGORY_NAICS.items():
        row = by_code[code]
        # The unit names the dollar year the factor is per, such as 2022.
        unit = re.fullmatch(r"kg CO2e/(\d{4}) USD, purchaser price", row["Unit"])
        if row["GHG"] != "All GHGs" or unit is None:
            raise SystemExit(f"NAICS {code}: unexpected GHG or unit: {row}")
        without = row["Supply Chain Emission Factors without Margins"]
        margins = row["Margins of Supply Chain Emission Factors"]
        with_margins = row["Supply Chain Emission Factors with Margins"]
        yield {
            "kind": "spend",
            "key": cat_id,
            "value": without,
            "unit": "kg CO2e/USD, purchaser price",
            "dollar_year": unit.group(1),
            "source": SUPPLY_CHAIN.name,
            "version": SUPPLY_CHAIN.version,
            "url": SUPPLY_CHAIN.url,
            "source_row": f"NAICS {code} {row['2017 NAICS Title']}",
            "note": (
                f"Supply Chain Emission Factors without Margins. Not used: margins "
                f"{margins}, with margins {with_margins}. Margins are the transport, "
                "wholesale and retail between producer and buyer; this plan buys at "
                "the factory gate and counts its own transport separately."
            ),
        }


def transport_rows(workbook: Path) -> Iterable[dict[str, str]]:
    with warnings.catch_warnings():
        # openpyxl warns that it skips the sheet's print header and an Excel extension.
        # Neither holds data.
        warnings.simplefilter("ignore", UserWarning)
        sheet = openpyxl.load_workbook(workbook, data_only=True)["Emission Factors Hub"]
    rows = [(cells[0].row, [_text(cell.value) for cell in cells]) for cells in sheet.iter_rows()]

    gwp, gwp_report = _gwps(_table(rows, "Table 11"))
    table8 = _table(rows, "Table 8")
    header = _header(
        table8,
        "Vehicle Type",
        "CO2 Factor (kg CO2 / unit)",
        "CH4 Factor (g CH4 / unit)",
        "N2O Factor (g N2O / unit)",
        "Units",
    )
    short_ton_mile_in_tonne_km = TONNES_PER_SHORT_TON * KM_PER_MILE

    for mode, label in HUB_MODE_ROWS.items():
        # The Hub glues footnote letters to some labels ("Medium- and Heavy-Duty TruckC").
        matches = [
            (number, values)
            for number, values in table8
            if values[header["Vehicle Type"]].startswith(label)
            and values[header["Units"]] == HUB_UNIT
        ]
        if len(matches) != 1:
            raise SystemExit(f"Table 8: expected one {label} row per {HUB_UNIT}: {matches}")
        number, values = matches[0]
        co2_kg = Decimal(values[header["CO2 Factor (kg CO2 / unit)"]])
        ch4_g = Decimal(values[header["CH4 Factor (g CH4 / unit)"]])
        n2o_g = Decimal(values[header["N2O Factor (g N2O / unit)"]])
        per_short_ton_mile = co2_kg + ch4_g / 1000 * gwp["CH4"] + n2o_g / 1000 * gwp["N2O"]
        per_tonne_km = per_short_ton_mile / short_ton_mile_in_tonne_km
        value = f"{per_tonne_km:.6g}"
        yield {
            "kind": "transport",
            "key": mode,
            "value": value,
            "unit": "kg CO2e/tonne-km",
            "dollar_year": "",
            "source": HUB.name,
            "version": HUB.version,
            "url": HUB.url,
            "source_row": (
                f"Table 8 (Scope 3 Category 4), row {number}: "
                f"{values[header['Vehicle Type']]}, {HUB_UNIT}"
            ),
            "note": (
                f"{co2_kg} kg CO2 + {ch4_g} g CH4 x {gwp['CH4']} / 1000 + {n2o_g} g N2O "
                f"x {gwp['N2O']} / 1000 = {per_short_ton_mile} kg CO2e per short "
                f"ton-mile. 1 short ton-mile = {TONNES_PER_SHORT_TON} t x {KM_PER_MILE} "
                f"km = {short_ton_mile_in_tonne_km} tonne-km, so {per_short_ton_mile} / "
                f"{short_ton_mile_in_tonne_km} = {value} kg CO2e per tonne-km. GWPs: "
                f"IPCC {gwp_report} 100-year, from the Hub's Table 11. Tank-to-wheel: "
                "fuel burned in the vehicle only."
            ),
        }


def _gwps(table11: list[tuple[int, list[str]]]) -> tuple[dict[str, Decimal], str]:
    header = _header(table11, "Chemical Formula", "100-Year GWP")
    gwp = {
        values[header["Chemical Formula"]]: Decimal(values[header["100-Year GWP"]])
        for _, values in table11
        if values[header["Chemical Formula"]] in ("CH4", "N2O")
    }
    # Which IPCC assessment the GWPs come from, read from the table's own source note.
    note = next(text for _, values in table11 for text in values if text.startswith("Source:"))
    report = re.search(r"\((AR\d)\)", note)
    if set(gwp) != {"CH4", "N2O"} or report is None or "100-year" not in note:
        raise SystemExit(f"Table 11: could not read 100-year CH4 and N2O GWPs: {gwp}, {note}")
    return gwp, report.group(1)


def _table(rows: list[tuple[int, list[str]]], title: str) -> list[tuple[int, list[str]]]:
    """The sheet's rows from `title` ("Table 8") up to the next table's title."""
    is_title = [any(re.fullmatch(r"Table \d+", text) for text in values) for _, values in rows]
    start = next(i for i, (_, values) in enumerate(rows) if title in values)
    end = next((i for i in range(start + 1, len(rows)) if is_title[i]), len(rows))
    return rows[start:end]


def _header(table: list[tuple[int, list[str]]], *names: str) -> dict[str, int]:
    """Column index of each named header, from the first row that has them all.

    Checking the header text also checks the units: if EPA ever moved CH4 from grams to
    kilograms, the build would stop here instead of writing a factor 1,000 times off.
    """
    for _, values in table:
        if all(name in values for name in names):
            return {name: values.index(name) for name in names}
    raise SystemExit(f"no header row with {names} in {table[0][1]}")


def _text(value: object) -> str:
    # Collapse the line breaks and non-breaking spaces the workbook puts in its labels.
    return " ".join(str(value).split()) if value is not None else ""


def price_index_rows(text: str) -> Iterable[dict[str, str]]:
    monthly: dict[int, list[Decimal]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row["CPIAUCNS"]:
            year = int(row["observation_date"][:4])
            monthly.setdefault(year, []).append(Decimal(row["CPIAUCNS"]))

    for year in CPI_YEARS:
        months = monthly.get(year, [])
        if len(months) != 12:
            raise SystemExit(f"CPI-U {year}: {len(months)} months, need all 12")
        # BLS publishes annual averages to three decimals, rounded half up.
        average = (sum(months) / 12).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        yield {
            "kind": "price_index",
            "key": str(year),
            "value": str(average),
            "unit": "index, 1982-84=100",
            "dollar_year": "",
            "source": CPI.name,
            "version": CPI.version,
            "url": CPI.url,
            "source_row": f"{year}-01-01 to {year}-12-01",
            "note": "Mean of the 12 monthly values.",
        }


if __name__ == "__main__":
    main()
