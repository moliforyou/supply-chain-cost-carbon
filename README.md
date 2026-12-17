# supply-chain-cost-carbon

Raw retail sales in, a cost- and carbon-aware distribution plan out, served over an API.

> **Work in progress.** Built in stages. Done so far: repo skeleton, data prep, demand
> forecasting, network optimization, carbon estimation, cost vs carbon trade-off,
> Dagster orchestration, Ray Serve API.
> The full README (sample output, how to run, limits) comes with the docs stage.

The distribution network (factories, DCs, lanes, costs) is **synthetic**: generated from
a seed, with every number an assumption stated in `optimization/network.py`. The
demand is real M5 data.

```bash
make setup   # install with uv, create .env from .env.example
make test
make lint
make pipeline   # run the five steps below as Dagster assets, with data-quality checks
uv run python -m costcarbon.data   # download M5, sample 150 series, clean, validate, save Parquet
uv run python -m costcarbon.forecasting   # backtest, pick a model per series, refit, save 28-day forecast
uv run python -m costcarbon.optimization  # synthetic network, choose DCs and lanes at least cost, save the plan
uv run python -m costcarbon.emissions     # t CO2e of the plan: freight by tonne-km, purchases by spend
uv run python -m costcarbon.tradeoff      # re-plan at several carbon prices, save a cost vs t CO2e table and chart
uv run python scripts/build_emission_factors.py  # rebuild the factor file from the EPA and BLS downloads
make serve   # API on http://127.0.0.1:8000 over the pipeline's saved files (run make pipeline first)
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/forecast -H 'Content-Type: application/json' \
  -d '{"store_id": "CA_1", "item_id": "FOODS_1_094", "horizon": 7}'
curl -s -X POST http://127.0.0.1:8000/plan -H 'Content-Type: application/json' \
  -d '{"carbon_price_usd_per_t": 400}'
```

## Emission factor sources

Every factor the estimate uses is one row of
[`data/reference/emission_factors.csv`](data/reference/emission_factors.csv), with its
source, version, URL and the row it came from. No number in it is typed by hand:
[`scripts/build_emission_factors.py`](scripts/build_emission_factors.py) downloads the
sources, checks the EPA files' sha256, and writes the file. A rerun rebuilds it byte
for byte. Sources retrieved 2026-12-16.

| Used for | Dataset | Version |
|---|---|---|
| Purchased goods (Scope 3 category 1), spend-based | US EPA Supply Chain GHG Emission Factors | v1.3.0, NAICS-6, kg CO2e per 2022 USD, purchaser price |
| Freight (Scope 3 category 4), activity-based | US EPA GHG Emission Factors Hub | 2025 edition: Table 8 short ton-mile rows, Table 11 GWPs |
| Dollars of one year into another | US BLS CPI-U, all items, not seasonally adjusted, via FRED (`CPIAUCNS`) | Annual averages of the monthly values, 2011 to 2024 |

- **EPA Supply Chain v1.3.0**:
  [CSV](https://pasteur.epa.gov/uploads/10.23719/1531143/SupplyChainGHGEmissionFactors_v1.3.0_NAICS_CO2e_USD2022.csv),
  sha256 `6025a14c4fe16675735efba1683030e4d36011e3973f3c4261f8231aa69c002f`
  ([catalog](https://catalog.data.gov/dataset/supply-chain-greenhouse-gas-emission-factors-v1-3-by-naics-6),
  [documentation](https://pasteur.epa.gov/uploads/10.23719/1531143/documents/Aboutv1.3SupplyChainGHGEmissionFactors.docx)).
  A copy is committed in [`data/reference/epa/`](data/reference/epa/) (a US government
  work), so the factors can be checked even if EPA moves the file.
- **EPA GHG Emission Factors Hub 2025**:
  [xlsx](https://www.epa.gov/system/files/other-files/2025-01/ghg-emission-factors-hub-2025.xlsx),
  sha256 `43afb91d79b2ae765b3a447549d9e1021a144a407cec5eb804be9fcf69a668a7`. Not
  committed (1 MB). The build script checks the hash.
- **CPI-U**: [FRED CSV](https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS).
  No fixed hash, because the file gains a row every month. 2025 is left out: the series
  has no October 2025 value, so no full-year average.

Choices behind the numbers:

- **Category mapping (an assumption).** FOODS is NAICS 311999 All Other Miscellaneous
  Food Manufacturing, HOUSEHOLD is 325611 Soap and Other Detergent Manufacturing, and
  HOBBIES is 339930 Doll, Toy, and Game Manufacturing.
- **Without margins.** EPA gives each factor with and without the emissions of the
  margins between producer and buyer: transport, wholesale and retail. The plan buys at
  the factory gate and counts its own freight, so it uses the factor without margins.
  With margins would count freight twice. One mismatch remains: the factor is per
  dollar of purchaser price, and our spend is a factory-gate price, so purchased goods
  run somewhat low.
- **Dollar year.** The factors are per 2022 dollar. The network's prices are 2016
  dollars (75% of M5 median shelf prices from mid-2015 to mid-2016). Spend is converted
  with CPI-U: x 292.655 / 240.007 = 1.219. EPA recommends a price index for the specific
  commodity (BEA chain-type prices), but those are not published at this detail after
  2022, so CPI-U is a documented simplification.
- **Freight.** Ton-mile factors, not vehicle-mile: the Hub's notes say they fit goods
  that share a vehicle with other shippers' freight. They are tank-to-wheel (fuel burned
  in the vehicle only). Converted to tonne-km with exact units: 1 short ton =
  0.90718474 t, 1 mile = 1.609344 km.
- **GWPs.** Both EPA sources use IPCC AR5 100-year GWPs: the Hub's Table 11 for freight,
  and v1.3.0's documentation for the spend factors. The two halves of the estimate are
  on one basis.

Not used: v1.4.0 of the supply chain factors and the "2026 Hub" come from the
Cornerstone Sustainability Data Initiative. It continues EPA's method but is not EPA.
v1.3.0 is EPA's latest release of the supply chain factors, and the 2025 Hub is the
last edition EPA published.

**Climatiq (optional).** With `CLIMATIQ_API_KEY` set, factors come from the
[Climatiq](https://www.climatiq.io/) API instead, pinned to the same EPA datasets and to
Climatiq data release 40. Climatiq carries EPA v1.3 only with margins, so purchased
goods come out higher with a key than without. The price index always comes from the
local file.

Design notes: [docs/DESIGN.md](docs/DESIGN.md). License: MIT.
