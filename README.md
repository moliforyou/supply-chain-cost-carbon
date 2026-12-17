# supply-chain-cost-carbon

This pipeline turns raw M5 retail sales into a 28-day demand forecast per store and item,
then into a distribution plan that weighs cash cost against carbon emissions. A Ray
Serve API returns forecasts, and re-plans the network at an internal carbon price you
choose.

## Sample output

The trade-off report plans the network at six internal carbon prices, and charts cash
cost against tonnes of CO2e:

![Cash cost against emissions at six internal carbon prices, and the change in freight and purchased-goods emissions at each price](docs/images/tradeoff.png)

`POST /plan` at 200 USD per tonne returns this, trimmed.
[HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) shows the full response and traces each number
back to the raw sales.

```json
{
  "cash_usd": 3462555.5226456984,
  "carbon_usd": 286779.09367683553,
  "carbon_price_usd_per_t": 200.0,
  "total_t_co2e": 1433.8954683841778,
  "transport_t_co2e": 87.27739195232667,
  "purchased_goods_t_co2e": 1346.618076431851,
  "open_dcs": ["DC_RIVERSIDE", "DC_DALLAS", "DC_JOLIET"],
  "solver_status": "Optimal"
}
```

## Run it

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and every dependency.

```bash
make setup      # install dependencies, create .env from .env.example
make pipeline   # run the six steps as Dagster assets, raw M5 to trade-off report
make serve      # serve the API on http://127.0.0.1:8000
```

The first `make pipeline` downloads M5, about 50 MB, and needs about 6.5 GB of RAM.
With `make serve` running, call each endpoint from another terminal:

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/forecast -H 'Content-Type: application/json' \
  -d '{"store_id": "TX_2", "item_id": "FOODS_1_094", "horizon": 7}'
curl -s -X POST http://127.0.0.1:8000/plan -H 'Content-Type: application/json' \
  -d '{"carbon_price_usd_per_t": 200}'
```

To contribute, run `make test` and `make lint` before you commit.

## Limits

- **The network is synthetic.** The factories, DCs, lanes, costs, and prices come from a
  seed. Each number is an assumption stated in
  [`optimization/network.py`](src/costcarbon/optimization/network.py). A plan shows how
  the method trades cost against carbon. It says nothing about Walmart's real network.
- **The M5 subset is small.** The pipeline forecasts 150 of M5's 30,490 store-item
  series: 5 items per category, in all 10 stores. Demand is then scaled up to M5's full
  item range, about 1.35 million units per 28 days, so the network has a realistic
  load. The expansion is rough and likely runs high.
- **One backtest window.** Each series' model is picked on one 28-day holdout, one
  sample per series.
- **Emission factors are US averages from fixed editions.**
  - Purchased goods use
    [US EPA Supply Chain GHG Emission Factors v1.3.0](https://pasteur.epa.gov/uploads/10.23719/1531143/SupplyChainGHGEmissionFactors_v1.3.0_NAICS_CO2e_USD2022.csv),
    kg CO2e per 2022 USD, without margins.
  - Freight uses the
    [US EPA GHG Emission Factors Hub, 2025 edition](https://www.epa.gov/system/files/other-files/2025-01/ghg-emission-factors-hub-2025.xlsx),
    Table 8, per short ton-mile.
  - Prices move from 2016 to 2022 dollars by
    [CPI-U, via FRED](https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS).
  - With `CLIMATIQ_API_KEY` set in `.env`, the factors come from the Climatiq API instead.
    Climatiq carries the EPA purchased-goods factors only with margins, so purchased
    goods come out higher with a key.

[DESIGN.md](docs/DESIGN.md#carbon-estimation-two-methods-one-set-of-coefficients) lists
the EPA files' sha256, the category-to-industry mapping, and why each choice was made.

## Read next

- [How it works](docs/HOW_IT_WORKS.md): one request from raw sales to the API response,
  an architecture diagram, and short answers to common interview questions.
- [Design decisions](docs/DESIGN.md): each structural choice, the alternative, and the
  measurements behind it.

License: MIT.
