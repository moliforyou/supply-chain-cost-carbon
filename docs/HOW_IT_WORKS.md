# How it works

This page follows one API request back to the raw sales it came from, with the real
number at each step. [DESIGN.md](DESIGN.md) explains why each piece is built the way it
is. The numbers come from the files that `make pipeline` writes with the default
settings (seed 42), from commands run on those files, or from DESIGN.md.

## The pieces

```mermaid
flowchart TB
    m5[("M5 archive, 30,490 series")]
    downloads[("EPA and FRED downloads")]
    build["scripts/build_emission_factors.py"]
    factors[("data/reference/emission_factors.csv, committed")]
    client(["HTTP client"])

    subgraph sg_pipeline["make pipeline: six Dagster assets"]
        raw_sales --> clean_sales --> demand_forecast --> network_plan --> emissions_estimate --> tradeoff_report
    end

    subgraph sg_data["data/, git-ignored"]
        raw_file["raw/sales_subset.parquet"]
        clean_file["processed/clean_sales.parquet"]
        forecast_files["models/forecaster.pkl, processed/demand_forecast.parquet"]
        selection_file["reports/model_selection.parquet"]
        network_file["processed/network.json"]
        plan_files["processed/plan_flows.parquet, reports/plan_summary.json"]
        emissions_file["reports/emissions_estimate.json"]
        tradeoff_files["reports/tradeoff.parquet, reports/tradeoff.png"]
    end

    subgraph sg_serve["make serve: Ray Serve"]
        api["CostCarbonApi replica"]
    end

    m5 --> raw_sales
    raw_sales --> raw_file
    clean_sales -- "only if all 6 rules pass" --> clean_file
    demand_forecast --> forecast_files & selection_file
    network_plan --> network_file & plan_files
    emissions_estimate --> emissions_file
    tradeoff_report --> tradeoff_files
    downloads --> build --> factors
    factors --> emissions_estimate & tradeoff_report
    forecast_files & network_file & factors -- "loaded once at start" --> api
    client -- "/health, /forecast, /plan" --> api

    cli["python -m costcarbon.STEP"] -- "calls" --> steps["steps.py, one function per asset"]
    sg_pipeline -- "each asset calls" --> steps
    steps -- "file locations from" --> paths["config.ArtifactPaths, one path per file"]
    api -- "file locations from" --> paths
```

- The six assets run in a line. Each one is a thin shell over the function of the same
  name in [`steps.py`](../src/costcarbon/steps.py), and `python -m costcarbon.<step>`
  calls that same function. The I/O rules, such as "write clean sales only after they
  pass validation", live in one place.
- `config.ArtifactPaths` names every file. The steps write through it and the API reads
  through it, so the two cannot disagree about where a file is. DESIGN.md has the
  [ownership rules](DESIGN.md#ownership-rules-that-follow-from-a).
- The API never trains and never writes. A replica loads three pipeline files and the
  committed factor file once, when it starts.

## One request, from raw sales to the response

The request asks for a distribution plan at an internal carbon price of 200 USD per
tonne CO2e:

```bash
curl -s -X POST http://127.0.0.1:8000/plan -H 'Content-Type: application/json' \
  -d '{"carbon_price_usd_per_t": 200}'
```

At 200 USD/t the plan keeps the same three DCs as the plan with no carbon price, and it
moves two inbound lanes from truck to rail. That one change is simple to follow through
the steps below. At 400 USD/t a fourth DC opens as well, and the two effects mix.

The API answers:

```json
{
  "cash_usd": 3462555.5226456984,
  "carbon_usd": 286779.09367683553,
  "carbon_price_usd_per_t": 200.0,
  "total_t_co2e": 1433.8954683841778,
  "transport_t_co2e": 87.27739195232667,
  "purchased_goods_t_co2e": 1346.618076431851,
  "open_dcs": [
    "DC_RIVERSIDE",
    "DC_DALLAS",
    "DC_JOLIET"
  ],
  "costs": {
    "fixed_usd": 59000.0,
    "purchase_usd": 3313400.5799999987,
    "inbound_shipping_usd": 62520.57945529995,
    "outbound_shipping_usd": 27634.36319039982,
    "carbon_usd": 286779.09367683553,
    "cash_usd": 3462555.5226456984
  },
  "solver_status": "Optimal",
  "mip_gap": 0.0,
  "solve_seconds": 0.072,
  "network_note": "Synthetic network from generate_network(seed=42). Locations, capacities, costs and prices are assumptions, not real data."
}
```

Nine steps make that answer. Steps 1 to 5 run in `make pipeline`, step 6 runs when the
API starts, and steps 7 to 9 run on every request. The page follows one store, TX_2,
and one of its series, item FOODS_1_094.

### 1. Sample 150 series from M5

[`data/m5.py`](../src/costcarbon/data/m5.py), asset `raw_sales`.

M5 holds 30,490 store-item series, about 47.6 million daily rows. They are 3,049 items,
each sold in 10 Walmart stores. The sampler draws 5 items per category with seed 42, from
products already on sale when the window opens. It keeps each item in all 10 stores
and keeps the last 730 days, 2014-06-21 to 2016-06-19. That gives 150 series and 109,500
rows in `data/raw/sales_subset.parquet`. FOODS_1_094 at TX_2 sold 529 units in those
730 days, and nothing on 60% of them.

### 2. Clean and validate

[`data/clean.py`](../src/costcarbon/data/clean.py) and
[`data/validate.py`](../src/costcarbon/data/validate.py), asset `clean_sales`.

Cleaning fills any missing day with zero sales, so every series has one row per day.
This M5 release has no missing days, so clean sales also have 109,500 rows. 59% of
them are days with no sale. Then six named rules run: `expected_columns`, `no_nulls`,
`no_negative_sales`, `no_duplicate_days`, `no_missing_dates`, and `common_end_date`. All
six pass, so the step writes `data/processed/clean_sales.parquet`. A failed rule writes
nothing, and the last good file stays.

### 3. Backtest, and pick a model per series

[`forecasting/backtest.py`](../src/costcarbon/forecasting/backtest.py), asset
`demand_forecast`.

The backtest hides the last 28 days of every series, 2016-05-23 to 2016-06-19. It fits
five models on the days before and scores each one by MAE, the mean absolute error, on
the hidden days. Four of the models are built for intermittent demand: CrostonClassic,
ADIDA, IMAPA, and TSB. The fifth, Naive, repeats the last day and is the benchmark.

FOODS_1_094 at TX_2 sold 39 units in the hidden days. Naive forecast zero on every day
and scored the lowest MAE, 1.39. TSB forecast 33.4 units and scored 1.48. A forecast of
zero wins on MAE for a series that sells nothing on most days, and it ships nothing.
So Naive is never chosen, and the series gets TSB, the best of the four. DESIGN.md
[measures this trap](DESIGN.md#choosing-a-model-per-series-the-best-intermittent-model-not-the-best-of-all)
over all 150 series.

Across the 150 series the pick is CrostonClassic 70 times, TSB 45, ADIDA 25, and IMAPA
10. Their mean MAE is 0.883, against Naive's 1.348. The step writes the picks to
`data/reports/model_selection.parquet`.

### 4. Refit and forecast 28 days

[`forecasting/forecaster.py`](../src/costcarbon/forecasting/forecaster.py), asset
`demand_forecast`.

Each series' model is refit on all 730 days and forecasts the next 28, 2016-06-20 to
2016-07-17. These models forecast one daily rate, not the day of the next sale. For
FOODS_1_094 at TX_2 the rate is 1.242 units a day, 34.8 units over the 28 days. The
step saves the fitted models in `data/models/forecaster.pkl` and the forecast in
`data/processed/demand_forecast.parquet`, 4,200 rows and 5,336 units in all.
`POST /forecast` serves these same rows.

### 5. Generate the network

[`optimization/network.py`](../src/costcarbon/optimization/network.py), asset
`network_plan`.

M5 says which state each store is in, and nothing about where goods come from. So
`generate_network(seed=42)` builds a synthetic network: 3 factories (`FAC_MEMPHIS`,
`FAC_COLUMBUS`, and `FAC_FRESNO`), 5 candidate DCs (`DC_RIVERSIDE`, `DC_RENO`,
`DC_DALLAS`, `DC_JOLIET`, and `DC_KANSAS_CITY`), the 10 M5 stores, and 73 lanes, 23
inbound and 50 outbound. Every cost and capacity is an assumption, written next to its
reason. TX_2 is 12.5 km from `DC_DALLAS`. The step saves
`data/processed/network.json`.

The same asset also solves a base plan with no carbon price, and the
`emissions_estimate` and `tradeoff_report` assets score and sweep it. They are reports.
`/plan` reads none of their files.

### 6. Load once, when the API starts

[`serving/service.py`](../src/costcarbon/serving/service.py), `Service.load`.

`make serve` starts one Ray Serve replica. It reads `forecaster.pkl`,
`demand_forecast.parquet`, `network.json`, and the committed factor file, and builds two
tables it keeps for every request:

- **Demand per store and category**, from
  [`optimization/demand.py`](../src/costcarbon/optimization/demand.py). The forecast
  covers 5 of the 1,437 FOODS items M5 sells, so FOODS is scaled by 1,437 / 5 = 287.4.
  TX_2's five FOODS series forecast 206.3 units, which become 59,281. All ten stores
  need 1,352,228 units, or 916 t, over the 28 days, in 30 rows of store and category.
- **Emission coefficients**, from
  [`emissions/coefficients.py`](../src/costcarbon/emissions/coefficients.py). These are
  kg CO2e per unit moved on each lane and per unit bought from each factory. A unit of
  FOODS from `FAC_MEMPHIS` costs 1.97 USD in 2016 dollars. CPI-U scales that by 1.219
  to 2022 dollars, and EPA's factor of 0.358 kg CO2e per dollar then gives 0.860 kg per
  unit. On the lane from `FAC_MEMPHIS` to `DC_DALLAS`, a unit of FOODS costs 0.0328 USD
  and emits 0.0526 kg by truck over 820 km. By rail, over 854 km, it costs 0.0378 USD
  and emits 0.0062 kg.

### 7. Solve the plan

[`optimization/model.py`](../src/costcarbon/optimization/model.py) and
[`optimization/solver.py`](../src/costcarbon/optimization/solver.py).

`plan_network` writes a mixed-integer program with 224 variables and 203 constraints.
Five variables are binary, one per DC, and say whether it opens. The rest are units on
each lane, by category. CBC minimizes the cash cost plus the carbon price times every
kg CO2e. 200 USD per tonne is 0.2 USD per kg.

On the `FAC_MEMPHIS` to `DC_DALLAS` lane, rail costs 0.0050 USD more per unit of FOODS
and emits 0.0464 kg less. At 0.2 USD per kg the kilograms saved are worth 0.0093 USD,
so rail wins. Rail breaks even on this lane at 0.0050 / 0.0464 = 0.108 USD per kg, or
108 USD/t. The lane to `DC_JOLIET` breaks even at 75 USD/t. So at 200 USD/t, 299,928
units of FOODS and HOBBIES from `FAC_MEMPHIS` to those two DCs move from truck to rail.
Rail's share of inbound units rises from 28% to 50%. The same three DCs stay open. CBC
proves the plan optimal, with a gap of 0, in 0.072 s. TX_2's own leg does not change.
It still gets 59,281 units of FOODS by truck from `DC_DALLAS`.

### 8. Score the plan's emissions

[`emissions/estimate.py`](../src/costcarbon/emissions/estimate.py).

`estimate_emissions` multiplies the plan's flows by the same coefficients that the
objective priced, so the tonnes in the response are the tonnes the solver traded
against. Freight is 87.3 t and purchased goods are 1,346.6 t, 1,433.9 t in all. The
carbon charge is 200 USD x 1,433.9 t = 286,779 USD. Against the plan with no carbon
price, freight falls 14.1 t and cash rises 1,342 USD, about 95 USD per tonne avoided.
Purchased goods do not move.
[DESIGN.md explains why](DESIGN.md#cost-vs-carbon-trade-off-one-carbon-price-the-same-coefficients).

### 9. Answer

[`serving/app.py`](../src/costcarbon/serving/app.py).

The `/plan` route calls `Service.plan` and returns a `PlanResponse` as JSON. It leads
with `cash_usd`, what the plan pays. `carbon_usd` is the internal charge, a shadow price
that nobody pays. The response leaves out their sum, the solver's objective, so nobody
reads the charge as cost. The route is a plain `def`, so FastAPI runs the solve on a
worker thread, and `/health` keeps answering during a solve.

The pipeline's report agrees with the API. The 200 USD/t row of
`data/reports/tradeoff.parquet` has the same cash cost and tonnes, because
[`tradeoff/sweep.py`](../src/costcarbon/tradeoff/sweep.py) calls the same two
functions, `plan_network` and `estimate_emissions`.

## Questions an interviewer might ask

Most answers separate what the repo does today from what it would do at scale. Numbers
marked "estimate" were not measured.

### How would this scale to 100,000 SKUs?

**Today.** The repo forecasts 150 series. The forecasting step takes 0.10 s, and a plan
solves in under 0.1 s. The memory peak is loading M5, 6.3 to 6.5 GB on the first run,
because the library melts all 30,490 series before the sampler keeps 150.

**At scale.** The three stages grow in different ways.

- Forecasting grows with series, one per SKU per store. 100,000 SKUs in 10 stores are a
  million series. In one process, at today's rate, they take about 11 minutes. That is
  an estimate, linear from 0.10 s for 150 series. Each series is fit alone, so the work
  splits across processes or machines with no change to the models.
- The optimizer does not grow with SKUs. Freight is priced by weight, so demand is
  summed per store and category before the solve. 100,000 SKUs in three categories still
  give 30 demand rows. The program grows with stores, DCs, lanes, and categories.
- Loading is the first wall. The loader would read only the partitions it needs, such
  as Parquet split by store and week, instead of all of M5.

### How often would you retrain?

**Today.** The `pipeline` job reruns every asset daily at 06:00 UTC, the backtest and
refit included. M5 is fixed history, so each run makes the same files. The backtest and
the refit take 0.03 s each.

**With live sales.** `raw_sales` would read yesterday's sales, and the rest of the graph
would follow. Refit daily, because the refit is cheap and yesterday's sales say the
most about tomorrow. Re-pick models less often, such as monthly, with a rolling-origin
backtest over several windows. Today's single 28-day window is one noisy sample per
series. A new run reaches the API when replicas restart or redeploy. Replicas load once,
so a reload cannot pair a new forecaster with an old network
([DESIGN.md](DESIGN.md#serving-one-ray-serve-deployment-over-the-saved-files)).

### How would you monitor forecast drift?

**Today.** Nothing watches it. Each run measures accuracy once.
`model_selection.parquet` holds each series' backtest MAE and whether the chosen model
beat Naive. It did on 72 of 150 series. `python -m costcarbon.forecasting` also prints
the forecast next to the last 28 days of actual sales per category, as a check on
volume.

**At scale.** Add an asset that scores each day's forecast once that day's sales arrive:
MAE per series, and bias per store and category. Bias is the forecast minus actual
units. It matters most here, because the optimizer plans volume. Alert when rolling MAE
climbs above the backtest MAE, or when a category's bias passes a set share of its
volume. Dagster asset checks can carry these alerts, as they carry the six data rules.

### What happens when the solver hits its time limit?

**Today.** CBC stops after 30 s, `solver_time_limit_seconds`, or once the plan is proven
within 0.01% of the best possible plan, `solver_mip_gap`. Neither limit binds. The base
plan solves to proven optimality in 0.094 s. If time runs out with a plan in hand, CBC
returns it, and `/plan` reports `solver_status` as `TimeLimit` with its `mip_gap`. The
caller sees how far from optimal the plan might be. With no plan in hand, `solver.py`
raises `SolverError`. `app.py` maps no status for it, so it reaches the client as an
internal server error.

**At scale.** The time limit becomes a latency budget. Set it below the HTTP timeout,
and return the best plan found with its gap, as `/plan` already does. Then cut solve
time. The model's per-pair constraint already tightens the LP relaxation. With it, the
relaxation's bound is 3,750 USD below the optimum, and without it 22,100 USD below. Next
come a warm start from the last plan, Gurobi in place of CBC, which changes one function
in `solver.py`, and `/plan` in a Ray Serve deployment of its own, with its own CPUs.

### What happens when the data is bad?

**Today.** Six named rules in `data/validate.py` run inside the `clean_sales` asset,
before it writes. A failure writes nothing. Dagster records each rule as its own check
and stops the run, and the API keeps serving the last good files. DESIGN.md
[tested this](DESIGN.md#orchestration-assets-over-our-own-files) with one negative sale
written into a copy of the M5 cache. Five checks passed, `no_negative_sales` failed and
named the series, no later step ran, and the copy's `clean_sales.parquet` stayed
byte-identical. Other inputs are checked where they enter:

- `network.json` parses into Pydantic models that reject unknown fields and ids that
  point nowhere.
- The factor build checks each EPA file's sha256.
- The saved forecaster records its statsforecast version and refuses to load under
  another.

**At scale.** Check what the data means, not only its shape: a store that suddenly
sells nothing, a day far outside its usual volume, a feed that arrives late. And set a
bad series aside instead of failing the run, so one broken item does not hold back the
plan for every other item.

### Is it safe to rerun the pipeline?

**Today.** Yes. M5 is fixed, every random choice takes `Settings.seed`, and
[`storage.py`](../src/costcarbon/storage.py) writes each file under a temporary name
and renames it into place. A reader sees the old file or the new one, never half of
one. So a rerun converges to the same files. The command-line steps and the Dagster
assets write byte-identical files, except for the solve time in `plan_summary.json`. A
fresh clone's run made a `tradeoff.png` byte-identical to the
[committed copy](images/tradeoff.png).

One gap remains. The steps write their files one after another, so a crash mid-run can
leave a new forecaster beside an old network. A rerun repairs it, and the API never
mixes the two, because it loads only at start.

**At scale.** Write each run to its own directory, named by run id, and point "latest"
at it only when the run finishes. The API could then reload when a run lands, without
mixing runs.

### Why Ray Serve and not plain uvicorn?

**Today.** One replica on a laptop uses none of what Ray Serve adds, and Ray adds
startup time. `make serve` takes 6.9 to 7.0 s to the first answer from `/health`.
Uvicorn runs one FastAPI app in one process. Ray Serve runs the app as a deployment.
Its replicas are processes that a controller starts, health-checks, and restarts, behind
an HTTP proxy. That gives replicas across a cluster, autoscaling on queue length, calls
between deployments through handles, and rolling updates. The code that asks for them
is one file, `serving/app.py`. The core, `service.py`, imports neither Ray nor FastAPI.

**At scale.** `/plan` is the heavy route. Its median over HTTP is 68 to 97 ms, nearly
all of it in CBC, against 2.2 ms for `/forecast`. If plan traffic grew, `/plan` would
move to a deployment of its own with its own replica count and CPUs, called through a
handle.

### Why does a carbon price barely change the plan?

Purchased goods are 93% of the emissions, and their factors are spend-based, industry
averages per dollar. The three factories charge within 4% of each other, and demand
needs all three, so there is almost nothing to choose between them. No plan emits less
than 1,407.0 t, 2.8% below the base plan's 1,448.0 t, and 400 USD/t already reaches
40.3 t of that 41.0 t. Supplier-specific factors would give a carbon price a real
difference between factories to act on
([DESIGN.md](DESIGN.md#cost-vs-carbon-trade-off-one-carbon-price-the-same-coefficients)).
