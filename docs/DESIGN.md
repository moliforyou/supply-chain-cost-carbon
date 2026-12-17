# Design decisions

The shape of the codebase, the alternative we rejected, and why. `HOW_IT_WORKS.md`
(written last) walks one request end to end. This file covers the structural choices.

## Two shapes we considered

**A. Plain-function core, thin framework shells (chosen).**
`data`, `forecasting`, `optimization` and `emissions` are plain Python functions over
DataFrames and dataclasses. They import neither Dagster nor Ray. `steps.py` gives each
pipeline step one function that loads its inputs, calls the core and writes its outputs.
`orchestration` wraps each of those in a Dagster asset, and the command line calls the
same functions. `serving` loads the same saved outputs and calls the same functions.

**B. Framework-centric.**
The logic lives inside Dagster asset bodies. Dagster IO managers persist outputs in their
own storage format, and the API reads Dagster's storage or triggers materializations.

| Question | A | B |
|---|---|---|
| Who owns "where is the latest forecast on disk"? | `config.ArtifactPaths`, shared by writer and reader | Dagster's IO manager; the API has to know its format |
| Can I unit-test the LP without Dagster? | Yes, it's a function | Only by building asset contexts |
| Swap Dagster for Airflow or Prefect? | Rewrite one thin package | Rewrite the logic |
| Lineage and UI | Same: Dagster still sees every asset | Same |
| Lines of code | A bit more glue | A bit less |

B saves some glue code, but it couples the API to the orchestrator's storage, and it
leaves room to compute emissions in two places (once in the objective, once in the
report) that could drift apart. A gives each piece of state one owner.

## Ownership rules that follow from A

- **Configuration and file locations**: only `config.py`. Every artifact path is a
  property of `ArtifactPaths`. Relative paths resolve against the repo root, because
  Ray workers and Dagster run processes do not share the shell's working directory.
- **Data validation**: one registry of named rules in `data/validate.py`. The command
  line raises when any rule fails, and the `clean_sales` asset records each rule as its
  own asset check. One rulebook, two callers.
- **Emission math**: one function in `emissions` turns factors into "kg CO2e per unit on
  this lane / from this factory". The optimizer prices those coefficients in its
  objective, and the emissions report multiplies the same coefficients by the chosen
  flows. The emissions the optimizer traded against are, by construction, the emissions
  the report shows.
- **The solver call**: one function in `optimization`. CBC today; Gurobi means changing
  that function only.
- **Serving never trains.** It loads fitted models and the synthetic network from disk.

## Loading M5: the library's loader, then sample

We need 150 store-item series out of M5's 30,490. Two ways to get them:

**A. Call `M5.load`, then sample (chosen).** Nixtla's `datasetsforecast` downloads the
50 MB archive, joins sales to the calendar and weekly prices, melts all 30,490 series
into long format, and caches the result as Parquet. `data/m5.py` samples from that frame.

**B. Download the archive, sample the wide CSV, melt only the sample.** Far less memory,
because 30,340 series are dropped before they are ever melted.

B is cheaper, but it re-implements the calendar join, the price join and the
leading-zero trim. Those are where M5's quirks live: the trim decides which products
count as established, and the price join is what could leave gaps inside a series. In A
they arrive as the library defines them, visible in the data for sampling and cleaning
to handle. In B we would make the same choices silently, inside our own loader.

The cost of A, measured with `/usr/bin/time -l` on a 16 GB laptop:

| | Runs | Wall time | Peak RAM |
|---|---|---|---|
| First run (download, melt all series, write the library cache) | 2 | 24 to 25 s | 6.3 to 6.5 GB |
| Later runs (read the library cache) | 3 | 1.7 to 1.8 s | 4.4 to 4.5 GB |

Most of the later-run memory is the library reading back all 47.6 million rows, prices
and calendar included, before we keep 109,500 of them. Only the subset is a pipeline
artifact. The library's own files stay under `data/raw` (515 MB of CSVs, 178 MB of
cache), git-ignored, so later runs skip the melt.

## Choosing a model per series: the best intermittent model, not the best of all

The spec says "keep the best model per series by MAE". We backtest five models on the
last 28 days of every series (2016-05-23 to 2016-06-19): four intermittent-demand models
(CrostonClassic, ADIDA, IMAPA, TSB) and Naive, which repeats the last day. Taken
literally, the rule picks among all five. We pick among the four, and keep Naive as the
benchmark every series is scored against.

The reason is a trap in MAE. MAE is lowest for a forecast at the median of what sold, and
most of our series sell nothing on most days, so their median is zero. Naive repeats the
last day, usually a zero day, and wins on MAE by forecasting no sales at all. Measured on
the 150 series:

| | Lowest MAE of all five | Lowest MAE of the four (chosen) |
|---|---|---|
| Series that get Naive | 76 | 0 |
| Forecasts of zero on all 28 days | 56 | 0 |
| Forecast vs actual units, HOBBIES | -57% | -3.5% |
| Forecast vs actual units, FOODS / HOUSEHOLD | -8.6% / -6.5% | +5.1% / -2.4% |
| Mean MAE over series | 0.829 | 0.883 |

The literal rule scores better on MAE, and forecasts less than half the HOBBIES units
that sold. We give up 0.054 of mean MAE to get volume right, because volume is what the
optimizer plans shipments for. Naive's own mean MAE is 1.348. The chosen model beats it on 72 of 150 series, and on 57 of the other
78 Naive forecasts zero for all 28 days.

One 28-day window is a single sample per series. Rolling-origin backtesting
(`n_windows` > 1) would average the pick over several months, and is the next step.

## Network optimization: a synthetic network and a strong MILP

**The network is synthetic.** M5 gives each store's state and nothing about where goods
come from. `optimization/network.py` generates 3 factories, 5 candidate DCs and the 10
M5 stores from a seed: each site sits near a real city (with seeded jitter), and every
capacity, cost and price is an assumption written next to its reason. The plan shows
how the method trades fixed cost against freight. It says nothing about Walmart's real
network. The network is saved with the plan (`network.json`), so a plan can always be
read against the exact network it was made on.

**Demand is expanded to the full M5 range.** The forecast covers 15 of the 3,049 items
M5 sells per store, about 5,300 units a month. At that size no DC is worth its rent.
`optimization/demand.py` scales each category by (M5 items in the category / items
sampled), which gives about 1.35 million units (900 t) per 28 days. That is a rough
expansion: the sampler takes established sellers, so it likely runs high.

**The model** is a capacitated facility-location MILP: open DCs (binary, with a fixed
cost), ship factory -> DC by truck or rail and DC -> store by truck, meet demand
exactly, respect capacities. The full formulation, and why each constraint is there,
is the comment block in [`optimization/model.py`](../src/costcarbon/optimization/model.py).
Two choices worth knowing:

- The DC capacity doubles as the big-M that links flow to `open[d]`, and a per-pair
  constraint `y[d,s,k] <= demand[s,k] open[d]` tightens the LP relaxation. Measured on
  the base network, the relaxation's bound lands 3,750 USD below the optimum as built,
  22,100 USD below without the tightening, and 67,900 USD below with a big-M of 10^9.
- Every lane is priced by one function, `lane_cost_per_unit`. The objective and the
  cost breakdown both use it. A carbon price adds a second term beside it: carbon
  price x the lane's kg CO2e per unit from `emissions/coefficients.py`.

Rail lanes carry a handling charge per tonne and a lower rate per tonne-km than truck,
so rail wins long inbound lanes and loses short ones (break-even about 1,030 road km).
On the base network the plan opens 3 of 5 DCs and sends 28% of inbound units by rail.
Halving every fixed cost opens 4; doubling them opens 2.

**The solver** is CBC through PuLP, called from one function in
`optimization/solver.py`. Swapping in Gurobi changes that function only.

## Carbon estimation: two methods, one set of coefficients

**Two methods, because we know different things about the two sources.** Freight is
activity-based: tonne-km x kg CO2e per tonne-km. We know every lane's length and every
shipment's weight. Purchased goods are spend-based: dollars x kg CO2e per dollar. We
know what each factory charges and nothing about how it makes the goods. Freight is
Scope 3 category 4 (upstream transportation and distribution), purchases category 1
(purchased goods and services).

**Coefficients, not totals.** `emissions/coefficients.py` is the only code that does
emission math. It turns factors into kg CO2e per unit moved on each (lane, category)
and per unit bought from each (factory, category), keyed like the optimizer's decision
variables. The report multiplies them by the plan's flows. The optimizer multiplies
the same coefficients by a carbon price in its objective. The two cannot drift apart.

**One factor file, built by a script.** No factor, GWP or price index is typed by hand.
`scripts/build_emission_factors.py` downloads the EPA and BLS sources, checks the EPA
files' sha256, and writes `data/reference/emission_factors.csv`: one row per factor
with its source, version, URL and the row it came from. The transport rows also carry
the arithmetic from CO2, CH4 and N2O to CO2e per tonne-km. A rerun rebuilds the file
byte for byte. The README lists the sources.

**Two factor sources behind one interface.** `FactorSource` asks three things: kg CO2e
per dollar for a category, kg CO2e per tonne-km for a mode, and a year's price index.

| | Local file (default) | Climatiq (when `CLIMATIQ_API_KEY` is set) |
|---|---|---|
| Works offline | Yes | No |
| Spend factors | EPA v1.3.0, without margins | EPA v1.3, with margins (the only variant Climatiq carries) |
| Transport factors | EPA Hub 2025, Table 8, AR5 GWPs | The same dataset, AR5 requested |
| Price index | CPI-U from the file | CPI-U from the file |

Climatiq picks the newest and then the highest factor when several match an activity,
which would mean Cornerstone's continuation of the EPA data rather than EPA's own. So
each request names the EPA dataset. The margins difference cannot be pinned away, and a
key makes purchased goods come out higher.

**On the base plan (seed 42)** the estimate is 1,448 t CO2e per 28 days. Purchased goods
are 1,347 t (93%) and freight 101 t. Rail carries 47% of the tonne-km and emits 9% of
the freight CO2e.

The next section measures what a carbon price does with this. It moves inbound freight
to rail and opens a fourth DC, and it leaves purchased goods where they are. The goods
coefficient is spend-based, so it follows price. A factory that charges 3% less looks
3% greener for the same goods. On this network that rewards almost nothing. The three
factories charge within 4% of each other for each category, and demand (1.35 million
units) needs all three, because any two can make at most 1.2 million. Supplier-specific
factors would give a carbon price a real difference between factories to act on.
Industry averages cannot.

## Cost vs carbon trade-off: one carbon price, the same coefficients

**One optional input.** `optimization.model.CarbonPrice` holds an internal carbon price
in USD per tonne CO2e and the `Coefficients` for the network being planned.
`plan_network(..., carbon=...)` adds one named term, `carbon_usd`, to the objective.
It is the price x the same coefficients x the flows. The objective is still the sum of
named terms, so the breakdown still adds up to it. The breakdown keeps the two kinds
of dollars apart. `cash_usd` is what the plan pays. `carbon_usd` is an internal charge
that no one pays, because an internal carbon price is a shadow price that a company
sets to plan with. It is not a tax. With no carbon price the term is 0, and the base
plan is unchanged. A test checks that `carbon_usd` equals the price x the emissions
report's total for the same plan.

**The weighted-sum method, and what it misses.** Each carbon price weighs cash against
emissions one way, and its plan is one point on the frontier of cost against
emissions. The frontier is the set of plans that no other plan beats on both cash and
emissions. `tradeoff/sweep.py` re-plans at each price in
`Settings.carbon_prices_usd_per_t` and scores every plan with `emissions.estimate`.
A weighted sum finds only the frontier's corner points. Opening a DC is a yes or no
decision, so the frontier has gaps that no price lands in. Re-planning every 5 USD/t
from 0 to 1,000, and every 400 USD/t from 1,200 to 3,200, gives six plans in all. The plan
changes between 70 and 75 USD/t, 105 and 110, 215 and 220, 375 and 380, and 2,000 and
2,400. So between the 200 USD/t plan (1,433.9 t) and the 400 USD/t plan (1,407.7 t),
the only other corner is the plan for 220 to 375 USD/t (1,419.6 t). It opens the fourth
DC with half of inbound units on rail. An epsilon-constraint model, "minimize cash
cost subject to emissions <= cap", finds the plans between corners, one cap per solve.
It is the next step.

**Measured on the base network** (seed 42, local factors, the default prices):

| USD per t | Cash USD | t CO2e | Freight t | Goods t | Rail share of inbound units | USD per t avoided | DCs opened |
|---|---|---|---|---|---|---|---|
| 0 and 50 | 3,461,214 | 1,448.0 | 101.4 | 1,346.6 | 28% | n/a | Riverside, Dallas, Joliet |
| 100 | 3,461,626 | 1,442.5 | 95.9 | 1,346.6 | 36% | 75 | Riverside, Dallas, Joliet |
| 200 | 3,462,556 | 1,433.9 | 87.3 | 1,346.6 | 50% | 95 | Riverside, Dallas, Joliet |
| 400 and 800 | 3,470,174 | 1,407.7 | 61.1 | 1,346.6 | 70% | 222 | Riverside, Reno, Dallas, Joliet |

USD per t avoided is the average abatement cost. It is the extra cash over the
no-price plan for each tonne avoided. It stays below the price, because each plan takes only cuts that
cost less than the price per tonne. `tradeoff/sweep.py` gives the proof. CBC reports
the 800 USD/t solve as `GapLimit` with a gap of 8 x 10^-14, which is a proven optimum
up to rounding.

**About 3% of these emissions respond to any carbon price.** 400 USD/t cuts 40.3 t of
1,448 t (2.8%) for 8,960 USD more cash (0.26%). The rest cannot move, and re-solving
with emissions alone as the objective shows why:

| Objective | t CO2e | Freight t | Goods t |
|---|---|---|---|
| Cash cost (the base plan) | 1,448.0 | 101.4 | 1,346.6 |
| Purchased-goods emissions only | 1,625.9 | 281.7 | 1,344.3 |
| Freight emissions only | 1,409.8 | 57.1 | 1,352.7 |
| All emissions | 1,407.0 | 60.1 | 1,346.9 |

Purchased goods are 93% of the total, and every unit has to be bought somewhere. The
factory mix with the lowest goods emissions is only 2.4 t below the base plan. Freight
can fall about 44 t. No plan emits less than 1,407.0 t, 41.0 t (2.8%) below the base
plan, and 400 USD/t already reaches 40.3 t of that. Prices above it buy almost nothing.
The plan does not change again until past 2,000 USD/t, and then it saves 0.07 t.
Purchased goods make 0.04 t of that, their only move at any price tried.
To make a carbon price matter here, the model needs supplier-specific factors or
choices it does not have today, such as other suppliers or other products.

## Orchestration: assets over our own files

`orchestration/definitions.py` declares six Dagster assets, one per step. They run in
this order:

    raw_sales -> clean_sales -> demand_forecast -> network_plan -> emissions_estimate
              -> tradeoff_report

`make pipeline` materializes all six. `make dagster` starts the UI and the schedule
daemon on http://127.0.0.1:3000. The module's docstring explains what an asset is and
what Dagster can do with one that a task scheduler cannot.

**One function per step, shared by the command line and Dagster.** Each step reads the
files of the steps before it, calls the core packages, and writes its own files. That
I/O carries rules of its own, such as "clean sales are written only after they pass
validation". Before this stage it lived in each `__main__.py`. If the assets had copied
it, the rule would live in two places. So `steps.py` holds one function per asset,
named after it. Each `python -m costcarbon.<step>` calls it and prints a summary. Each
asset calls it and attaches a few numbers to the asset as metadata. Run on the same
data, the two write byte-identical files. This stage checked all nine of them, and
`plan_summary.json`, which differs only in its solve time. `steps.py` imports the three
heaviest libraries (statsforecast, datasetsforecast and matplotlib) inside the steps
that use them. Without that, `python -m costcarbon.emissions` took 1.24 s instead of
0.38 s, loading libraries for steps it does not run.

**No IO managers.** Dagster's usual pattern is that an asset returns a value and an IO
manager stores it, in a format and place the IO manager chooses. That is shape B from
the top of this file. Here `config.ArtifactPaths` owns every location, and the API
reads the files without Dagster. So no asset returns a value. Each asset names the
assets it reads with `deps`, which gives Dagster the graph, and returns
`MaterializeResult` with metadata only.

Each asset declares the assets whose files it reads. `tradeoff_report` reads the
network and the demand forecast, so Dagster marks it stale when either changes. It
also depends on `emissions_estimate`, whose file it does not read. That edge puts it
last, so a break in the emission math fails a step that takes 0.05 s, before the sweep
spends six solves.

**The data-quality checks run inside `clean_sales`.** Dagster's usual blocking check is
a separate `@asset_check` that runs after the asset has written its file. A failed
check stops everything downstream, but the bad `clean_sales.parquet` is already on disk
for the API, and for any rerun of a later step, to read. That breaks the rule above.

| | Separate `@asset_check` | Checks inside the asset (chosen) |
|---|---|---|
| Bad clean sales written to disk | Yes, before the check runs | No, the last good file stays |
| Steps downstream run | No, when the check is blocking | No, the asset raises |
| The UI shows which rule failed | Yes | Yes |
| Dagster records a new materialization | Yes | No |

So `steps.clean_sales` validates before it writes. The asset declares one blocking
`AssetCheckSpec` per entry in `validate.RULES`, built from the registry, records one
`AssetCheckResult` per rule, and raises `DataValidationError` if any rule failed. We
prototyped the pattern on Dagster 1.13.34 before building it. Then we ran it on a copy
of the data directory, with one negative sale written into the copy's M5 cache.
`make pipeline` recorded five checks passed, and `no_negative_sales` failed with the
series named. The run failed at `clean_sales`, no later step started, and the copy's
`clean_sales.parquet` stayed byte-identical.

When the schema is wrong, `validate_sales` reports `expected_columns` alone, because
the other rules would read missing or mistyped columns. The asset records each other
rule as failed, with the message "not run: the schema check failed". The alternative is
to leave those checks without a result. In a failed run, Dagster shows such a check as
"execution failed", which says the rule itself crashed. Dagster shows a check as
"skipped" only when the run succeeds, and this run cannot succeed.

**A daily schedule, and why rerunning is safe.** The `pipeline` job runs every asset at
06:00 UTC. M5 is fixed history, every step is seeded, and `storage` replaces every file
atomically, so each run converges to the same outputs. Rerunning is idempotent. The
schedule is where a live sales feed would plug in: `raw_sales` would read yesterday's
sales, and the rest of the graph would follow. A schedule fires only while the Dagster
daemon runs. `make dagster` starts it. Dagster creates schedules switched off unless
told otherwise, so this one is declared on.

**One process for the whole run.** Measured on a 16 GB laptop, with the M5 cache
already on disk, three runs each:

| | Wall time | Peak RAM |
|---|---|---|
| The five `python -m` commands, one after another | 4.9 s (1.8 + 1.1 + 0.5 + 0.4 + 1.1) | 4.6 GB, data prep |
| `make pipeline`, Dagster's default executor | 9.6 s | 4.5 GB |
| `make pipeline`, in-process executor (chosen) | 4.4 to 4.6 s | 4.6 GB |

The commands measured 5.5 s in all (2.2 + 1.3 + 0.5 + 0.4 + 1.1) when each step was
built. The table's numbers come from one session, so they compare like with like.

Dagster's default executor starts a new process for each step. Each one starts Python,
imports Dagster and the pipeline's definitions (0.57 s in a fresh process), and sets
up the step before the step runs. In one run of the default executor the six steps
took 3.3 s of the 8.6 s that the executor ran. The other 5.3 s is six process starts,
about 0.9 s each. The in-process executor pays that once. It is also faster than the
five commands run by hand, which start five processes.

A process per step buys two things this pipeline does not use. One is parallel runs of
branches that do not depend on each other, and this graph is a line. The other is
isolation, and the one outside program the pipeline runs, the CBC solver, already runs
in a process of its own. Peak memory is the same either way, set by `raw_sales`
reading all 47.6 million rows of M5. In one process it is about 0.1 GB higher, likely
the other steps' libraries, which stay loaded. If a step ever needs isolation,
`executor=` in `definitions.py` is the one line to change back.

## Library notes (checked December 2026)

- **PuLP 4.x** moved its core to Rust and changed the API. Variables are created through
  the problem (`prob.add_variable(...)`, not `LpVariable(...)`), the CBC solver class is
  `COIN_CMD` (there is no `PULP_CBC_CMD`), and `solve()` returns an `LpSolveStats` object
  with a status enum. CBC is no longer inside the PuLP wheel. It comes from the `cbcbox`
  package via the `pulp[cbc]` extra, which is still free and needs no license. PuLP 4
  requires Python 3.12+, which sets this repo's floor.
- **CBC via PuLP 4.3**: `LpSolveStats.best_bound` is read from CBC's log, so it stays
  `None` unless `COIN_CMD` gets a `logPath`. A solve that stops within `gapRel` reports
  `GapLimit`, not `Optimal`. CBC writes its solution file with `%15.8g`, 8 significant
  digits, so a flow of 159,148.644 units comes back as 159,148.64. Demand is rounded to
  whole units for that reason (see `optimization/demand.py`).
- **Dagster 1.13** supports Python < 3.15, which sets the ceiling.
- **Dagster 1.13.34, asset checks**: an asset can yield `AssetCheckResult`s and then a
  `MaterializeResult`. A blocking check that fails without the asset raising still
  fails the step and holds back downstream, but only after Dagster has recorded the
  materialization. A planned check with no result shows as "execution failed" when the
  run fails, and as "skipped" only when it succeeds. Schedules start stopped unless
  `default_status=DefaultScheduleStatus.RUNNING`. In `--select`, `clean_sales+` is one
  layer downstream and `clean_sales*` is every layer.
- **statsforecast 2.1.1**: `TSB` has no default smoothing weights, and any column besides
  `unique_id`, `ds` and `y` is read as an external regressor, so pass only those three.
- **pandas 2.3 with NumPy 2.5**: `pd.Timedelta(days=n)` raises a NumPy DeprecationWarning
  about the generic timedelta unit. `pd.Timedelta(n, unit="D")` does not.
