# Design decisions

The shape of the codebase, the alternative we rejected, and why. `HOW_IT_WORKS.md`
(written last) walks one request end to end. This file covers the structural choices.

## Two shapes we considered

**A. Plain-function core, thin framework shells (chosen).**
`data`, `forecasting`, `optimization` and `emissions` are plain Python functions over
DataFrames and dataclasses. They import neither Dagster nor Ray. `orchestration` wraps
each function in a Dagster asset: load inputs, call the function, write the output.
`serving` loads the same saved outputs and calls the same functions.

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
- **Data validation**: one registry of named rules in `data/validate.py`. The pipeline
  raises when any rule fails, and the Dagster stage turns each rule into its own asset
  check. One rulebook, two callers.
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

## Library notes (checked December 2026)

- **PuLP 4.x** moved its core to Rust and changed the API. Variables are created through
  the problem (`prob.add_variable(...)`, not `LpVariable(...)`), the CBC solver class is
  `COIN_CMD` (there is no `PULP_CBC_CMD`), and `solve()` returns an `LpSolveStats` object
  with a status enum. CBC is no longer inside the PuLP wheel. It comes from the `cbcbox`
  package via the `pulp[cbc]` extra, which is still free and needs no license. PuLP 4
  requires Python 3.12+, which sets this repo's floor.
- **Dagster 1.13** supports Python < 3.15, which sets the ceiling.
