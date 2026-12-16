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
- **Data validation**: one function in `data` returns the list of problems. The pipeline
  raises on it, and the Dagster asset checks report it. One rulebook, two callers.
- **Emission math**: one function in `emissions` turns factors into "kg CO2e per unit on
  this lane / from this factory". The optimizer prices those coefficients in its
  objective, and the emissions report multiplies the same coefficients by the chosen
  flows. The emissions the optimizer traded against are, by construction, the emissions
  the report shows.
- **The solver call**: one function in `optimization`. CBC today; Gurobi means changing
  that function only.
- **Serving never trains.** It loads fitted models and the synthetic network from disk.

## Library notes (checked December 2026)

- **PuLP 4.x** moved its core to Rust and changed the API. Variables are created through
  the problem (`prob.add_variable(...)`, not `LpVariable(...)`), the CBC solver class is
  `COIN_CMD` (there is no `PULP_CBC_CMD`), and `solve()` returns an `LpSolveStats` object
  with a status enum. CBC is no longer inside the PuLP wheel. It comes from the `cbcbox`
  package via the `pulp[cbc]` extra, which is still free and needs no license. PuLP 4
  requires Python 3.12+, which sets this repo's floor.
- **Dagster 1.13** supports Python < 3.15, which sets the ceiling.
