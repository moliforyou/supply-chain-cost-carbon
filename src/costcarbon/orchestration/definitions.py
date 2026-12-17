"""The pipeline as Dagster software-defined assets, with data-quality checks and a schedule.

Where it sits: the orchestration shell around `costcarbon.steps`. Dagster finds `defs`
through `[tool.dagster]` in pyproject.toml. In: nothing but `Settings`, read inside each
asset. Out: the same files the command-line steps write, under `Settings.data_dir`, plus
Dagster's own record of every run, check and asset version, kept under DAGSTER_HOME.

Assets vs tasks. A task-based orchestrator, such as Airflow in its classic form,
schedules work: run `python -m costcarbon.data`, then `python -m costcarbon.forecasting`,
and so on. It knows each run succeeded, but not what data the run made. Dagster
schedules data instead. An asset is a data object that persists, such as
`clean_sales.parquet` or the fitted forecaster, declared together with the code that
produces it and the assets it depends on:

    raw_sales -> clean_sales -> demand_forecast -> network_plan -> emissions_estimate
                                       |                |                  |
                                       +----------------+------------------+--> tradeoff_report

Because Dagster knows that graph, it can:
- show lineage: the trade-off table was made from this plan, made from this forecast;
- mark an asset stale when an asset upstream of it changed, such as the forecast
  after a rerun of clean_sales;
- materialize a subset: `--select 'clean_sales*'` reruns clean_sales and everything
  downstream of it, and leaves raw_sales as it is;
- attach checks and metadata to the data rather than to a run. The UI shows that
  clean_sales passed `no_negative_sales` on Tuesday, and that the plan cost 3.46 million
  USD, next to the asset itself.

Each asset is a thin shell. It calls its step function, which reads the inputs and
writes the outputs, then reports a few numbers about what it made. docs/DESIGN.md
explains why the steps own the files rather than Dagster.
"""

from pathlib import Path

import dagster as dg
import pandas as pd

from costcarbon import steps
from costcarbon.config import get_settings
from costcarbon.data.validate import RULES, DataValidationError

# No asset returns a value for Dagster to store, so Dagster's IO managers never run.
# The files are the interface: `config.ArtifactPaths` owns where each one lives, the
# step functions write them, and the API (Ray Serve) reads them without Dagster. Each
# asset names the assets it reads with `deps`, which gives Dagster the graph, and
# returns `MaterializeResult` with metadata only.


@dg.asset(group_name="pipeline")
def raw_sales() -> dg.MaterializeResult:
    """M5 sales for a seeded sample of store-item series, as loaded, before cleaning."""
    settings = get_settings()
    raw = steps.raw_sales(settings)
    return dg.MaterializeResult(
        metadata={
            "rows": len(raw),
            "series": raw["unique_id"].nunique(),
            **_files(settings.paths.raw_sales),
        }
    )


# Data quality: one check per rule in `validate.RULES`, built from the registry, so a new
# rule becomes a new check with no change here.
#
# The checks run inside the asset, not as separate `@asset_check` functions. Dagster runs
# a separate check after the asset has written its file. A failed blocking check then
# stops everything downstream, but the bad clean_sales.parquet is already in place for
# the API, and for a rerun of any later step, to read. Inside the asset, the step function
# validates before it writes, so a failed rule means the file is never written and the
# last good file stays. The asset then records each rule as its own check result, so the
# UI still shows which rule failed. Then it raises, which fails the step, and no step
# downstream starts. `blocking=True` is the backstop. Without the raise, Dagster would
# still fail the step and hold back everything downstream, but it would first record
# clean_sales as materialized, although no file was written.
@dg.asset(
    group_name="pipeline",
    deps=[raw_sales],
    check_specs=[dg.AssetCheckSpec(name, asset="clean_sales", blocking=True) for name in RULES],
)
def clean_sales():
    """Daily sales per series with every missing day filled, saved only if valid."""
    settings = get_settings()
    sales, failures = steps.clean_sales(settings)

    # With the schema wrong, `validate_sales` reports `expected_columns` alone, because the
    # other rules would read missing or mistyped columns. Each of them is recorded as
    # failed with the reason. A rule left without a result would show in the UI as
    # "execution failed", as if the rule itself had crashed.
    schema_ok = "expected_columns" not in failures
    for name in RULES:
        problem = failures.get(name)
        if problem is None and not schema_ok:
            problem = "not run: the schema check failed"
        yield dg.AssetCheckResult(
            check_name=name,
            passed=problem is None,
            metadata={} if problem is None else {"problem": problem},
        )
    if failures:
        raise DataValidationError(failures)

    yield dg.MaterializeResult(
        metadata={
            "rows": len(sales),
            "series": sales["unique_id"].nunique(),
            "days": sales["ds"].nunique(),
            "zero_sales_share": float((sales["y"] == 0).mean()),
            **_files(settings.paths.clean_sales),
        }
    )


@dg.asset(group_name="pipeline", deps=[clean_sales])
def demand_forecast() -> dg.MaterializeResult:
    """A 28-day forecast per series, from the model that won its backtest."""
    settings = get_settings()
    paths = settings.paths
    selection, forecast = steps.demand_forecast(settings)
    return dg.MaterializeResult(
        metadata={
            "chosen_models": dg.MetadataValue.json(
                {model: int(count) for model, count in selection["model"].value_counts().items()}
            ),
            "mean_mae": float(selection["mae"].mean()),
            "naive_mean_mae": float(selection["naive_mae"].mean()),
            "series_beating_naive": int(selection["beats_naive"].sum()),
            "forecast_units": float(forecast["y_hat"].sum()),
            **_files(paths.forecaster, paths.model_selection, paths.demand_forecast),
        }
    )


@dg.asset(group_name="pipeline", deps=[demand_forecast])
def network_plan() -> dg.MaterializeResult:
    """Which DCs to open and what to ship where, at least cash cost, with its network."""
    settings = get_settings()
    paths = settings.paths
    _, demand, plan = steps.network_plan(settings)
    summary = plan.summary
    return dg.MaterializeResult(
        metadata={
            "cash_usd": summary.costs.cash_usd,
            "open_dcs": ", ".join(summary.open_dcs),
            "solver_status": summary.solver_status,
            "demand_units": float(demand["units"].sum()),
            **_files(paths.network, paths.plan_flows, paths.plan_summary),
        }
    )


@dg.asset(group_name="pipeline", deps=[network_plan])
def emissions_estimate() -> dg.MaterializeResult:
    """t CO2e of the base plan: freight by tonne-km, purchased goods by spend."""
    settings = get_settings()
    estimate = steps.emissions_estimate(settings)
    return dg.MaterializeResult(
        metadata={
            "total_t_co2e": estimate.total_t_co2e,
            "transport_t_co2e": estimate.transport_t_co2e,
            "purchased_goods_t_co2e": estimate.purchased_goods_t_co2e,
            "factors": estimate.factors.source,
            **_files(settings.paths.emissions_estimate),
        }
    )


# The trade-off re-plans the network at each carbon price, so it reads the network (saved
# by network_plan) and the demand forecast. Both are declared, so Dagster marks this
# asset stale when either changes. It scores every plan with the emissions estimate's
# function but does not read its file. It depends on emissions_estimate anyway, to run
# after it: a run that breaks in the emission math then fails at the step that takes
# under a second, before the sweep spends six solves.
@dg.asset(group_name="pipeline", deps=[demand_forecast, network_plan, emissions_estimate])
def tradeoff_report() -> dg.MaterializeResult:
    """Cash cost against t CO2e at each internal carbon price, as a table and a chart."""
    settings = get_settings()
    paths = settings.paths
    table, factors = steps.tradeoff_report(settings)
    return dg.MaterializeResult(
        metadata={
            "table": dg.MetadataValue.md(_tradeoff_markdown(table)),
            "factors": factors.source,
            **_files(paths.tradeoff_table, paths.tradeoff_chart),
        }
    )


pipeline_job = dg.define_asset_job("pipeline", selection=dg.AssetSelection.all())

# Daily at 06:00 UTC. Rerunning every day is safe: M5 is fixed history, every step is
# seeded, and every file is replaced atomically, so each run converges to the same
# outputs (idempotent). The schedule is the slot where a live sales feed would plug in:
# point raw_sales at yesterday's sales and the rest of the graph follows. A schedule
# fires only while the Dagster daemon runs; `make dagster` (`dagster dev`) starts it.
# Dagster creates schedules switched off unless told otherwise, so this one starts on.
pipeline_schedule = dg.ScheduleDefinition(
    job=pipeline_job,
    cron_schedule="0 6 * * *",
    execution_timezone="UTC",
    default_status=dg.DefaultScheduleStatus.RUNNING,
)

defs = dg.Definitions(
    assets=[
        raw_sales,
        clean_sales,
        demand_forecast,
        network_plan,
        emissions_estimate,
        tradeoff_report,
    ],
    jobs=[pipeline_job],
    schedules=[pipeline_schedule],
    # Dagster's default executor starts a new process for every step. That buys
    # isolation, and parallel runs of branches that do not depend on each other. Here
    # each new process costs about 0.9 s to start and import the pipeline, next to
    # steps that take 0.05 to 1.3 s. The graph has no parallel branches to win back,
    # and the solver already runs in a process of its own (CBC). In one process
    # `make pipeline` takes 4.4 to 4.6 s instead of 9.6 s. docs/DESIGN.md has the
    # measurement.
    executor=dg.in_process_executor,
)


def _files(*paths: Path) -> dict[str, dg.MetadataValue]:
    """Each file an asset wrote, keyed by its name, so the UI shows where it lives."""
    return {path.name: dg.MetadataValue.path(path) for path in paths}


def _tradeoff_markdown(table: pd.DataFrame) -> str:
    # Table column -> (header, number format), in display order. The full table, every
    # column, is in tradeoff.parquet and on `python -m costcarbon.tradeoff`'s stdout.
    columns = {
        "carbon_price_usd_per_t": ("USD/t", ",.0f"),
        "cash_usd": ("cash USD", ",.0f"),
        "total_t_co2e": ("t CO2e", ",.1f"),
        "t_co2e_avoided": ("t avoided", ",.1f"),
        "usd_per_t_avoided": ("USD/t avoided", ",.0f"),
        "open_dcs": ("open DCs", ""),
    }
    shown = table[list(columns)].rename(columns={k: h for k, (h, _) in columns.items()})
    # tabulate prints NaN as "nan" and only None as `missingval`. There is no cost per
    # tonne avoided when nothing is avoided.
    shown = shown.astype(object).where(shown.notna(), None)
    return shown.to_markdown(
        index=False, floatfmt=tuple(fmt for _, fmt in columns.values()), missingval="-"
    )
