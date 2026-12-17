"""The pipeline's six steps, each one function that reads its inputs and writes its outputs.

Where it sits: between the core packages and the two ways to run the pipeline. The
command line (`python -m costcarbon.<step>`) and Dagster (`orchestration/definitions.py`)
both call these functions, and each is named after the Dagster asset it backs:

    raw_sales -> clean_sales -> demand_forecast -> network_plan -> emissions_estimate
              -> tradeoff_report

In: `Settings`. Each step reads the files of the steps before it from `settings.paths`.
Out: the step's files, written with `storage`, and what it produced, returned so the
caller can print it or attach it to the asset as metadata.

Why one module for both callers: the I/O carries rules of its own, such as "clean sales
are written only after they pass validation, so a bad run never replaces the last good
file". If the command line and the Dagster assets each read and wrote files themselves,
that rule would live in two places and could drift apart. Here it lives once. The core
packages stay plain functions over DataFrames that know nothing about files.
"""

import pandas as pd

from costcarbon.config import Settings
from costcarbon.data import clean
from costcarbon.data.validate import validate_sales
from costcarbon.emissions.coefficients import FactorsUsed, emission_coefficients
from costcarbon.emissions.estimate import EmissionsEstimate, estimate_emissions
from costcarbon.emissions.factors import factor_source
from costcarbon.optimization.demand import store_demand
from costcarbon.optimization.model import Plan, plan_network
from costcarbon.optimization.network import Network, generate_network
from costcarbon.storage import write_bytes, write_parquet
from costcarbon.tradeoff.sweep import tradeoff_table

# Three steps import their heaviest library inside the function instead of up here:
# datasetsforecast, statsforecast (0.6 s on its own) and matplotlib. Each command,
# such as `python -m costcarbon.emissions`, imports this whole module, and would
# otherwise pay for every step's libraries before running its own.


def raw_sales(settings: Settings) -> pd.DataFrame:
    """Sample M5 and save the raw subset.

    It is saved before cleaning so the gaps cleaning fills can be inspected, and cleaning
    can be rerun without touching M5 again.
    """
    from costcarbon.data.m5 import load_raw_sales

    raw = load_raw_sales(settings)
    write_parquet(raw, settings.paths.raw_sales)
    return raw


def clean_sales(settings: Settings) -> tuple[pd.DataFrame, dict[str, str]]:
    """Clean the saved raw subset and validate it. Save it only if every rule passed.

    Returns the clean sales and the rules they break ({rule name: what is wrong}, empty
    when they passed). A failure does not raise here, because the two callers report it
    differently: the command line raises `DataValidationError`, and the Dagster asset
    first records each rule as its own check, then raises.
    """
    sales = clean.clean_sales(pd.read_parquet(settings.paths.raw_sales))
    failures = validate_sales(sales)
    if not failures:
        write_parquet(sales, settings.paths.clean_sales)
    return sales, failures


def demand_forecast(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pick a model per series by backtest, refit it on all history, forecast ahead.

    Saves the fitted forecaster, the model selection report and the forecast. Returns
    the selection report and the forecast.
    """
    from costcarbon.forecasting.backtest import backtest, select_models
    from costcarbon.forecasting.forecaster import Forecaster

    paths = settings.paths
    horizon = settings.forecast_horizon

    sales = pd.read_parquet(paths.clean_sales)
    selection = select_models(backtest(sales, horizon))
    forecaster = Forecaster.fit(sales, selection)
    forecast = forecaster.predict_all(horizon)

    forecaster.save(paths.forecaster)
    write_parquet(selection, paths.model_selection)
    write_parquet(forecast, paths.demand_forecast)
    return selection, forecast


def network_plan(settings: Settings) -> tuple[Network, pd.DataFrame, Plan]:
    """Generate the synthetic network and plan it at least cash cost (no carbon price).

    Saves the network next to the plan, so the API, and anyone reading the plan, sees
    the exact network it was planned on. Returns the network, the store demand it was
    planned for, and the plan.
    """
    paths = settings.paths

    network = generate_network(settings.seed)
    write_bytes(network.model_dump_json(indent=2).encode(), paths.network)

    demand = store_demand(pd.read_parquet(paths.demand_forecast))
    plan = plan_network(
        network,
        demand,
        time_limit_seconds=settings.solver_time_limit_seconds,
        mip_gap=settings.solver_mip_gap,
    )
    write_parquet(plan.flows, paths.plan_flows)
    write_bytes(plan.summary.model_dump_json(indent=2).encode(), paths.plan_summary)
    return network, demand, plan


def emissions_estimate(settings: Settings) -> EmissionsEstimate:
    """Estimate the base plan's t CO2e: freight by tonne-km, purchases by spend."""
    paths = settings.paths

    network = Network.model_validate_json(paths.network.read_bytes())
    flows = pd.read_parquet(paths.plan_flows)
    coefficients = emission_coefficients(network, factor_source(settings))
    estimate = estimate_emissions(flows, network, coefficients)
    write_bytes(estimate.model_dump_json(indent=2).encode(), paths.emissions_estimate)
    return estimate


def tradeoff_report(settings: Settings) -> tuple[pd.DataFrame, FactorsUsed]:
    """Re-plan at each carbon price in `Settings`, and save the table and its chart.

    Returns the table and the emission factors every plan in it was scored with.
    """
    from costcarbon.tradeoff.chart import tradeoff_chart

    paths = settings.paths

    network = Network.model_validate_json(paths.network.read_bytes())
    demand = store_demand(pd.read_parquet(paths.demand_forecast))
    coefficients = emission_coefficients(network, factor_source(settings))
    table = tradeoff_table(
        network,
        demand,
        coefficients,
        settings.carbon_prices_usd_per_t,
        time_limit_seconds=settings.solver_time_limit_seconds,
        mip_gap=settings.solver_mip_gap,
    )
    write_parquet(table, paths.tradeoff_table)
    note = f"Synthetic network, seed {settings.seed}. {settings.forecast_horizon}-day plan."
    write_bytes(tradeoff_chart(table, note=note), paths.tradeoff_chart)
    return table, coefficients.factors
