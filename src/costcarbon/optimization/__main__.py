"""Run network optimization from the shell: `uv run python -m costcarbon.optimization`.

Where it sits: the entry point for step 3 until the Dagster stage wraps the same
functions in assets. In: the demand forecast from step 2, and `Settings` (seed, solver
limits, data dir). Out: the synthetic network as JSON, the plan's flows as Parquet, the
plan summary as JSON, and a short summary on stdout.

The network is saved next to the plan so the API, and anyone reading the plan, sees the
exact network it was planned on.
"""

import pandas as pd

from costcarbon.config import get_settings
from costcarbon.optimization.demand import store_demand
from costcarbon.optimization.model import plan_network
from costcarbon.optimization.network import generate_network
from costcarbon.storage import write_bytes, write_parquet


def main() -> None:
    settings = get_settings()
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

    summary = plan.summary
    factories = {factory.id for factory in network.factories}
    inbound = plan.flows[plan.flows["origin"].isin(factories)]
    by_mode = inbound.groupby("mode")["units"].sum()
    # This entry point plans without a carbon price, so the objective is the cash cost
    # and its four parts are the whole breakdown.
    costs = summary.costs.model_dump(exclude={"carbon_usd", "cash_usd"})
    gap = "n/a" if summary.mip_gap is None else f"{summary.mip_gap:.2%}"
    print(
        f"network:          synthetic (seed {settings.seed}), {len(network.factories)} "
        f"factories, {len(network.distribution_centers)} candidate DCs, "
        f"{len(network.stores)} stores\n"
        f"demand:           {demand['units'].sum():,.0f} units over "
        f"{settings.forecast_horizon} days\n"
        f"DCs opened:       {', '.join(summary.open_dcs)} "
        f"({len(summary.open_dcs)} of {len(network.distribution_centers)})\n"
        f"total cost:       {summary.objective_usd:,.0f} USD\n"
        + "".join(f"  {name + ':':22}{value:>12,.0f}\n" for name, value in costs.items())
        + "inbound units by mode (outbound is all truck):\n"
        + "".join(f"  {mode + ':':22}{units:>12,.0f}\n" for mode, units in by_mode.items())
        + f"solver:           {summary.solver_status} in {summary.solve_seconds:.2f} s, "
        f"gap {gap}\n"
        f"network:          {paths.network}\n"
        f"plan flows:       {paths.plan_flows}\n"
        f"plan summary:     {paths.plan_summary}"
    )


if __name__ == "__main__":
    main()
