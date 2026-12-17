"""Run network optimization from the shell: `uv run python -m costcarbon.optimization`.

Where it sits: the command-line entry point for step 3. It runs the same step function
(`steps.network_plan`) as the Dagster asset of that name. In: the demand forecast from
step 2, and `Settings` (seed, solver limits, data dir). Out: the synthetic network as
JSON, the plan's flows as Parquet, the plan summary as JSON, and a short summary on
stdout.
"""

from costcarbon import steps
from costcarbon.config import get_settings


def main() -> None:
    settings = get_settings()
    paths = settings.paths

    network, demand, plan = steps.network_plan(settings)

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
