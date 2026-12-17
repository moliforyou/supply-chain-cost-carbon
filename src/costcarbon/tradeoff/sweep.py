"""The carbon price sweep: plan once per carbon price, one table row per plan.

Where it sits: the core of step 5. In: the network, demand, the emission coefficients
for that network, and a list of carbon prices starting at 0. Out: a DataFrame with one
row per price, in the order given: the plan's cash cost and carbon charge, its
emissions by source, how much inbound freight goes by rail, which DCs open, and what
it avoids compared with the plan that ignores carbon (the first row).

Each row is one weighted-sum solve (the formulation comment in optimization/model.py
explains the method), so the table samples the cost/emissions frontier at the prices
asked for. Each row's emissions come from `emissions.estimate`, the same function and
coefficients as the emissions report, never from a sum made here.

Average abatement cost. `usd_per_t_avoided` is the extra cash a plan pays per tonne it
avoids, against the no-price plan. For proven-optimal plans it is never above the
carbon price. The plan at price p could have kept the no-price plan and paid p on that
plan's tonnes. It chose otherwise, so its cash + p x its tonnes is at most the no-price
plan's cash + p x those tonnes, which rearranges to extra cash / tonnes avoided <= p.
It usually sits well below p, because the plan takes every cut that costs less than p
a tonne, and most of those cost much less than the last one taken.
"""

from collections.abc import Sequence

import pandas as pd

from costcarbon.emissions.coefficients import Coefficients
from costcarbon.emissions.estimate import estimate_emissions
from costcarbon.optimization.model import CarbonPrice, plan_network
from costcarbon.optimization.network import Network


def tradeoff_table(
    network: Network,
    demand: pd.DataFrame,
    coefficients: Coefficients,
    carbon_prices: Sequence[float],
    *,
    time_limit_seconds: int,
    mip_gap: float,
) -> pd.DataFrame:
    if not carbon_prices or carbon_prices[0] != 0:
        raise ValueError(
            "the first carbon price must be 0, the plan every other row is compared with; "
            f"got {list(carbon_prices)}"
        )
    factories = {factory.id for factory in network.factories}

    rows = []
    for price in carbon_prices:
        plan = plan_network(
            network,
            demand,
            time_limit_seconds=time_limit_seconds,
            mip_gap=mip_gap,
            carbon=CarbonPrice(price, coefficients),
        )
        emissions = estimate_emissions(plan.flows, network, coefficients)
        inbound = plan.flows[plan.flows["origin"].isin(factories)]
        rail_units = inbound.loc[inbound["mode"] == "rail", "units"].sum()
        rows.append(
            {
                "carbon_price_usd_per_t": float(price),
                "cash_usd": plan.summary.costs.cash_usd,
                "carbon_usd": plan.summary.costs.carbon_usd,
                "total_t_co2e": emissions.total_t_co2e,
                "transport_t_co2e": emissions.transport_t_co2e,
                "purchased_goods_t_co2e": emissions.purchased_goods_t_co2e,
                "rail_share_of_inbound_units": rail_units / inbound["units"].sum(),
                "open_dcs": ", ".join(plan.summary.open_dcs),
                "solver_status": plan.summary.solver_status,
            }
        )

    table = pd.DataFrame(rows)
    no_price = table.iloc[0]
    table["extra_cash_usd"] = table["cash_usd"] - no_price["cash_usd"]
    table["t_co2e_avoided"] = no_price["total_t_co2e"] - table["total_t_co2e"]
    # NaN where nothing is avoided: there is no cost per tonne of zero tonnes.
    table["usd_per_t_avoided"] = (table["extra_cash_usd"] / table["t_co2e_avoided"]).where(
        table["t_co2e_avoided"] > 0
    )
    return table
