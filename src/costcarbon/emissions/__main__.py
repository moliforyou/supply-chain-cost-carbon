"""Run carbon estimation from the shell: `uv run python -m costcarbon.emissions`.

Where it sits: the command-line entry point for step 4. It runs the same step function
(`steps.emissions_estimate`) as the Dagster asset of that name. In: the network, plan
flows and plan summary from step 3, and the emission factors (the committed file, or
Climatiq when CLIMATIQ_API_KEY is set). Out: the estimate as JSON and a short summary
on stdout.
"""

from costcarbon import steps
from costcarbon.config import get_settings
from costcarbon.optimization.model import PlanSummary


def main() -> None:
    settings = get_settings()
    paths = settings.paths

    estimate = steps.emissions_estimate(settings)
    # Only the summary needs the plan's cost: the estimate is set next to it.
    summary = PlanSummary.model_validate_json(paths.plan_summary.read_bytes())

    year = estimate.price_year
    print(
        f"factors:          {estimate.factors.source}\n"
        f"total:            {estimate.total_t_co2e:,.0f} t CO2e for a plan costing "
        f"{summary.objective_usd:,.0f} USD\n"
        f"transport (Scope 3 cat. 4, activity-based): {estimate.transport_t_co2e:,.0f} t\n"
        + "".join(
            f"  {mode + ':':22}{totals.tonne_km:>14,.0f} tonne-km {totals.t_co2e:>10,.0f} t\n"
            for mode, totals in estimate.transport_by_mode.items()
        )
        + "".join(
            f"  {leg + ':':22}{t:>34,.0f} t\n" for leg, t in estimate.transport_by_leg.items()
        )
        + f"purchased goods (Scope 3 cat. 1, spend-based): "
        f"{estimate.purchased_goods_t_co2e:,.0f} t\n"
        + "".join(
            f"  {cat_id + ':':22}{totals.spend_usd:>14,.0f} USD {year} "
            f"= {totals.spend_usd_factor_year:>12,.0f} USD "
            f"{estimate.factors.spend[cat_id].dollar_year} {totals.t_co2e:>10,.0f} t\n"
            for cat_id, totals in estimate.purchased_goods_by_category.items()
        )
        + f"  plan purchase cost:   {summary.costs.purchase_usd:>14,.0f} USD {year}\n"
        f"estimate:         {paths.emissions_estimate}"
    )


if __name__ == "__main__":
    main()
