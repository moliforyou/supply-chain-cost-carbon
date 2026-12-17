"""Run the cost vs carbon trade-off from the shell: `uv run python -m costcarbon.tradeoff`.

Where it sits: the command-line entry point for step 5. It runs the same step function
(`steps.tradeoff_report`) as the Dagster asset of that name. In: the network saved by
step 3, the demand forecast from step 2, the emission factors (the committed file, or
Climatiq when CLIMATIQ_API_KEY is set), and `Settings` (carbon prices, solver limits).
Out: the table as Parquet, the chart as PNG, and the table on stdout.
"""

import pandas as pd

from costcarbon import steps
from costcarbon.config import get_settings


def main() -> None:
    settings = get_settings()
    paths = settings.paths

    table, factors = steps.tradeoff_report(settings)

    print(
        f"factors:          {factors.source}\n"
        f"{_readable(table)}\n"
        f"table:            {paths.tradeoff_table}\n"
        f"chart:            {paths.tradeoff_chart}"
    )


def _readable(table: pd.DataFrame) -> str:
    def number(digits: int):
        return f"{{:,.{digits}f}}".format

    # Table column -> (header, formatter), in print order.
    columns = {
        "carbon_price_usd_per_t": ("USD/t", number(0)),
        "cash_usd": ("cash USD", number(0)),
        "carbon_usd": ("carbon charge", number(0)),
        "total_t_co2e": ("t CO2e", number(1)),
        "transport_t_co2e": ("freight t", number(1)),
        "purchased_goods_t_co2e": ("goods t", number(1)),
        "rail_share_of_inbound_units": ("rail share", "{:.0%}".format),
        "extra_cash_usd": ("extra cash", number(0)),
        "t_co2e_avoided": ("t avoided", number(1)),
        "usd_per_t_avoided": ("USD/t avoided", number(0)),
        "solver_status": ("solver", str),
        "open_dcs": ("open DCs", str),
    }
    shown = table[list(columns)].rename(columns={k: h for k, (h, _) in columns.items()})
    # pandas prints na_rep for a missing value without calling its column's formatter.
    formatters = {header: formatter for header, formatter in columns.values()}
    return shown.to_string(index=False, formatters=formatters, na_rep="-")


if __name__ == "__main__":
    main()
