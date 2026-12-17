"""Run data prep from the shell: `uv run python -m costcarbon.data`.

Where it sits: the command-line entry point for step 1. It runs the same two step
functions (`steps.raw_sales`, `steps.clean_sales`) as the Dagster assets of those names.
In: `Settings` (seed, sample size, data dir). Out: the raw subset and clean sales as
Parquet under the data dir, and a short summary on stdout.

Clean sales are saved only after they pass validation (`steps.clean_sales` holds that
rule), so a bad run never replaces the last good file. Here a failed rule raises
`DataValidationError` with every rule that failed.
"""

from costcarbon import steps
from costcarbon.config import get_settings
from costcarbon.data.validate import DataValidationError


def main() -> None:
    settings = get_settings()
    paths = settings.paths

    raw = steps.raw_sales(settings)
    clean, failures = steps.clean_sales(settings)
    if failures:
        raise DataValidationError(failures)

    first, last = clean["ds"].min().date(), clean["ds"].max().date()
    print(
        f"series:          {clean['unique_id'].nunique()} "
        f"({clean['item_id'].nunique()} items in {clean['cat_id'].nunique()} categories, "
        f"{clean['store_id'].nunique()} stores)\n"
        f"rows:            {len(clean):,} ({len(clean) - len(raw):,} missing days filled with 0)\n"
        f"date range:      {first} to {last} ({clean['ds'].nunique()} days)\n"
        f"zero-sales days: {(clean['y'] == 0).mean():.1%}\n"
        f"raw subset:      {paths.raw_sales}\n"
        f"clean sales:     {paths.clean_sales}"
    )


if __name__ == "__main__":
    main()
